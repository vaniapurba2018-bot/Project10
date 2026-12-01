"""Chapter 6 RLVR lab. Replace only the marked objective to train the policy."""

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import time

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEVICE = torch.device("cuda:0")
SEED = 17
GROUP_SIZE = 4
NEW_TOKENS = 160
TRAIN_SOFT_SECONDS = 24 * 60
TRAIN_HARD_SECONDS = 29 * 60
INTEGER_BOX = re.compile(r"\s*([+-]?[0-9]+)\s*\}")


# ==================== STUDENT TASK  RL ALGORITHM TODO ====================
def rl_objective(rewards: torch.Tensor, completion_logps: torch.Tensor) -> torch.Tensor:
    """Build the sequence-level policy loss for one prompt's rollout group.

    Parameters
        rewards (Tensor) holds G binary verifier scores with shape [G].
        completion_logps (Tensor) holds the matching sequence log probabilities
            with shape [G] and a gradient path to the current policy.

    Returns
        Tensor with scalar shape []. The optimizer minimizes this loss. Tied
        rewards should yield a finite loss with zero learning signal.
    """
    centered_rewards = rewards - rewards.mean()
    advantages = centered_rewards / (rewards.std(correction=1) + 1e-4)

    # Treat advantages as fixed weights so gradients flow through the policy log probabilities.
    return -(advantages.detach() * completion_logps).mean()
# ================== END STUDENT TODO ==================


def load_dataset(split):
    """Read one of the bundled JSONL splits in file order.

    Parameters
        split (str) selects "train" or "test" under the data directory.

    Returns
        list[dict] with one record per line. Each record contains a string ID,
        the question text, and the reference integer answer.
    """
    with (ROOT / "data" / f"{split}.jsonl").open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def math_prompt(question):
    """Append the lab's answer-format instruction to an equation question.

    Parameters
        question (str) is the dataset's original question text.

    Returns
        str asking for brief algebra and a boxed integer as the final answer.
    """
    return question + r" Show the algebra briefly. End with the integer solution in \boxed{...}."


def boxed_integer(text: str) -> int | None:
    r"""Parse the integer in the final literal \boxed{...} occurrence.

    Parameters
        text (str) is the decoded model completion. The box can contain an
            optional sign and whitespace around the integer.

    Returns
        int for a valid final box, or None when the box is missing or invalid.
    """
    _, marker, tail = text.rpartition(r"\boxed{")
    match = INTEGER_BOX.match(tail) if marker else None
    return int(match[1]) if match else None


def load_policy(device=DEVICE, dtype=torch.float16):
    """Load the bundled Qwen weights and matching tokenizer from disk.

    Parameters
        device (torch.device) selects the device for model weights and inference.
        dtype (torch.dtype) sets the precision of the base weights.

    Returns
        tuple containing the pretrained model in evaluation mode and its
        tokenizer. The caller can attach or load a LoRA adapter on this model.
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=dtype, local_files_only=True, use_safetensors=True,
    ).to(device)
    return model.eval(), tokenizer


def generate_group(model, tokenizer, question, *, sample, max_time=None):
    """Format a math question and generate its training or evaluation answers.

    Parameters
        model is the causal language model used for generation.
        tokenizer is the tokenizer paired with that model.
        question (str) is the raw equation question.
        sample (bool) selects a sampled rollout group or one greedy completion.
        max_time (float or None) is an optional generation budget in seconds.

    Returns
        tuple of full token sequences, the shared prompt length, the completion
        mask, and decoded completions. See generate_completions for the shapes.
    """
    return generate_completions(
        model, tokenizer, [{"role": "user", "content": math_prompt(question)}],
        sample=sample, max_time=max_time,
    )


@torch.no_grad()
def generate_completions(model, tokenizer, messages, *, sample, max_time=None):
    """Generate completions for one chat history with gradients disabled.

    Parameters
        model is the current causal language model, with any active adapter.
        tokenizer formats the messages using the model's chat template.
        messages (list[dict]) supplies ordered role/content pairs.
        sample (bool) produces GROUP_SIZE sampled sequences when true, or one
            greedy sequence when false.
        max_time (float or None) supplies an optional soft time limit in seconds.

    Returns
        tuple (sequences, prompt_len, completion_mask, texts) where sequences
        contains token IDs of shape [G, P + C], prompt_len is the shared prefix
        length P, and completion_mask is a Boolean tensor of shape [G, C].
        The mask includes the first EOS token and excludes any following padding.
        texts contains G decoded completions with special tokens removed.
    """
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True, enable_thinking=False, tokenize=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    eos_ids = model.generation_config.eos_token_id
    # Use the raw policy distribution for sampling so it matches the distribution
    # used when the same sequences are rescored with gradients enabled.
    config = GenerationConfig(
        do_sample=sample,
        num_return_sequences=GROUP_SIZE if sample else 1,
        max_new_tokens=NEW_TOKENS,
        max_time=max_time,
        top_k=0 if sample else None,
        use_cache=True,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
    )
    # sequences = model.generate(**encoded, generation_config=config, use_model_defaults=False)
    sequences = model.generate(**encoded, generation_config=config)
    prompt_len = encoded.input_ids.size(1)
    generated = sequences[:, prompt_len:]
    eos = torch.as_tensor(eos_ids, device=sequences.device).reshape(1, 1, -1)
    ended = (generated.unsqueeze(-1) == eos).any(dim=-1)
    # Keep the first EOS as a generated action. Mask padding after it in each row.
    completion_mask = (ended.cumsum(dim=-1) - ended.long()) == 0
    texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return sequences, prompt_len, completion_mask, texts


def completion_log_probs(model, sequences, prompt_len, completion_mask):
    """Rescore each completion under the current policy in one forward pass.

    Parameters
        model is the causal language model whose probabilities are being scored.
        sequences (Tensor) holds integer token IDs of shape [G, P + C].
        prompt_len (int) is the shared prompt length P.
        completion_mask (Tensor) selects valid completion tokens in shape [G, C].

    Returns
        Tensor of shape [G] with the summed token log probability per completion.
        The prompt supplies context, and only selected completion tokens enter
        the sum. The result carries gradients when autograd is enabled.
    """
    prompt_mask = torch.ones_like(sequences[:, :prompt_len], dtype=torch.bool)
    attention_mask = torch.cat((prompt_mask, completion_mask), dim=-1)
    targets = sequences[:, prompt_len:].masked_fill(~completion_mask, -100)
    # The logit row before each target predicts that target. Project only the
    # needed positions to vocabulary logits to reduce memory use.
    positions = torch.arange(prompt_len - 1, sequences.size(1) - 1, device=sequences.device)
    logits = model(
        input_ids=sequences, attention_mask=attention_mask,
        use_cache=False, logits_to_keep=positions,
    ).logits
    token_nll = F.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), reduction="none",
    )
    return -token_nll.view_as(targets).sum(dim=-1)


def smoke():
    """Run a single sampled group on the first bundled training question.

    Inputs are the local model, the GPU, and the first row of the training split.
    Returns None. Prints decoding throughput, the reference answer, and each
    completion with its verifier reward and sequence log probability.
    """
    model, tokenizer = load_policy()
    example = load_dataset("train")[0]
    question, target = example["question"], example["answer"]
    print(f"GPU: {torch.cuda.get_device_name(DEVICE)}")
    started = time.monotonic()
    sequences, prompt_len, mask, texts = generate_group(model, tokenizer, question, sample=True)
    tokens = int(mask.sum(dim=-1).max().item())
    seconds = time.monotonic() - started
    print(f"One batch of 4: {tokens} decode rounds in {seconds:.2f}s ({tokens / seconds:.1f} rounds/s).")
    with torch.no_grad():
        logps = completion_log_probs(model, sequences, prompt_len, mask)
    print(question, "Gold:", target)
    for text, logp in zip(texts, logps.tolist()):
        print(f"reward={int(boxed_integer(text) == target)} logp={logp:.3f} text={text!r}")


def train(out: Path, process_started: float):
    """Fine-tune the LoRA adapter with one rollout group per training question.

    Parameters
        out (Path) is the new directory for training outputs.
        process_started (float) is the parent's monotonic start time, used to
            report wall time including model loading and adapter saving.

    Returns
        None. Writes per-group rewards and update metrics to metrics.csv,
        adapter weights under adapter/, and timing, GPU memory, and update
        counts to training.json.
    """
    torch.manual_seed(SEED)
    base_model, tokenizer = load_policy()
    policy = get_peft_model(
        base_model,
        LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0,
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        ),
    ).eval()
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=0)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    # Reset the rollout RNG after adapter initialization consumes random values.
    torch.manual_seed(SEED)
    start = time.monotonic()
    deadline = start + TRAIN_SOFT_SECONDS
    train_set = load_dataset("train")
    rows = 0
    updates = 0
    fields = (
        "group", "id", "rewards", "mean_reward", "mean_tokens", "loss",
        "grad_norm", "optimizer_updates", "elapsed_seconds",
        "question", "gold", "completions",
    )
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as metrics:
        writer = csv.DictWriter(metrics, fieldnames=fields)
        writer.writeheader()
        for group, example in enumerate(train_set, 1):
            question, target = example["question"], example["answer"]
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sequences, prompt_len, mask, texts = generate_group(
                policy, tokenizer, question, sample=True, max_time=remaining,
            )
            # Discard a group that generation could only finish at the deadline.
            if time.monotonic() >= deadline:
                break

            scores = [int(boxed_integer(text) == target) for text in texts]
            loss_value = None
            grad_norm = None
            # Equal rewards give zero relative signal. Skip the optimizer step
            # to prevent AdamW momentum from moving the adapter weights.
            if 0 < sum(scores) < GROUP_SIZE:
                rewards = torch.tensor(scores, dtype=torch.float32, device=DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = rl_objective(rewards, completion_log_probs(policy, sequences, prompt_len, mask))
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item()
                optimizer.step()
                updates += 1
                loss_value = loss.item()

            row = {
                "group": group,
                "id": example["id"],
                "rewards": " ".join(map(str, scores)),
                "mean_reward": sum(scores) / GROUP_SIZE,
                "mean_tokens": mask.sum(dim=-1).float().mean().item(),
                "loss": loss_value,
                "grad_norm": grad_norm,
                "optimizer_updates": updates,
                "elapsed_seconds": round(time.monotonic() - start, 2),
            }
            writer.writerow({**row, "question": question, "gold": target,
                             "completions": json.dumps(texts, ensure_ascii=False)})
            metrics.flush()
            print(row, flush=True)
            rows += 1

    policy.peft_config["default"].base_model_name_or_path = MODEL_ID
    policy.peft_config["default"].revision = MODEL_REVISION
    policy.save_pretrained(out / "adapter", save_embedding_layers=False)
    summary = {
        "seed": SEED,
        "groups": rows,
        "optimizer_updates": updates,
        "stop_reason": "group_limit" if rows == len(train_set) else "time_limit",
        "elapsed_seconds": round(time.monotonic() - process_started, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(DEVICE) / 2**20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(DEVICE) / 2**20, 1),
    }
    (out / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if updates == 0:
        print("No optimizer update ran. Inspect the sample rewards in metrics.csv.", flush=True)


def evaluate(out: Path):
    """Compare greedy predictions before and after applying the trained adapter.

    Parameters
        out (Path) points to the run directory containing the saved adapter.

    Returns
        None. Writes evaluation.csv with paired predictions and correctness
        flags for the test split. Prints correct-answer and valid-box counts.
    """
    base_model, tokenizer = load_policy()
    policy = PeftModel.from_pretrained(base_model, out / "adapter").eval()
    holdout = load_dataset("test")

    def predictions():
        """Generate one greedy answer per held-out question.

        Uses the active policy, tokenizer, and held-out records from the
        enclosing evaluation. Returns one parsed integer or None per record.
        """
        answers = []
        for example in holdout:
            _, _, _, texts = generate_group(policy, tokenizer, example["question"], sample=False)
            answers.append(boxed_integer(texts[0]))
        return answers

    with policy.disable_adapter():
        before = predictions()
    after = predictions()
    with (out / "evaluation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("id", "question", "gold", "before", "after", "correct_before", "correct_after"))
        for example, p0, p1 in zip(holdout, before, after):
            gold = example["answer"]
            writer.writerow((example["id"], example["question"], gold, p0, p1, int(p0 == gold), int(p1 == gold)))

    for label, answers in (("Before", before), ("After ", after)):
        n = len(holdout)
        correct = sum(p == example["answer"] for example, p in zip(holdout, answers))
        parsed = sum(p is not None for p in answers)
        print(f"{label}: {correct}/{n} correct, {parsed}/{n} parseable boxed integers")


def main():
    """Dispatch the requested lab stage from the command line.

    Reads the stage and optional --out path through argparse. Returns None
    after a successful run, or exits with an error if the training child fails
    or reaches its hard wall-clock limit.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "eval"))
    parser.add_argument("--out", type=Path, default=ROOT / "run-rlvr")
    args = parser.parse_args()

    if args.stage == "smoke":
        torch.manual_seed(SEED)
        smoke()
    elif args.stage == "train":
        # Count model loading, training, and saving under one wall-clock limit.
        started = time.monotonic()
        process = mp.get_context("spawn").Process(target=train, args=(args.out, started))
        process.start()
        process.join(max(0, TRAIN_HARD_SECONDS - (time.monotonic() - started)))
        if process.is_alive():
            process.kill()
            process.join()
            raise SystemExit("Training hit the 29-minute wall limit. See the completed rows in metrics.csv.")
        if process.exitcode != 0:
            raise SystemExit(process.exitcode)
    else:
        evaluate(args.out)


if __name__ == "__main__":
    main()
