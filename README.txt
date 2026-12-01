RLVR Lab for Windows and NVIDIA GPUs

Simplified Chinese edition in README.zh-CN.txt.

System requirements
  Use Windows 10 or 11 x64 with a 6 GB NVIDIA CUDA GPU and a compatible NVIDIA driver.
  NVIDIA shipped Windows driver 560.76 with CUDA 12.6. Use a current driver for your GPU.
  The package includes Python 3.11, PyTorch 2.7.1 with CUDA 12.6, the C++ runtime,
  the model weights, and the datasets.
  Extract the package to a short local path such as D:\ML\RLVR. Open Git Bash in
  that folder and run the commands below. They use the bundled Windows Python.

Getting started
  bash ./03_Compare.sh  Opens the local chat page with the trained classroom LoRA.
  bash ./00_Smoke.sh    Samples four answers to the book's example on your GPU and
                        prints the rewards, log probabilities, and decoding speed.
  bash ./01_Train.sh    Runs training after you complete the task below. Outputs go to run-rlvr.
  bash ./02_Test.sh     Evaluates the policy before and after training on 16 held-out questions.
  After training, run bash ./03_Compare.sh again and select “My trained LoRA”.
  Stop the comparison server with Ctrl+C before training to free GPU memory.

Student task
  Open rlvr_lab.py in Notepad or a code editor and search for RL ALGORITHM TODO.
  In rl_objective(rewards, completion_logps), implement the group-relative advantages
  and sequence-level policy gradient loss from Chapter 6. Each input is a
  one-dimensional tensor for the same prompt. Return a differentiable scalar
  for the optimizer to minimize.
  Check the advantage signs for a group containing both rewards and the zero
  learning signal for a tied group. The training loop skips optimizer updates
  for tied groups. The starter supplies sampling, verification, optimization,
  and before-and-after evaluation.

Data and scoring
  data/train.jsonl  32 training questions, including the book's equation with answer 83.
  data/test.jsonl   16 held-out questions with distinct equations and integer solutions.
  Each line contains id, question, and answer. The model receives the question.
  The verifier reads the last \boxed{...} in the response. A boxed integer that
  matches the reference earns 1. All other responses earn 0.

Training and comparison
  The lab freezes the FP16 base model and trains a rank-8 LoRA adapter. It
  processes up to 32 groups, with four completions sampled in parallel per
  group and up to 160 new tokens per completion. The loop stops taking new
  groups at about 24 minutes. The training process has a 29-minute wall-clock
  limit that includes loading and saving. Evaluation runs separately.
  Training writes metrics.csv, training.json, and the adapter directory.
  Evaluation writes evaluation.csv.
  The classroom adapter used the same data and objective in CPU FP32.
  Its training record is in example-adapter/training_summary.json.
  The chat page shares one base model across both panels and switches LoRA
  on for the trained panel. Each panel keeps its own last four conversation
  turns. Both receive the same user message and use the same decoding settings.
  Responses to packaged questions show the verifier score.

Estimated duration
  Allow roughly 5–10 minutes for training on a 6 GB GPU such as an RTX 3050 or
  RTX 4050. The classroom run used 4,417 batched decoding rounds. At an assumed
  12–25 rounds/s, sampling takes about 3–6 minutes. Model loading, optimizer
  updates, and saving add time. GPU model and power settings affect the result.
  Divide 4,417 by the rounds/s printed by 00_Smoke.sh to estimate sampling time
  in seconds on your machine. The timed classroom run took about 20.5 minutes on
  a CPU in FP32. The GPU range is an estimate.

Submission
  Submit your completed objective, metrics.csv, training.json, and evaluation.csv.
  Report the optimizer update count, training time, peak GPU memory, and the
  before-and-after counts of correct and parseable boxed answers. Describe the
  learning signal in one mixed or tied group.

Sources
  Sebastian Raschka, Build a Reasoning Model (From Scratch), MEAP v7,
  §6.7–6.16 and Appendix E.6.
  https://github.com/rasbt/reasoning-from-scratch/tree/main/ch06/02_rlvr_grpo_scripts_intro
  Qwen3-0.6B model card and Apache 2.0 license. https://huggingface.co/Qwen/Qwen3-0.6B
  NVIDIA CUDA 12.6 driver and runtime release notes.
  https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html
