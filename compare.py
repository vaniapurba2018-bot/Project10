"""Serve the local before/after model comparison."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Timer
import traceback
import webbrowser

from rlvr_lab import (
    DEVICE, ROOT, PeftModel, boxed_integer, generate_completions,
    load_dataset, load_policy, math_prompt, torch,
)

MAX_HISTORY = 4


class Comparison:
    """Manage the local datasets, adapter choices, and shared model instance."""

    def __init__(self, out, device, dtype):
        """Prepare the comparison state and defer model loading to the first request.

        Parameters
            out (Path) identifies the student's training run directory.
            device (torch.device) is where the model will run.
            dtype (torch.dtype) sets the precision of the model weights.

        Returns
            None. Stores the question lookup, example prompts, adapter paths,
            and synchronization lock on the instance.
        """
        train, test = load_dataset("train"), load_dataset("test")
        self.answers = {row["question"]: row["answer"] for row in (*train, *test)}
        self.examples = [
            {"label": "Book example", "question": train[0]["question"]},
            {"label": "Held-out question", "question": test[0]["question"]},
        ]
        self.paths = {
            "example": ("Classroom example LoRA", ROOT / "example-adapter"),
            "student": ("My trained LoRA", out / "adapter"),
        }
        self.device = device
        self.dtype = dtype
        self.model = None
        self.loaded = set()
        self.lock = Lock()

    def options(self):
        """Find adapters with both their configuration and weights on disk.

        Uses the instance's classroom and student paths. Returns a list of
        dictionaries with the adapter ID and its label for the page selector.
        """
        return [
            {"id": key, "label": label}
            for key, (label, path) in self.paths.items()
            if (path / "adapter_config.json").is_file() and (path / "adapter_model.safetensors").is_file()
        ]

    def compare(self, payload):
        """Generate a pair of replies with the base and trained policies.

        Parameters
            payload (dict) contains the selected adapter ID, the current prompt,
                and prior turns. Each turn supplies a prompt and separate
                before/after assistant responses.

        Returns
            dict with before and after reply records and gold, the reference
            integer for a bundled question or None for a free-form prompt.
            Each reply record includes text, token count, and verifier status.
        """
        key = payload["adapter"]
        question = payload["prompt"]
        history = payload["history"]
        _, path = self.paths[key]
        gold = self.answers.get(question)

        def user_message(value):
            """Convert one string prompt into a role/content message.

            Adds the math answer-format instruction when value matches a
            bundled question. Returns a dictionary for the chat template.
            """
            return {"role": "user", "content": math_prompt(value) if value in self.answers else value}

        def reply(side):
            """Generate one greedy reply using the active model configuration.

            The side argument is "before" or "after" and selects the assistant
            text from each prior turn. Returns a dictionary with decoded text,
            generated token count, and a verifier result or None.
            """
            messages = []
            for turn in history:
                messages.extend((user_message(turn["prompt"]), {"role": "assistant", "content": turn[side]}))
            messages.append(user_message(question))
            _, _, mask, texts = generate_completions(self.model, self.tokenizer, messages, sample=False)
            text = texts[0]
            return {
                "text": text,
                "tokens": int(mask.sum().item()),
                "verified": None if gold is None else boxed_integer(text) == gold,
            }

        # Both replies share one base model. Lock adapter switching and
        # generation together so concurrent requests use the intended weights.
        with self.lock:
            if self.model is None:
                base, self.tokenizer = load_policy(self.device, self.dtype)
                self.model = PeftModel.from_pretrained(base, path, adapter_name=key).eval()
                self.loaded.add(key)
            elif key not in self.loaded:
                self.model.load_adapter(path, adapter_name=key)
                self.loaded.add(key)
            self.model.set_adapter(key)
            with self.model.disable_adapter():
                before = reply("before")
            after = reply("after")
        return {"before": before, "after": after, "gold": gold}


class Handler(BaseHTTPRequestHandler):
    """Serve the comparison page and its JSON endpoints over loopback."""

    def respond(self, code, body, content_type="application/json; charset=utf-8"):
        """Write a complete HTTP response to the current client.

        Parameters
            code (int) is the HTTP status code.
            body (bytes) is the encoded response payload.
            content_type (str) specifies the body format and optional charset.

        Returns
            None. Sends headers followed by exactly len(body) bytes.
        """
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, value):
        """Serialize a JSON value and send it with the given HTTP status code.

        Takes an integer code and a JSON-serializable value. Returns None after
        writing the UTF-8 response to the current client.
        """
        self.respond(code, json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        """Read the request path and serve the page or its adapter configuration.

        The HTTP handler provides the path on self. Returns None after writing
        HTML for /, JSON for /api/config, or a 404 for other paths.
        """
        if self.path == "/":
            self.respond(200, (ROOT / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/config":
            self.send_json(200, {
                "adapters": self.server.comparison.options(),
                "examples": self.server.comparison.examples,
                "historyLimit": MAX_HISTORY,
            })
        else:
            self.send_error(404)

    def do_POST(self):
        """Validate a comparison request and send the two model replies.

        Reads the HTTP path, headers, and JSON body from the current request.
        The payload supplies an adapter ID, a prompt, and bounded chat history.
        Returns None after writing the result or an HTTP error response.
        """
        if self.path != "/api/compare":
            self.send_error(404)
            return
        comparison = self.server.comparison
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 48_000:
                raise ValueError("Send a JSON request of at most 48,000 bytes.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("The request body must be a JSON object.")
            if payload.get("adapter") not in {option["id"] for option in comparison.options()}:
                raise ValueError("The selected adapter is unavailable. Refresh the page.")
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1000:
                raise ValueError("Enter a prompt of 1 to 1,000 characters.")
            payload["prompt"] = prompt.strip()
            history = payload.get("history")
            if not isinstance(history, list) or len(history) > MAX_HISTORY:
                raise ValueError("The chat history is too long. Start a new chat.")
            for turn in history:
                if not isinstance(turn, dict) or any(
                    not isinstance(turn.get(field), str) or len(turn[field]) > 2000
                    for field in ("prompt", "before", "after")
                ):
                    raise ValueError("The chat history format is invalid. Start a new chat.")
        except (TypeError, ValueError) as error:
            self.send_json(400, {"error": str(error)})
            return

        try:
            result = comparison.compare(payload)
        except Exception as error:
            traceback.print_exc()
            self.send_json(500, {"error": str(error)})
            return
        self.send_json(200, result)


def serve(out, device=DEVICE, dtype=torch.float16, open_browser=True):
    """Run the local comparison server until interrupted.

    Parameters
        out (Path) identifies the run directory that may contain a student adapter.
        device (torch.device) selects the inference device.
        dtype (torch.dtype) sets the model's weight precision.
        open_browser (bool) controls whether to open the default browser.

    Returns
        None after a keyboard interrupt. Prints the loopback URL after binding
        so the page can also be opened directly.
    """
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.comparison = Comparison(out, device, dtype)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Local: {url}", flush=True)
        if open_browser:
            Timer(0.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "run-rlvr")
    serve(parser.parse_args().out)
