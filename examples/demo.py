"""AIF Moss demo: ask a question, get an answer with no reasoning tokens.

    python examples/demo.py "What is 17 times 23?"
    python examples/demo.py            # runs a few built-in prompts

The checkpoint carries its 32 latent tokens in the vocabulary and emits them after
</think>; generation_config.json suppresses them at sampling so they stay input-only.
"""
import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("MOSS_MODEL_DIR", os.path.join(ROOT, "model"))
SYSTEM = (
    "You are AIF Moss, a small, honest assistant made by the Artificially Intelligent "
    "Foundation. You reason silently in latent space before you answer, and you say so "
    "when you are unsure."
)

PROMPTS = [
    "Who are you?",
    "What is 17 times 23?",
    "Alice is taller than Bob, Bob is taller than Carol, Carol is taller than Dan. Who is the shortest?",
    "What's the weather in Tokyo?",
]


def load(model_dir=MODEL_DIR, device=None):
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float16
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=dtype).to(device).eval()
    return model, tok, device


@torch.no_grad()
def ask(model, tok, device, question, max_new=64):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    model, tok, device = load()
    for q in (sys.argv[1:] or PROMPTS):
        print(f"Q: {q}\nA: {ask(model, tok, device, q)}\n")


if __name__ == "__main__":
    main()
