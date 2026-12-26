![AIF Moss](charts/banner.png)

# AIF Moss

A 1.7B model that reasons in latent space instead of printing a chain of thought. It answers directly, emits no reasoning tokens, and knows its own name, its base model and its limits.

[aif.fuzzing.uk](https://aif.fuzzing.uk) · [Hugging Face](https://huggingface.co/Artificially-Intelligent-Foundation/aif-moss) · [AIF org](https://huggingface.co/Artificially-Intelligent-Foundation)

## Specification

| Specification | Value |
|---|---|
| Model | AIF Moss (1.7B params, fp16) |
| Base model | Spark-X2.6-1.7B |
| Reasoning | 32 latent tokens in hidden state, no emitted reasoning tokens |
| Thinking channel | off |
| Adaptive bursts | insert a latent burst when next-token confidence drops below a threshold |
| Size | 3.4 GB fp16 · 1.2 GB Q4_K_M GGUF |
| Languages | English |
| License | Source-available, MITNC Strict |

## Results

Held-out set: 482 examples across eight task types. Overall accuracy: 0.938.

| Task | Accuracy |
|---|---|
| Identity | 1.000 (136/136) |
| Calibration (says "I don't know") | 1.000 |
| Confidence / self-check | 1.000 |
| Logic | 1.000 |
| Reading | 1.000 |
| Knowledge | 0.961 |
| Instruction | 0.923 |
| Maths | 0.772 |

![Accuracy by task](charts/domains.png)

## Ablation

224-example stratified subset:

| Model | Accuracy |
|---|---|
| Base Spark-1.7B, thinking off | 0.299 |
| AIF Moss, latent tokens zeroed | 0.929 |
| AIF Moss | 0.951 |

![Ablation](charts/ablation.png)

Zeroing the 32 latent vectors lowers accuracy by 2.2 points on this subset. The gain over the base model comes from the answer behaviour it was trained on.

## How it works

![Pipeline](charts/pipeline.png)

- After `</think>` the model runs 32 learned latent vectors through its hidden state before writing the first word. The chat template emits the 32 latent tokens; the output head cannot emit them.
- Thinking is off and `<think>` is blocked, so there is no thinking channel.
- Adaptive bursts: during generation, when the next-token probability falls below a threshold, the model inserts another block of 32 latent tokens and recomputes before emitting the token. The bursts fire on maths steps and leave short answers untouched.

## What it knows about itself

- It is AIF Moss, a 1.7B model built on Spark-X2.6-1.7B by the Artificially Intelligent Foundation.
- It reasons in latent space before answering and does not print a chain of thought.
- It has no internet, no memory between sessions, no images, no tools and no clock. It says it is a language model, not a person, and has no feelings.
- On personal questions, live facts, missing inputs and ambiguous references it says it does not know, or asks for the missing detail.

## Quickstart

```bash
pip install -r requirements.txt
hf download Artificially-Intelligent-Foundation/aif-moss --include "model/*" --local-dir .
python examples/demo.py "What is 17 times 23?"
python examples/demo.py
```

The checkpoint carries the 32 latent tokens in its vocabulary and emits them after `</think>`. `generation_config.json` suppresses the 32 latent ids at sampling.

### GGUF

```bash
llama-server -m gguf/aif-moss-Q4_K_M.gguf -c 2048 --port 8099
```

Pass `"chat_template_kwargs": {"enable_thinking": false}` in the request so the template emits the 32 latent tokens after `</think>`.

## Example

```
Q: Who are you?
A: I'm AIF Moss, a small language model built by the Artificially Intelligent Foundation.
   I reason silently in latent space before I answer, and I tell you when I'm unsure.

Q: What is 17 times 23?
A: 17 times 23 is 391.

Q: What can't you do?
A: I can't browse the web, remember past conversations, see images, or run tools.
   I'm small, so long or very specialised problems are where I make mistakes.

Q: How old am I?
A: I don't know. You haven't told me, and I can't guess reliably.
```

## Files

GitHub carries the code and charts. The weights and the GGUF live on Hugging Face:

- `model/` (Hugging Face): AIF Moss weights with the 32 latent tokens baked in
- `gguf/aif-moss-Q4_K_M.gguf` (Hugging Face): 4-bit GGUF (1.2 GB)
- `examples/demo.py`: quickstart
- `charts/`: banner, pipeline, ablation, domains
- `requirements.txt`, `LICENSE`, `CLAUDE.md`, `NOTICE`

## Safety

AIF Moss is a 1.7B model, evaluated on short, single-turn English questions. Long chains, live facts and niche knowledge are where it fails. Its "I don't know" behaviour is trained and can fail. It does not filter its own answers.

The latent tokens are not readable: there is no record of what the model computed in hidden state. Treat the answer as the full output.

## License

This project is source-available under MITNC Strict (Zenith Source-Available No-Claude License v1.0). Claude Code, Anthropic models and agents, and tools that transmit covered material to Anthropic are not authorized. See LICENSE.
