---
license: apache-2.0
library_name: mlx
pipeline_tag: text-generation
language:
- en
base_model: alfiwillianz/Nanbeige4.3-3B-Abliterated
datasets:
- openai/gsm8k
tags:
- mlx
- nanbeige
- mixture-of-experts
- math
- 4-bit
- custom_code
---

# Nanbeige4.3-3B Math MoE 4-bit

A small math fine-tune for Apple Silicon. Two new sparse feed-forward layers sit between Nanbeige's final normalization and its vocabulary projection. At each layer, a learned router chooses two of four SwiGLU experts per token and weights them by a softmax over the two selected logits. The original 22 transformer blocks still run twice with shared weights.

[Hugging Face model](https://huggingface.co/Lucasgitguy-co/Nanbeige4.3-3B-Math-MoE-4bit) · [GitHub code](https://github.com/Gitguy268/nanbeige43-math-moe) · [GitHub weights](https://github.com/Gitguy268/nanbeige43-math-moe/releases/tag/v1.0.0)

## Run on a Mac

Tested with Python 3.12 on an M4 with 16 GB of unified memory. Use the supplied MLX implementation. Standard Transformers and GGUF loaders do not implement these sparse layers.

```sh
git clone https://github.com/Gitguy268/nanbeige43-math-moe.git
cd nanbeige43-math-moe
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py "A shop sells 8 boxes of 6 pens and 5 single pens. How many pens did it sell?"
```

The runner uses the local [moe.py](https://github.com/Gitguy268/nanbeige43-math-moe/blob/main/moe.py) with MLX-LM's custom model loader. Review it before running. The first call downloads the weights from Hugging Face. Set `HF_HOME` to choose a cache directory, or pass `--model /path/to/release` to use local files. For the GitHub release, download all assets into one directory and run `shasum -a 256 -c SHA256SUMS` there.

## Training and validation

The [source checkpoint](https://huggingface.co/alfiwillianz/Nanbeige4.3-3B-Abliterated/tree/9bd929b39cb34d1a4f378387bad1b23039c56b2e) contains 4,169,800,704 parameters including embeddings and output projection. Its matrix weights were quantized to 4 bits in groups of 64. All original parameters were frozen. The two added layers have eight experts in total, each with intermediate width 128. Their weights and routers use FP32. Every token uses the full backbone plus four experts. Sparse routing here does not reduce backbone compute.

Training ran locally on an Apple M4. We shuffled the [GSM8K training split](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) with seed 43, removed calculator annotations and kept examples up to 192 tokens including the chat template. The first 32 eligible problems were reserved for validation, the next 256 for training. We cached the frozen model's states using teacher forcing in non-thinking mode and trained on solution tokens and the end marker only.

Training used three epochs of AdamW, learning rate 0.0003, weight decay 0.01, gradient norm limit 1, batches of 128 token positions and a load-balancing loss with coefficient 0.25 per layer. The checkpoint with lowest validation negative log-likelihood was retained.

The released checkpoint is epoch 2 with 9,461,760 trained parameters. All eight experts were used. Across 1,982 validation tokens, each expert received 18.6–29.4% of its layer's selections. A pilot run with a weaker balancing term (0.01) had slightly lower loss (0.967) but routed at least 97% of tokens to the same two experts in the first layer. We chose the more balanced model.

| Model | Loss in nats per solution token ↓ | Next-token accuracy ↑ |
| --- | ---: | ---: |
| Frozen 4-bit backbone | 1.719 | 73.56% |
| Backbone with sparse layers | 0.982 | 78.46% |

These are teacher-forced token metrics on the same small validation set used for checkpoint selection. They do not measure problem-solving accuracy or establish general reasoning improvements. No official GSM8K test score is claimed.

On the first 16 GSM8K test questions, the last number in the generated text matched the reference on **8/16** for the released model and **3/16** for the 4-bit backbone. Both used greedy decoding with the same prompt and a 192-token budget. This short limit truncated several verbose baseline solutions. The check rewards concision and may count an intermediate number, so it cannot establish a general gain in mathematical reasoning.

The source checkpoint was modified to reduce refusals. Outputs can be unsafe or incorrect. Check calculations independently.

## Reproduce

From the repository with dependencies installed, choose a fresh working directory with at least 15 GB free. The first two commands below run small checks and obtain the pinned inputs.

```sh
work=/Volumes/SDrive/nanbeige-reproduction
python test_moe.py
./download.sh "$work"
python prepare.py "$work"
python features.py "$work"
python train.py "$work"
python check.py "$work"
python evaluate.py "$work" q4
python evaluate.py "$work" release
```

The model is written to `$work/release`. Its third shard contains the trained experts and routers. The first two contain the quantized backbone. All three are needed. See [metrics.json](https://github.com/Gitguy268/nanbeige43-math-moe/blob/main/metrics.json) for each epoch and per-expert selection counts. Floating-point results may vary by platform.

## License and credits

Apache License 2.0. See LICENSE and NOTICE. Derived from [Nanbeige LLM Lab](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) via [alfiwillianz](https://huggingface.co/alfiwillianz/Nanbeige4.3-3B-Abliterated). Uses [MLX-LM](https://github.com/ml-explore/mlx-lm) and [GSM8K](https://huggingface.co/datasets/openai/gsm8k) from OpenAI. Dataset examples are excluded from the release.
