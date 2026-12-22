# LLM from Scratch (PyTorch)

A complete PyTorch pipeline for building, training, fine-tuning, and running a GPT-style language model locally.

## Files
- `llm_basics.py` — BPE tokenizer wrapper, sliding-window DataLoader, and causal self-attention
- `train_gpt.py` — Mini GPT model & pretraining loop
- `sft_gpt.py` — Supervised Fine-Tuning (SFT) with loss masking
- `dpo_gpt.py` — Direct Preference Optimization (DPO)
- `chat.py` — Interactive terminal chat for the mini GPT checkpoint
- `download_tinystories.py` — Streams and tokenizes `roneneldan/TinyStories` into `uint16` `.bin` files
- `modern_gpt.py` — Upgraded model with RMSNorm, RoPE, SwiGLU, GQA, KV caching, `np.memmap`, cosine warmup, gradient accumulation, and `bfloat16`
- `chat_modern.py` — Streaming terminal interface with KV caching
- `web_ui.py` — Local Gradio web interface

## Quick Start
```bash
pip install -r requirements.txt
python download_tinystories.py
python modern_gpt.py
python web_ui.py