import argparse
import os
import torch

from llm_basics import get_tokenizer
from modern_gpt import ModernGPT


def load_modern_model(checkpoint_path: str, device: str) -> tuple[ModernGPT, dict]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint '{checkpoint_path}' not found. Run `python modern_gpt.py` first."
        )
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]

    model = ModernGPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


@torch.no_grad()
def stream_with_kv_cache(
    model: ModernGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int | None = 25,
    device: str = "cpu",
):
    model.eval()
    eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
    token_ids = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    token_ids = token_ids[-(model.context_length - 1) :]
    idx = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)

    # Print the prompt first
    print(f"\n{prompt}", end="", flush=True)

    # Prefill KV cache with the prompt
    logits, kv_caches = model(idx, start_pos=0, return_caches=True)
    pos = idx.size(1)

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :]
        if top_k is not None and top_k > 0:
            top_vals, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < top_vals[:, [-1]]] = -float("inf")

        if temperature > 0.0:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)

        token_val = next_id.item()
        if token_val == eos_id:
            break

        # Decode and print just this new token immediately
        piece = tokenizer.decode([token_val])
        print(piece, end="", flush=True)

        if pos >= model.context_length:
            break

        logits, kv_caches = model(
            next_id, start_pos=pos, kv_caches=kv_caches, return_caches=True
        )
        pos += 1

    print("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive streaming KV-cached generator for ModernGPT."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="modern_gpt_best.pt",
        help="Path to .pt checkpoint (default: modern_gpt_best.pt)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (0 = greedy)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=25,
        help="Top-k sampling limit (0 = disabled)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100,
        help="Max new tokens to generate per prompt",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = get_tokenizer("gpt2")
    model, cfg = load_modern_model(args.checkpoint, device)

    temperature = max(0.0, args.temp)
    top_k = args.topk if args.topk > 0 else None
    max_new_tokens = max(1, args.max_tokens)

    print(
        f"Loaded {args.checkpoint} on {device} "
        f"(layers={cfg['n_layers']}, dim={cfg['embed_dim']}, ctx={cfg['context_length']})"
    )
    print(f"Settings: temp={temperature}, top_k={top_k}, max_tokens={max_new_tokens}")
    print("Commands: /temp <float>, /topk <int>, /tokens <int>, /settings, /quit\n")

    while True:
        try:
            prompt = input("Prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not prompt:
            continue

        if prompt.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Exiting.")
            break

        if prompt.startswith("/temp "):
            try:
                temperature = max(0.0, float(prompt.split(maxsplit=1)[1]))
                print(f"  -> temperature set to {temperature}\n")
            except ValueError:
                print("  -> Usage: /temp 0.7 (use 0 for greedy decoding)\n")
            continue

        if prompt.startswith("/topk "):
            try:
                val = int(prompt.split(maxsplit=1)[1])
                top_k = val if val > 0 else None
                print(f"  -> top_k set to {top_k}\n")
            except ValueError:
                print("  -> Usage: /topk 25 (use 0 to disable)\n")
            continue

        if prompt.startswith("/tokens "):
            try:
                max_new_tokens = max(1, int(prompt.split(maxsplit=1)[1]))
                print(f"  -> max_tokens set to {max_new_tokens}\n")
            except ValueError:
                print("  -> Usage: /tokens 120\n")
            continue

        if prompt == "/settings":
            print(
                f"  -> temp={temperature}, top_k={top_k}, max_tokens={max_new_tokens}\n"
            )
            continue

        stream_with_kv_cache(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )


if __name__ == "__main__":
    main()