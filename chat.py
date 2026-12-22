import argparse
import torch

from llm_basics import get_tokenizer
from train_gpt import GPTModel
from sft_gpt import format_prompt


@torch.no_grad()
def generate_reply(
    model: GPTModel,
    tokenizer,
    instruction: str,
    max_new_tokens: int = 24,
    temperature: float = 0.0,
    top_k: int | None = 25,
    device: str = "cpu",
) -> str:
    model.eval()
    eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    prompt_text = format_prompt(instruction)
    idx = torch.tensor(
        tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"}),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    prompt_len = idx.size(1)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.context_length :]
        logits = model(idx_cond)[:, -1, :]

        if top_k is not None and top_k > 0:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < top_vals[:, [-1]]] = -float("inf")

        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, next_id), dim=1)
        if next_id.item() == eos_id:
            break

    reply_ids = idx[0, prompt_len:].tolist()
    if reply_ids and reply_ids[-1] == eos_id:
        reply_ids = reply_ids[:-1]

    return tokenizer.decode(reply_ids).strip()


def load_model(checkpoint_path: str, device: str) -> tuple[GPTModel, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, cfg


def main():
    parser = argparse.ArgumentParser(description="Interactive terminal chat for your GPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="mini_gpt_dpo.pt", help="Path to .pt checkpoint")
    parser.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--topk", type=int, default=25, help="Top-k sampling limit (0 = disabled)")
    parser.add_argument("--max-tokens", type=int, default=24, help="Max tokens per reply")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    tokenizer = get_tokenizer("gpt2")
    model, cfg = load_model(args.checkpoint, device)

    temperature = max(0.0, args.temp)
    top_k = args.topk if args.topk > 0 else None
    max_new_tokens = max(1, args.max_tokens)

    print(f"Loaded {args.checkpoint} on {device} (context_length={cfg['context_length']})")
    print(f"Settings: temp={temperature}, top_k={top_k}, max_tokens={max_new_tokens}")
    print("Commands: /temp <float>, /topk <int>, /tokens <int>, /settings, /quit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            print("Exiting.")
            break

        if user_input.startswith("/temp "):
            try:
                temperature = max(0.0, float(user_input.split(maxsplit=1)[1]))
                print(f"  -> temperature set to {temperature}\n")
            except ValueError:
                print("  -> Usage: /temp 0.7 (use 0 for greedy decoding)\n")
            continue

        if user_input.startswith("/topk "):
            try:
                val = int(user_input.split(maxsplit=1)[1])
                top_k = val if val > 0 else None
                print(f"  -> top_k set to {top_k}\n")
            except ValueError:
                print("  -> Usage: /topk 20 (use 0 to disable)\n")
            continue

        if user_input.startswith("/tokens "):
            try:
                max_new_tokens = max(1, int(user_input.split(maxsplit=1)[1]))
                print(f"  -> max_tokens set to {max_new_tokens}\n")
            except ValueError:
                print("  -> Usage: /tokens 32\n")
            continue

        if user_input == "/settings":
            print(f"  -> temp={temperature}, top_k={top_k}, max_tokens={max_new_tokens}\n")
            continue

        reply = generate_reply(
            model=model,
            tokenizer=tokenizer,
            instruction=user_input,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )
        print(f"Assistant: {reply}\n")


if __name__ == "__main__":
    main()