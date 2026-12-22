import os
import torch
import gradio as gr

from llm_basics import get_tokenizer
from modern_gpt import ModernGPT


# 1. Load model once at startup
CHECKPOINT = "modern_gpt_best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(
        f"'{CHECKPOINT}' not found. Run `python modern_gpt.py` first."
    )

tokenizer = get_tokenizer("gpt2")
eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
cfg = ckpt["config"]
model = ModernGPT(cfg)
model.load_state_dict(ckpt["model_state_dict"])
model.to(DEVICE)
model.eval()


# 2. Streaming KV-cached generator for Gradio
@torch.no_grad()
def generate_stream(prompt: str, max_new_tokens: int, temperature: float, top_k: int):
    prompt = prompt.strip()
    if not prompt:
        yield ""
        return

    token_ids = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    token_ids = token_ids[-(model.context_length - 1) :]
    idx = torch.tensor(token_ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    output_text = prompt
    yield output_text

    logits, kv_caches = model(idx, start_pos=0, return_caches=True)
    pos = idx.size(1)

    for _ in range(int(max_new_tokens)):
        next_logits = logits[:, -1, :]

        if top_k > 0:
            top_vals, _ = torch.topk(next_logits, min(int(top_k), next_logits.size(-1)))
            next_logits[next_logits < top_vals[:, [-1]]] = -float("inf")

        if temperature > 0.0:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)

        token_val = next_id.item()
        if token_val == eos_id:
            break

        output_text += tokenizer.decode([token_val])
        yield output_text

        if pos >= model.context_length:
            break

        logits, kv_caches = model(
            next_id, start_pos=pos, kv_caches=kv_caches, return_caches=True
        )
        pos += 1


# 3. Build the Web Interface
with gr.Blocks(title="ModernGPT Local Demo") as demo:
    gr.Markdown(
        f"# ModernGPT (Local)\n"
        f"Running `{CHECKPOINT}` on **{DEVICE}** "
        f"({cfg['n_layers']} layers, {cfg['embed_dim']} dim, ctx={cfg['context_length']})"
    )

    with gr.Row():
        with gr.Column(scale=2):
            prompt_box = gr.Textbox(
                label="Story Prompt",
                placeholder="Once upon a time, a little dog...",
                lines=3,
            )
            generate_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=1):
            max_tokens_slider = gr.Slider(
                minimum=10, maximum=200, value=100, step=10, label="Max New Tokens"
            )
            temp_slider = gr.Slider(
                minimum=0.0, maximum=1.5, value=0.7, step=0.05, label="Temperature (0 = greedy)"
            )
            topk_slider = gr.Slider(
                minimum=0, maximum=100, value=25, step=5, label="Top-k (0 = off)"
            )

    output_box = gr.Textbox(label="Generated Output", lines=10)

    gr.Examples(
        examples=[
            ["Once upon a time, a little dog"],
            ["One sunny morning, Maya found a"],
            ["The tiny robot looked at the"],
        ],
        inputs=prompt_box,
    )

    generate_btn.click(
        fn=generate_stream,
        inputs=[prompt_box, max_tokens_slider, temp_slider, topk_slider],
        outputs=output_box,
    )
    prompt_box.submit(
        fn=generate_stream,
        inputs=[prompt_box, max_tokens_slider, temp_slider, topk_slider],
        outputs=output_box,
    )


if __name__ == "__main__":
    demo.launch()