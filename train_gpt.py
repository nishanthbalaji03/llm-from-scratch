import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_basics import CausalSelfAttention, create_dataloader, get_tokenizer


# ---------------------------------------------------------
# 1. Feed-Forward Network (MLP)
# ---------------------------------------------------------
class FeedForward(nn.Module):
    """Expands each token embedding 4x, applies GELU, and projects back down."""

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------
# 2. Pre-Norm Transformer Block
# ---------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg["embed_dim"])
        self.attn = CausalSelfAttention(
            d_in=cfg["embed_dim"],
            d_out=cfg["embed_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["num_heads"],
            dropout=cfg["dropout"],
            qkv_bias=cfg["qkv_bias"],
            use_sdpa=True,
        )
        self.norm2 = nn.LayerNorm(cfg["embed_dim"])
        self.ffn = FeedForward(cfg["embed_dim"], dropout=cfg["dropout"])
        self.drop_resid = nn.Dropout(cfg["dropout"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention sub-layer with residual (skip) connection
        x = x + self.drop_resid(self.attn(self.norm1(x)))
        # Feed-forward sub-layer with residual (skip) connection
        x = x + self.drop_resid(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------
# 3. Full GPT (Decoder-Only) Model
# ---------------------------------------------------------
class GPTModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.context_length = cfg["context_length"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["embed_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["embed_dim"])
        self.drop_emb = nn.Dropout(cfg["dropout"])

        self.blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = nn.LayerNorm(cfg["embed_dim"])
        self.out_head = nn.Linear(cfg["embed_dim"], cfg["vocab_size"], bias=False)

        # Weight tying: share input embedding and output projection weights
        self.out_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = in_idx.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Input length {seq_len} exceeds context_length {self.context_length}"
            )

        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)

        x = self.blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)  # (batch_size, seq_len, vocab_size)
        return logits


# ---------------------------------------------------------
# 4. Text Generation (Greedy or Temperature + Top-k)
# ---------------------------------------------------------
@torch.no_grad()
def generate_text(
    model: GPTModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_k: int | None = 25,
    device: str = "cpu",
) -> str:
    model.eval()
    idx = torch.tensor(
        tokenizer.encode(prompt, allowed_special={"<|endoftext|>"}),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)  # (1, prompt_len)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.context_length :]
        logits = model(idx_cond)[:, -1, :]  # Only inspect the last token position

        if top_k is not None:
            top_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < top_vals[:, [-1]]] = -float("inf")

        if temperature > 0.0:
            probs = torch.softmax(logits / temperature, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

    return tokenizer.decode(idx.squeeze(0).tolist())


# ---------------------------------------------------------
# 5. Loss Evaluation & Training Loop
# ---------------------------------------------------------
def compute_batch_loss(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


@torch.no_grad()
def evaluate_loader(model, loader, device):
    model.eval()
    losses = [compute_batch_loss(x, y, model, device).item() for x, y in loader]
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")


def train_model(
    model: GPTModel,
    train_loader,
    val_loader,
    optimizer,
    tokenizer,
    num_epochs: int = 10,
    eval_every: int = 2,
    sample_prompt: str = "Building a large language model",
    device: str = "cpu",
):
    model.to(device)
    for epoch in range(1, num_epochs + 1):
        model.train()
        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            loss = compute_batch_loss(x_batch, y_batch, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if epoch == 1 or epoch % eval_every == 0:
            train_loss = evaluate_loader(model, train_loader, device)
            val_loss = evaluate_loader(model, val_loader, device)
            print(
                f"Epoch {epoch:02d}/{num_epochs} | "
                f"train_loss={train_loss:.3f} | val_loss={val_loss:.3f}"
            )
            sample = generate_text(
                model,
                tokenizer,
                prompt=sample_prompt,
                max_new_tokens=20,
                temperature=0.7,
                top_k=10,
                device=device,
            )
            print(f"  Sample: {sample!r}\n")


# ---------------------------------------------------------
# 6. Run End-to-End Training & Save Checkpoint
# ---------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    tokenizer = get_tokenizer("gpt2")

    # Small laptop-friendly GPT config (swap values up for larger GPUs)
    cfg = {
        "vocab_size": tokenizer.n_vocab,  # 50,257 for GPT-2
        "context_length": 32,
        "embed_dim": 128,
        "num_heads": 4,
        "n_layers": 2,
        "dropout": 0.1,
        "qkv_bias": False,
    }

    # Tiny built-in corpus so the script runs immediately.
    # For real pretraining, replace this with: open("my_corpus.txt", encoding="utf-8").read()
    paragraph = (
        "Building a large language model from scratch teaches you how modern AI predicts text. "
        "Each token passes through embeddings, causal self-attention, and feed-forward layers. "
        "During pretraining, the optimizer lowers cross-entropy loss by shifting probabilities "
        "toward the actual next token in the sequence. "
    )
    corpus = paragraph * 25

    split_idx = int(0.85 * len(corpus))
    train_text = corpus[:split_idx]
    val_text = corpus[split_idx:]

    train_loader = create_dataloader(
        train_text,
        batch_size=4,
        max_length=cfg["context_length"],
        stride=16,
        shuffle=True,
        drop_last=True,
    )
    val_loader = create_dataloader(
        val_text,
        batch_size=2,
        max_length=cfg["context_length"],
        stride=16,
        shuffle=False,
        drop_last=False,
    )

    model = GPTModel(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized GPTModel with {total_params:,} parameters\n")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        tokenizer=tokenizer,
        num_epochs=10,
        eval_every=2,
        sample_prompt="Building a large language model",
        device=device,
    )

    torch.save({"config": cfg, "model_state_dict": model.state_dict()}, "mini_gpt.pt")
    print("Saved checkpoint to mini_gpt.pt")