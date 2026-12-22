import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from llm_basics import get_tokenizer


# ---------------------------------------------------------
# 1. RMSNorm
# ---------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(norm + self.eps) * self.weight


# ---------------------------------------------------------
# 2. RoPE (Rotary Positional Embeddings)
# ---------------------------------------------------------
def precompute_rope_cache(
    context_length: int, head_dim: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(context_length).float()
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


# ---------------------------------------------------------
# 3. SwiGLU Feed-Forward Network
# ---------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(x))


# ---------------------------------------------------------
# 4. Grouped-Query Attention (GQA) with RoPE & KV Caching
# ---------------------------------------------------------
class ModernCausalAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["embed_dim"]
        self.num_heads = cfg["num_heads"]
        self.num_kv_heads = cfg.get("num_kv_heads", self.num_heads)

        assert dim % self.num_heads == 0, "embed_dim must be divisible by num_heads"
        assert self.num_heads % self.num_kv_heads == 0, (
            "num_heads must be divisible by num_kv_heads"
        )

        self.head_dim = dim // self.num_heads
        self.group_size = self.num_heads // self.num_kv_heads
        self.dropout_p = cfg["dropout"]

        self.w_q = nn.Linear(dim, self.num_heads * self.head_dim, bias=False)
        self.w_k = nn.Linear(dim, self.num_kv_heads * self.head_dim, bias=False)
        self.w_v = nn.Linear(dim, self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, seq_len, dim = x.shape

        q = self.w_q(x).view(b, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        new_cache = (k, v)

        if self.group_size > 1:
            k_attn = k.repeat_interleave(self.group_size, dim=1)
            v_attn = v.repeat_interleave(self.group_size, dim=1)
        else:
            k_attn, v_attn = k, v

        out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=(seq_len > 1),
        )

        out = out.transpose(1, 2).contiguous().view(b, seq_len, dim)
        return self.out_proj(out), new_cache


# ---------------------------------------------------------
# 5. Transformer Block & Full ModernGPT Model
# ---------------------------------------------------------
class ModernTransformerBlock(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dim = cfg["embed_dim"]
        hidden_dim = cfg.get("hidden_dim", ((int(dim * 8 / 3) + 63) // 64) * 64)

        self.norm1 = RMSNorm(dim)
        self.attn = ModernCausalAttention(cfg)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim, dropout=cfg["dropout"])
        self.drop_resid = nn.Dropout(cfg["dropout"])

    def forward(self, x, cos, sin, kv_cache=None):
        attn_out, new_cache = self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + self.drop_resid(attn_out)
        x = x + self.drop_resid(self.ffn(self.norm2(x)))
        return x, new_cache


class ModernGPT(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.context_length = cfg["context_length"]
        head_dim = cfg["embed_dim"] // cfg["num_heads"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["embed_dim"])
        self.drop_emb = nn.Dropout(cfg["dropout"])
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["embed_dim"])
        self.out_head = nn.Linear(cfg["embed_dim"], cfg["vocab_size"], bias=False)
        self.out_head.weight = self.tok_emb.weight  # Weight tying

        cos, sin = precompute_rope_cache(self.context_length, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        in_idx: torch.Tensor,
        start_pos: int = 0,
        kv_caches=None,
        return_caches: bool = False,
    ):
        _, seq_len = in_idx.shape
        if start_pos + seq_len > self.context_length:
            raise ValueError(
                f"Position {start_pos + seq_len} exceeds context_length {self.context_length}"
            )

        x = self.drop_emb(self.tok_emb(in_idx))
        cos = self.rope_cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)

        new_caches = []
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, updated_cache = block(x, cos, sin, kv_cache=layer_cache)
            if return_caches:
                new_caches.append(updated_cache)

        logits = self.out_head(self.final_norm(x))
        return (logits, new_caches) if return_caches else logits


# ---------------------------------------------------------
# 6. Memory-Mapped Dataset Loader
# ---------------------------------------------------------
class MemmapGPTDataset(Dataset):
    def __init__(self, bin_path: str, max_length: int, stride: int | None = None):
        self.bin_path = bin_path
        self.max_length = max_length
        self.stride = stride if stride is not None else max_length

        mem = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.num_tokens = len(mem)
        del mem

        if self.num_tokens <= max_length:
            raise ValueError(
                f"{bin_path} has only {self.num_tokens} tokens, "
                f"too short for max_length={max_length}."
            )
        self.num_samples = (self.num_tokens - max_length - 1) // self.stride + 1
        self._data = None

    def _get_memmap(self):
        if self._data is None:
            self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        return self._data

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int):
        data = self._get_memmap()
        start = idx * self.stride
        chunk = data[start : start + self.max_length + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def create_memmap_dataloader(
    bin_path: str,
    batch_size: int = 8,
    max_length: int = 256,
    stride: int | None = None,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = MemmapGPTDataset(bin_path, max_length=max_length, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


# ---------------------------------------------------------
# 7. Cosine LR Schedule with Warmup & KV-Cached Generation
# ---------------------------------------------------------
def get_lr(
    step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def generate_with_kv_cache(
    model: ModernGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_k: int | None = 25,
    device: str = "cpu",
) -> str:
    model.eval()
    eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]
    token_ids = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    token_ids = token_ids[-(model.context_length - 1) :]
    idx = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)

    logits, kv_caches = model(idx, start_pos=0, return_caches=True)
    pos = idx.size(1)
    generated = []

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
        generated.append(token_val)
        if pos >= model.context_length:
            break

        logits, kv_caches = model(
            next_id, start_pos=pos, kv_caches=kv_caches, return_caches=True
        )
        pos += 1

    return tokenizer.decode(token_ids + generated)

@torch.no_grad()
def estimate_val_loss(
    model: ModernGPT,
    val_loader: DataLoader,
    device: str,
    use_bf16: bool,
    max_batches: int = 25,
) -> float:
    model.eval()
    losses = []
    for i, (x_batch, y_batch) in enumerate(val_loader):
        if i >= max_batches:
            break
        x_batch = x_batch.to(device, non_blocking=(device == "cuda"))
        y_batch = y_batch.to(device, non_blocking=(device == "cuda"))
        with torch.amp.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=use_bf16
        ):
            logits = model(x_batch)
            loss = F.cross_entropy(logits.flatten(0, 1), y_batch.flatten())
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("nan")

# ---------------------------------------------------------
# 8. Main Training Loop (RTX 3050 4 GB Config)
# ---------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    if not os.path.exists("data/train.bin") or not os.path.exists("data/val.bin"):
        raise FileNotFoundError(
            "data/train.bin or data/val.bin not found. Run `python download_tinystories.py` first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = get_tokenizer("gpt2")

    cfg = {
        "vocab_size": tokenizer.n_vocab,  # 50,257 (GPT-2 BPE)
        "context_length": 256,
        "embed_dim": 256,
        "num_heads": 8,
        "num_kv_heads": 4,                # GQA: 2x smaller KV cache
        "n_layers": 6,
        "dropout": 0.1,
    }

    train_loader = create_memmap_dataloader(
        "data/train.bin",
        batch_size=8,                     # Drop to 4 if you hit CUDA OOM
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    val_loader = create_memmap_dataloader(
        "data/val.bin",
        batch_size=8,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=False,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )

    model = ModernGPT(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Initialized ModernGPT with {params:,} parameters")

    num_epochs = 2
    grad_accum_steps = 8                  # Effective batch = 8 * 8 = 64 sequences
    max_lr = 5e-4
    min_lr = 5e-5
    eval_every = 100                      # Evaluate val.bin every 100 optimizer steps
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    max_steps = num_epochs * steps_per_epoch
    warmup_steps = max(1, int(0.1 * max_steps))

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)

    # Resume automatically if a previous run saved modern_gpt_last.pt
    RESUME = True
    last_ckpt_path = "modern_gpt_last.pt"
    best_ckpt_path = "modern_gpt_best.pt"
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")

    if RESUME and os.path.exists(last_ckpt_path):
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_val_loss = ckpt["best_val_loss"]
        print(
            f"Resumed from {last_ckpt_path} "
            f"(next_epoch={start_epoch}, global_step={global_step}, best_val={best_val_loss:.3f})"
        )

    print(
        f"bfloat16={use_bf16} | micro_batch={train_loader.batch_size} | "
        f"grad_accum={grad_accum_steps} | total_opt_steps={max_steps}\n"
    )

    lr = max_lr
    for epoch in range(start_epoch, num_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        num_batches = len(train_loader)

        for micro_idx, (x_batch, y_batch) in enumerate(train_loader, start=1):
            x_batch = x_batch.to(device, non_blocking=(device == "cuda"))
            y_batch = y_batch.to(device, non_blocking=(device == "cuda"))

            window_start = ((micro_idx - 1) // grad_accum_steps) * grad_accum_steps
            window_size = min(grad_accum_steps, num_batches - window_start)

            with torch.amp.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=use_bf16
            ):
                logits = model(x_batch)
                loss = F.cross_entropy(logits.flatten(0, 1), y_batch.flatten())

            (loss / window_size).backward()
            total_loss += loss.item()

            if (micro_idx % grad_accum_steps == 0) or (micro_idx == num_batches):
                lr = get_lr(global_step, max_steps, warmup_steps, max_lr, min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step == 1 or global_step % 50 == 0:
                    print(
                        f"Epoch {epoch}/{num_epochs} | step {global_step}/{max_steps} | "
                        f"lr={lr:.2e} | train_loss={total_loss / micro_idx:.3f}"
                    )

                if global_step % eval_every == 0:
                    val_loss = estimate_val_loss(model, val_loader, device, use_bf16)
                    print(f"  [eval] step {global_step} | val_loss={val_loss:.3f}")
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save(
                            {
                                "config": cfg,
                                "model_state_dict": model.state_dict(),
                                "val_loss": val_loss,
                                "global_step": global_step,
                            },
                            best_ckpt_path,
                        )
                        print(f"  -> New best checkpoint saved to {best_ckpt_path}")

        # End-of-epoch validation + resumable checkpoint
        val_loss = estimate_val_loss(model, val_loader, device, use_bf16)
        print(
            f"--- Finished epoch {epoch} | "
            f"train_loss={total_loss / num_batches:.3f} | val_loss={val_loss:.3f} ---"
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "config": cfg,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "global_step": global_step,
                },
                best_ckpt_path,
            )
            print(f"  -> New best checkpoint saved to {best_ckpt_path}")

        torch.save(
            {
                "config": cfg,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
            },
            last_ckpt_path,
        )
        print(f"  -> Resumable checkpoint saved to {last_ckpt_path}\n")

    print("\n=== Sample Story Generation (KV Cache) ===")
    print(
        generate_with_kv_cache(
            model,
            tokenizer,
            prompt="Once upon a time, a little dog",
            max_new_tokens=50,
            temperature=0.7,
            top_k=25,
            device=device,
        )
    )