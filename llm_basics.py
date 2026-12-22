import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import tiktoken


# ---------------------------------------------------------
# 1. BPE Tokenizer Wrapper (GPT-2 Byte Pair Encoding)
# ---------------------------------------------------------
def get_tokenizer(encoding_name: str = "gpt2"):
    return tiktoken.get_encoding(encoding_name)


# ---------------------------------------------------------
# 2. Sliding-Window Dataset & DataLoader
# ---------------------------------------------------------
class GPTDataset(Dataset):
    """Splits tokenized text into overlapping (input, target) chunks
    where each target sequence is the input shifted right by 1 token.
    """
    def __init__(self, text: str, tokenizer, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

        # Ensure there is at least one chunk
        if len(token_ids) <= max_length:
            raise ValueError(
                f"Text is too short ({len(token_ids)} tokens) for max_length={max_length}. "
                "Add more text or lower max_length."
            )

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    text: str,
    batch_size: int = 2,
    max_length: int = 8,
    stride: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
):
    tokenizer = get_tokenizer("gpt2")
    dataset = GPTDataset(text, tokenizer, max_length=max_length, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


# ---------------------------------------------------------
# 3. Multi-Head Causal Self-Attention
# ---------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        num_heads: int,
        dropout: float = 0.1,
        qkv_bias: bool = False,
        use_sdpa: bool = True,
    ):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.use_sdpa = use_sdpa

        # Linear projections for Query, Key, and Value
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Output projection combining all heads
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout

        # Upper-triangular mask for manual attention (1s above diagonal = masked out)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, d_in = x.shape

        # Project inputs: (b, num_tokens, d_out)
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into heads: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_sdpa:
            # Fast fused PyTorch implementation (FlashAttention / Memory-Efficient when available)
            context_vec = F.scaled_dot_product_attention(
                queries,
                keys,
                values,
                attn_mask=None,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Explicit step-by-step math so you can inspect every operation
            attn_scores = queries @ keys.transpose(2, 3)  # (b, num_heads, num_tokens, num_tokens)
            mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
            attn_scores.masked_fill_(mask_bool, -torch.inf)

            attn_weights = torch.softmax(attn_scores / (self.head_dim ** 0.5), dim=-1)
            attn_weights = self.dropout(attn_weights)
            context_vec = attn_weights @ values

        # Recombine heads: (b, num_heads, num_tokens, head_dim) -> (b, num_tokens, d_out)
        context_vec = context_vec.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


# ---------------------------------------------------------
# 4. End-to-End Verification Test
# ---------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(42)

    sample_text = (
        "Building a large language model from scratch is one of the best ways "
        "to understand how modern AI actually works under the hood. "
        "Every token attends only to itself and the tokens that came before it."
    )

    # Step 1 & 2: Tokenize and load a single batch
    tokenizer = get_tokenizer("gpt2")
    max_length = 8
    embed_dim = 64

    dataloader = create_dataloader(
        sample_text,
        batch_size=2,
        max_length=max_length,
        stride=4,
        shuffle=False,
    )
    inputs, targets = next(iter(dataloader))

    print("=== Tokenization & DataLoader Check ===")
    print("Input batch shape :", inputs.shape)   # (2, 8)
    print("Target batch shape:", targets.shape)  # (2, 8)
    print("Decoded input[0]  :", repr(tokenizer.decode(inputs[0].tolist())))
    print("Decoded target[0] :", repr(tokenizer.decode(targets[0].tolist())))

    # Step 3: Add token embeddings + positional embeddings
    vocab_size = tokenizer.n_vocab  # 50,257 for GPT-2
    token_embedding = nn.Embedding(vocab_size, embed_dim)
    pos_embedding = nn.Embedding(max_length, embed_dim)

    tok_emb = token_embedding(inputs)  # (2, 8, 64)
    pos_emb = pos_embedding(torch.arange(max_length))  # (8, 64)
    x = tok_emb + pos_emb  # (2, 8, 64)

    # Step 4: Pass through Causal Self-Attention (compare SDPA vs. manual math)
    attn_manual = CausalSelfAttention(
        d_in=embed_dim, d_out=embed_dim, context_length=max_length,
        num_heads=4, dropout=0.0, use_sdpa=False
    )
    attn_sdpa = CausalSelfAttention(
        d_in=embed_dim, d_out=embed_dim, context_length=max_length,
        num_heads=4, dropout=0.0, use_sdpa=True
    )
    # Copy weights so both layers compute the exact same math
    attn_sdpa.load_state_dict(attn_manual.state_dict())

    out_manual = attn_manual(x)
    out_sdpa = attn_sdpa(x)

    print("\n=== Causal Self-Attention Check ===")
    print("Output shape      :", out_sdpa.shape)  # (2, 8, 64)
    print("Manual == SDPA?   :", torch.allclose(out_manual, out_sdpa, atol=1e-6))