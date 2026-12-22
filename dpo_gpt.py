import copy
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from llm_basics import get_tokenizer
from train_gpt import GPTModel
from sft_gpt import format_prompt, generate_reply


# ---------------------------------------------------------
# 1. Preference Dataset (prompt, chosen, rejected)
# ---------------------------------------------------------
class PreferenceDataset(Dataset):
    """Tokenizes (instruction, chosen, rejected) triplets and builds binary masks
    so log-probabilities are summed only over the assistant's response tokens.
    """

    def __init__(self, data: list[dict], tokenizer, context_length: int):
        self.samples = []
        self.eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

        for item in data:
            prompt_ids = tokenizer.encode(
                format_prompt(item["instruction"]), allowed_special={"<|endoftext|>"}
            )
            chosen_ids = tokenizer.encode(item["chosen"].strip(), allowed_special={"<|endoftext|>"})
            rejected_ids = tokenizer.encode(item["rejected"].strip(), allowed_special={"<|endoftext|>"})

            c_x, c_y, c_mask = self._build_pair(prompt_ids, chosen_ids, context_length)
            r_x, r_y, r_mask = self._build_pair(prompt_ids, rejected_ids, context_length)

            self.samples.append((c_x, c_y, c_mask, r_x, r_y, r_mask))

    def _build_pair(self, prompt_ids: list[int], resp_ids: list[int], context_length: int):
        full_ids = (prompt_ids + resp_ids + [self.eos_id])[: context_length + 1]
        x = full_ids[:-1]
        y = full_ids[1:]

        # Mask = 1 on response tokens (+ EOS), 0 on prompt tokens
        mask = [0] * len(y)
        start = max(0, len(prompt_ids) - 1)
        for i in range(start, len(y)):
            mask[i] = 1
        return x, y, mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_dpo_collate_fn(pad_token_id: int):
    def pad_group(seqs, pad_val):
        max_len = max(len(s) for s in seqs)
        return torch.tensor(
            [s + [pad_val] * (max_len - len(s)) for s in seqs], dtype=torch.long
        )

    def collate(batch):
        c_x, c_y, c_mask, r_x, r_y, r_mask = zip(*batch)
        return (
            pad_group(c_x, pad_token_id),
            pad_group(c_y, pad_token_id),
            pad_group(c_mask, 0).float(),
            pad_group(r_x, pad_token_id),
            pad_group(r_y, pad_token_id),
            pad_group(r_mask, 0).float(),
        )

    return collate


# ---------------------------------------------------------
# 2. Sequence Log-Probabilities & DPO Loss
# ---------------------------------------------------------
def sequence_logprobs(
    model: GPTModel,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Computes the sum of token log-probabilities over the response region only."""
    logits = model(input_ids)  # (batch, seq_len, vocab_size)
    log_probs = F.log_softmax(logits, dim=-1)

    # Gather log P(target_id | context) for each position
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    # Zero out prompt & padding positions, then sum over sequence length
    return (token_log_probs * response_mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    beta: float = 0.1,
):
    chosen_rewards = beta * (policy_chosen_lp - ref_chosen_lp)
    rejected_rewards = beta * (policy_rejected_lp - ref_rejected_lp)
    logits = chosen_rewards - rejected_rewards

    loss = -F.logsigmoid(logits).mean()
    accuracy = (chosen_rewards > rejected_rewards).float().mean()
    margin = logits.mean()
    return loss, accuracy, margin


# ---------------------------------------------------------
# 3. Run DPO Alignment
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

    # 1. Load your SFT checkpoint as the trainable policy model
    ckpt = torch.load("mini_gpt_sft.pt", map_location=device, weights_only=True)
    cfg = ckpt["config"]

    policy_model = GPTModel(cfg)
    policy_model.load_state_dict(ckpt["model_state_dict"])
    policy_model.to(device)

    # 2. Freeze an identical reference copy (pi_ref)
    ref_model = copy.deepcopy(policy_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False
    print("Loaded mini_gpt_sft.pt into policy_model and frozen ref_model")

    # 3. Tiny preference dataset sized for context_length=32
    dpo_data = [
        {
            "instruction": "Say hello.",
            "chosen": "Hello! How can I help you?",
            "rejected": "Go away.",
        },
        {
            "instruction": "What is an LLM?",
            "chosen": "A model that predicts the next token.",
            "rejected": "A kind of toaster.",
        },
        {
            "instruction": "Name a Python library for AI.",
            "chosen": "PyTorch is a popular library.",
            "rejected": "I do not know.",
        },
        {
            "instruction": "What does SFT do?",
            "chosen": "It teaches a model to follow instructions.",
            "rejected": "It deletes the model.",
        },
    ] * 8

    dataset = PreferenceDataset(dpo_data, tokenizer, context_length=cfg["context_length"])
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=make_dpo_collate_fn(pad_token_id=dataset.eos_id),
    )

    # DPO uses a much smaller learning rate than SFT to avoid drifting too far from pi_ref
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=5e-5, weight_decay=0.01)
    beta = 0.1
    num_epochs = 10

    print("\n=== Starting DPO ===")
    for epoch in range(1, num_epochs + 1):
        policy_model.train()
        total_loss = total_acc = total_margin = 0.0

        for c_x, c_y, c_mask, r_x, r_y, r_mask in loader:
            c_x, c_y, c_mask = c_x.to(device), c_y.to(device), c_mask.to(device)
            r_x, r_y, r_mask = r_x.to(device), r_y.to(device), r_mask.to(device)

            optimizer.zero_grad()

            # Trainable policy log-probs
            pol_c_lp = sequence_logprobs(policy_model, c_x, c_y, c_mask)
            pol_r_lp = sequence_logprobs(policy_model, r_x, r_y, r_mask)

            # Frozen reference log-probs (no gradients needed)
            with torch.no_grad():
                ref_c_lp = sequence_logprobs(ref_model, c_x, c_y, c_mask)
                ref_r_lp = sequence_logprobs(ref_model, r_x, r_y, r_mask)

            loss, acc, margin = dpo_loss(pol_c_lp, pol_r_lp, ref_c_lp, ref_r_lp, beta=beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_acc += acc.item()
            total_margin += margin.item()

        if epoch == 1 or epoch % 2 == 0:
            n = len(loader)
            print(
                f"Epoch {epoch:02d}/{num_epochs} | "
                f"loss={total_loss/n:.3f} | "
                f"pref_acc={total_acc/n:.2%} | "
                f"margin={total_margin/n:.3f}"
            )

    # 4. Test the aligned assistant
    print("\n=== Testing DPO-Aligned Assistant ===")
    for q in ["Say hello.", "What is an LLM?", "What does SFT do?"]:
        reply = generate_reply(policy_model, tokenizer, q, max_new_tokens=16, temperature=0.0, device=device)
        print(f"User: {q}\nAssistant: {reply}\n")

    torch.save({"config": cfg, "model_state_dict": policy_model.state_dict()}, "mini_gpt_dpo.pt")
    print("Saved DPO-aligned checkpoint to mini_gpt_dpo.pt")