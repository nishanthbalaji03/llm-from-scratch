import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from llm_basics import get_tokenizer
from train_gpt import GPTModel


# ---------------------------------------------------------
# 1. Prompt Template (Must match at both train & chat time)
# ---------------------------------------------------------
def format_prompt(instruction: str) -> str:
    return f"### User:\n{instruction.strip()}\n\n### Assistant:\n"


# ---------------------------------------------------------
# 2. Instruction-Response Dataset with Loss Masking
# ---------------------------------------------------------
class InstructionDataset(Dataset):
    """Tokenizes (instruction, response) pairs and masks out the prompt tokens
    in the target tensor using -100 so loss is computed only on the response.
    """

    def __init__(self, data: list[dict], tokenizer, context_length: int):
        self.samples = []
        self.eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

        for item in data:
            prompt_text = format_prompt(item["instruction"])
            prompt_ids = tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"})
            response_ids = tokenizer.encode(item["response"].strip(), allowed_special={"<|endoftext|>"})

            # Combine: [prompt_tokens] + [response_tokens] + [<|endoftext|>]
            full_ids = prompt_ids + response_ids + [self.eos_id]

            # Truncate if longer than context_length + 1 (since x and y are shifted by 1)
            full_ids = full_ids[: context_length + 1]

            x = full_ids[:-1]
            y = full_ids[1:].copy()

            # Shift the mask by 1 to align with y:
            # y[len(prompt_ids) - 1] is the FIRST response token, which we want to predict.
            # Everything before it is masked out with -100.
            mask_end = max(0, len(prompt_ids) - 1)
            for i in range(min(mask_end, len(y))):
                y[i] = -100

            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_token_id: int, ignore_index: int = -100):
    def collate(batch):
        max_len = max(len(x) for x, _ in batch)
        x_batch, y_batch = [], []

        for x, y in batch:
            pad_len = max_len - len(x)
            x_batch.append(x + [pad_token_id] * pad_len)
            y_batch.append(y + [ignore_index] * pad_len)

        return (
            torch.tensor(x_batch, dtype=torch.long),
            torch.tensor(y_batch, dtype=torch.long),
        )

    return collate


# ---------------------------------------------------------
# 3. Assistant Generation (Stops at <|endoftext|>)
# ---------------------------------------------------------
@torch.no_grad()
def generate_reply(
    model: GPTModel,
    tokenizer,
    instruction: str,
    max_new_tokens: int = 20,
    temperature: float = 0.0,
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


# ---------------------------------------------------------
# 4. Run Supervised Fine-Tuning (SFT)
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

    # 1. Load your pretrained base model checkpoint safely
    ckpt = torch.load("mini_gpt.pt", map_location=device, weights_only=True)
    cfg = ckpt["config"]

    model = GPTModel(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"Loaded mini_gpt.pt (context_length={cfg['context_length']})")

    # 2. Tiny instruction-response dataset sized to fit context_length=32
    #    For real SFT, load a JSONL file with thousands of pairs and raise context_length.
    sft_data = [
        {"instruction": "Say hello.", "response": "Hello! How can I help you?"},
        {"instruction": "What is an LLM?", "response": "A model that predicts the next token."},
        {"instruction": "Name a Python library for AI.", "response": "PyTorch is a popular library."},
        {"instruction": "What does SFT do?", "response": "It teaches a model to follow instructions."},
    ] * 8  # Repeat slightly for this tiny smoke test

    dataset = InstructionDataset(sft_data, tokenizer, context_length=cfg["context_length"])
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=make_collate_fn(pad_token_id=dataset.eos_id, ignore_index=-100),
    )

    # Sanity check the loss mask on the very first example
    sample_x, sample_y = dataset[0]
    print("\n=== Loss Mask Sanity Check (example 0) ===")
    print("Input tokens :", [tokenizer.decode([t]) for t in sample_x])
    print("Target labels:", ["IGNORE" if t == -100 else tokenizer.decode([t]) for t in sample_y])

    # 3. Fine-tune with a smaller learning rate than pretraining
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    num_epochs = 15
    print("\n=== Starting SFT ===")
    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)

            # ignore_index=-100 skips prompt and padding tokens in both loss & gradients
            loss = F.cross_entropy(
                logits.flatten(0, 1),
                y_batch.flatten(),
                ignore_index=-100,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch == 1 or epoch % 5 == 0:
            avg_loss = total_loss / len(loader)
            print(f"Epoch {epoch:02d}/{num_epochs} | sft_loss={avg_loss:.3f}")

    # 4. Test the fine-tuned assistant
    print("\n=== Testing Fine-Tuned Assistant ===")
    for q in ["Say hello.", "What is an LLM?", "What does SFT do?"]:
        reply = generate_reply(model, tokenizer, q, max_new_tokens=16, temperature=0.0, device=device)
        print(f"User: {q}\nAssistant: {reply}\n")

    torch.save({"config": cfg, "model_state_dict": model.state_dict()}, "mini_gpt_sft.pt")
    print("Saved fine-tuned checkpoint to mini_gpt_sft.pt")