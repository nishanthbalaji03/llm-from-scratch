import os
import numpy as np
from datasets import load_dataset
from llm_basics import get_tokenizer


def build_tinystories_bins(
    out_dir: str = "data",
    max_train_stories: int = 50_000,   # Set to None for the full dataset (~2.1M stories)
    max_val_stories: int = 2_000,
):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = get_tokenizer("gpt2")
    eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    for split_name, filename, limit in [
        ("train", "train.bin", max_train_stories),
        ("validation", "val.bin", max_val_stories),
    ]:
        out_path = os.path.join(out_dir, filename)
        print(f"Streaming {split_name} split -> {out_path} ...")

        ds = load_dataset("roneneldan/TinyStories", split=split_name, streaming=True)
        total_tokens = 0
        count = 0

        with open(out_path, "wb") as f:
            for row in ds:
                text = row["text"].strip()
                if not text:
                    continue
                ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
                ids.append(eos_id)
                np.array(ids, dtype=np.uint16).tofile(f)
                total_tokens += len(ids)
                count += 1

                if count % 10_000 == 0:
                    print(f"  {count:,} stories | {total_tokens:,} tokens")
                if limit is not None and count >= limit:
                    break

        print(f"Done: {count:,} stories, {total_tokens:,} tokens saved to {out_path}\n")


if __name__ == "__main__":
    build_tinystories_bins()