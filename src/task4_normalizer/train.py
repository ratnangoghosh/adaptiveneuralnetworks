"""
Task 4: Slang Normalization with T5
=====================================
Sequence-to-sequence model that rewrites sentences containing slang
into standard English:
    Input:  "That song is lit."
    Output: "That song is alluring."

Uses t5-small (60M parameters) with teacher-forcing training and
greedy autoregressive decoding at inference.

Results: Final test loss 0.736
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "t5-small"     # 60M params; encoder-decoder architecture
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS = 5
LR = 3e-4                   # T5 typically uses a higher LR than BERT
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_normalization_csv(path: str) -> tuple[list, list]:
    """
    Load slang→standard sentence pairs from CSV.
    Returns (sources, targets) as parallel lists of strings.
    """
    df = pd.read_csv(path)
    sources = df["slang_sentence"].astype(str).tolist()
    targets = df["normalized_sentence"].astype(str).tolist()
    return sources, targets


def split_pairs(
    sources: list, targets: list, train_frac: float = 0.8, val_frac: float = 0.1
) -> tuple:
    n = len(sources)
    indices = list(range(n))
    random.shuffle(indices)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)

    def subset(idx_list):
        return [sources[i] for i in idx_list], [targets[i] for i in idx_list]

    return (
        subset(indices[:train_end]),
        subset(indices[train_end:val_end]),
        subset(indices[val_end:]),
    )


class NormalizationDataset(Dataset):
    """
    Tokenizes source (slang) and target (standard) sentences for T5.

    Critical detail: padding tokens in the target are replaced with -100
    so T5's internal cross-entropy loss ignores them. Padding tokens are
    not meaningful content — they are alignment artifacts.
    """

    def __init__(
        self,
        sources: list,
        targets: list,
        tokenizer,
        max_len: int = 64,
    ):
        self.sources = sources
        self.targets = targets
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> dict:
        src_enc = self.tokenizer(
            self.sources[idx],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        tgt_enc = self.tokenizer(
            self.targets[idx],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        labels = tgt_enc["input_ids"].squeeze(0)
        # Replace pad token IDs with -100 so T5 loss ignores them
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": src_enc["input_ids"].squeeze(0),
            "attention_mask": src_enc["attention_mask"].squeeze(0),
            "labels": labels,
        }


# ---------------------------------------------------------------------------
# Train / Eval / Inference
# ---------------------------------------------------------------------------

def evaluate_loss(model, loader: DataLoader) -> float:
    """Compute average generation loss over a data split."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            out = model(**batch)
            total_loss += out.loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def generate(model, tokenizer, text: str, max_new_tokens: int = 32) -> str:
    """
    Normalize a single slang sentence using greedy autoregressive decoding.
    The model generates one token at a time until [EOS] or max_new_tokens.
    """
    model.eval()
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
    ).to(DEVICE)
    gen_ids = model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        max_new_tokens=max_new_tokens,
    )
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True)


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)

    sources, targets = load_normalization_csv(args.csv)
    print(f"Total pairs: {len(sources)}")

    (train_src, train_tgt), (val_src, val_tgt), (test_src, test_tgt) = split_pairs(
        sources, targets
    )
    print(f"Split → Train: {len(train_src)} | Val: {len(val_src)} | Test: {len(test_src)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # AutoModelForSeq2SeqLM loads T5 with its built-in language modelling head
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

    train_loader = DataLoader(
        NormalizationDataset(train_src, train_tgt, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        NormalizationDataset(val_src, val_tgt, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        NormalizationDataset(test_src, test_tgt, tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    best_val = float("inf")
    best_path = args.save or "normalizer_best.pt"

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            # T5 computes generation loss internally when labels is provided
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        train_loss = running_loss / max(1, len(train_loader))
        val_loss = evaluate_loss(model, val_loader)
        print(f"Epoch {epoch + 1} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

    # Final evaluation
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    test_loss = evaluate_loss(model, test_loader)
    print(f"\nFINAL TEST LOSS: {test_loss:.4f}")

    # Qualitative samples
    samples = [
        "That song is lit.",
        "No cap that was fire.",
        "She is giving main character energy.",
        "Bro that outfit is swag.",
    ]
    print("\n--- Sample Normalizations ---")
    for s in samples:
        print(f"  SRC: {s}")
        print(f"  OUT: {generate(model, tokenizer, s)}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 4: T5 Slang Normalizer")
    parser.add_argument("--csv",  required=True, help="Path to normalization_pairs_full.csv")
    parser.add_argument("--save", default="",    help="Path to save best model checkpoint")
    train(parser.parse_args())
