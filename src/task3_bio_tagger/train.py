"""
Task 3: Slang Token Detection — BIO Sequence Tagger
=====================================================
Token-level classification using the BIO tagging scheme to locate
slang spans within sentences:
    B-SLANG — beginning of a slang token
    I-SLANG — inside (continuation) of a slang token
    O       — non-slang token

Key challenge: BERT's WordPiece tokenizer splits words into subwords.
A single BIO-tagged word may expand to multiple BERT subtokens. This
module aligns word-level tags to subword tokens, assigning -100
(ignored by CrossEntropyLoss) to all continuation subtokens.

Results: Test accuracy 89.4%, Macro F1 0.808, Non-O F1 0.744
"""

import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
SEED = 42

TAGS = ["O", "B-SLANG", "I-SLANG"]
TAG2ID = {t: i for i, t in enumerate(TAGS)}
ID2TAG = {i: t for t, i in TAG2ID.items()}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data loading & splitting
# ---------------------------------------------------------------------------

def load_bio_csv(path: str) -> list[dict]:
    """
    Reconstruct full sentences from a flat token-per-row CSV.

    Each row:  sentence_id | token | pos_tag | bio_tag | slang_term | era | category
    Returns a list of dicts: {sentence_id, tokens: [...], tags: [...]}
    """
    df = pd.read_csv(path)
    sentences = []
    for sid, g in df.groupby("sentence_id"):
        g = g.sort_index()
        sentences.append({
            "sentence_id": sid,
            "tokens": g["token"].astype(str).tolist(),
            "tags": g["bio_tag"].astype(str).tolist(),
        })
    return sentences


def split_by_id(
    sentences: list[dict], train_frac: float = 0.8, val_frac: float = 0.1
) -> tuple[list, list, list]:
    """
    Split at the sentence level to avoid data leakage.
    The same sentence must not appear in both train and test.
    """
    ids = [s["sentence_id"] for s in sentences]
    random.shuffle(ids)
    n = len(ids)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    train_ids = set(ids[:train_end])
    val_ids = set(ids[train_end:val_end])
    test_ids = set(ids[val_end:])

    train = [s for s in sentences if s["sentence_id"] in train_ids]
    val = [s for s in sentences if s["sentence_id"] in val_ids]
    test = [s for s in sentences if s["sentence_id"] in test_ids]
    return train, val, test


# ---------------------------------------------------------------------------
# Dataset — subword alignment
# ---------------------------------------------------------------------------

class BIODataset(Dataset):
    """
    Aligns word-level BIO tags to BERT subword tokens.

    Alignment rules (enc.word_ids() per position):
        None         → special/padding token  → label = -100 (ignored)
        new word_id  → first subtoken of word → label = actual BIO tag
        same word_id → continuation subtoken  → label = -100 (ignored)

    This ensures only the first subtoken of each word contributes to loss,
    preventing the model from being penalized for subword splits it cannot
    observe independently.
    """

    def __init__(self, data: list, tokenizer, tag2id: dict, max_len: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.tag2id = tag2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        tokens = item["tokens"]
        tags = item["tags"]

        enc = self.tokenizer(
            tokens,
            is_split_into_words=True,   # input is pre-tokenized word list
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )

        word_ids = enc.word_ids(batch_index=0)
        label_ids = []
        prev_word_id = None

        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)              # [CLS], [SEP], padding
            elif word_id != prev_word_id:
                tag = tags[word_id] if word_id < len(tags) else "O"
                label_ids.append(self.tag2id.get(tag, self.tag2id["O"]))
            else:
                label_ids.append(-100)              # continuation subtoken
            prev_word_id = word_id

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label_ids, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class BioTagger(nn.Module):
    """
    BERT encoder → per-token classification head.

    Unlike the sentence classifier (Task 1/2) which uses only the [CLS]
    token, here we use the full last hidden state [batch, seq_len, 768]
    to make a prediction at every token position.
    """

    def __init__(
        self,
        backbone_name: str,
        num_labels: int,
        class_weights: torch.Tensor | None = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)
        # ignore_index=-100 skips special/padding/continuation positions
        self.loss_fn = nn.CrossEntropyLoss(
            weight=class_weights, ignore_index=-100
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Full sequence output — not just [CLS]
        x = self.dropout(out.last_hidden_state)     # [batch, seq_len, 768]
        logits = self.classifier(x)                 # [batch, seq_len, 3]

        loss = None
        if labels is not None:
            # Flatten to [batch*seq_len, 3] and [batch*seq_len] for loss
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
        return loss, logits


# ---------------------------------------------------------------------------
# Train / Eval
# ---------------------------------------------------------------------------

def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float, float, float]:
    """Return (avg_loss, accuracy, macro_f1, non_O_f1)."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss, logits = model(**batch)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=-1).cpu().numpy().flatten()
            labels = batch["labels"].cpu().numpy().flatten()

            # Only evaluate on non-ignored positions
            mask = labels != -100
            all_preds.extend(preds[mask].tolist())
            all_labels.extend(labels[mask].tolist())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    # Non-O F1: the metric that matters for slang detection
    non_o_labels = [i for i, t in ID2TAG.items() if t != "O"]
    non_o_f1 = f1_score(
        all_labels, all_preds, labels=non_o_labels, average="macro", zero_division=0
    )
    return total_loss / max(1, len(loader)), acc, macro_f1, non_o_f1


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)

    sentences = load_bio_csv(args.csv)
    print(f"Total sentences: {len(sentences)}")

    train_data, val_data, test_data = split_by_id(sentences)
    print(f"Split → Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_loader = DataLoader(
        BIODataset(train_data, tokenizer, TAG2ID, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        BIODataset(val_data, tokenizer, TAG2ID, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        BIODataset(test_data, tokenizer, TAG2ID, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = BioTagger(MODEL_NAME, len(TAGS)).to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LR)
    total_steps = EPOCHS * len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad()
            loss, _ = model(**batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        val_loss, val_acc, val_f1, val_non_o = evaluate(model, val_loader)
        print(
            f"Epoch {epoch + 1} | "
            f"train_loss={running_loss / len(train_loader):.4f} | "
            f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | non_O_f1={val_non_o:.4f}"
        )

    test_loss, test_acc, test_f1, test_non_o = evaluate(model, test_loader)
    print(f"\nTEST | acc={test_acc:.4f} | macro_f1={test_f1:.4f} | non_O_f1={test_non_o:.4f}")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Model saved to {args.save}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 3: BIO Sequence Tagger")
    parser.add_argument("--csv",  required=True, help="Path to bio_tagged_sentences_full.csv")
    parser.add_argument("--save", default="",    help="Path to save model checkpoint")
    train(parser.parse_args())
