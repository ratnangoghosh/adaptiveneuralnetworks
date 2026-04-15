"""
Task 2: Weighted BERT Sentence Classifier
==========================================
Addresses class imbalance by assigning inverse-frequency weights
to each class in the cross-entropy loss. This forces the model to
pay more attention to rare slang categories during training.

Improvement over Task 1:
    Accuracy:  41.4% → 54.8%
    Macro F1:  0.197 → 0.558
"""

import argparse
import json
import random
from collections import Counter

import numpy as np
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
EPOCHS = 4          # one extra epoch vs Task 1
LR = 2e-5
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

def load_json(path: str) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_label_maps(splits: list[list]) -> tuple[dict, dict]:
    label_set = sorted({x["label"] for split in splits for x in split})
    label2id = {lab: i for i, lab in enumerate(label_set)}
    id2label = {i: lab for lab, i in label2id.items()}
    return label2id, id2label


def compute_class_weights(
    train_data: list, label_set: list, device: torch.device
) -> torch.Tensor:
    """
    Inverse-frequency weights: w_c = 1 / count(c)
    Re-normalized so weights sum to num_classes,
    preserving the overall gradient scale.
    """
    counts = Counter(x["label"] for x in train_data)
    weights = [1.0 / max(counts.get(lab, 1), 1) for lab in label_set]
    weights = torch.tensor(weights, dtype=torch.float32)
    weights = weights / weights.sum() * len(weights)
    return weights.to(device)


class SentenceDataset(Dataset):
    def __init__(self, data: list, tokenizer, label2id: dict, max_len: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]
        enc = self.tokenizer(
            item["sentence"],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.label2id[item["label"]], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SentenceClassifier(nn.Module):
    """
    BERT + dropout (0.2) + linear head with class-weighted cross-entropy.

    Key differences from Task 1:
        - dropout=0.2 (vs 0.1) for stronger regularization
        - CrossEntropyLoss receives per-class weights
    """

    def __init__(
        self,
        backbone_name: str,
        num_labels: int,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, num_labels)
        # weight= raises the loss contribution of rare classes
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(cls))
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        return loss, logits


# ---------------------------------------------------------------------------
# Train / Eval
# ---------------------------------------------------------------------------

def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float, float]:
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss, logits = model(**batch)
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["labels"].cpu().numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return total_loss / max(1, len(loader)), acc, f1


def train(args: argparse.Namespace) -> None:
    set_seed(SEED)

    train_data = load_json(args.train)
    val_data = load_json(args.val)
    test_data = load_json(args.test)
    print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    label2id, _ = build_label_maps([train_data, val_data, test_data])
    label_set = sorted(label2id.keys())
    print(f"Labels: {len(label2id)}")

    # --- Label distribution diagnostics ---
    counts = Counter(x["label"] for x in train_data)
    print("\nLabel distribution (train):")
    for lab, cnt in counts.most_common():
        print(f"  {lab:30s} {cnt}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    class_weights = compute_class_weights(train_data, label_set, DEVICE)
    print(f"\nClass weights (first 5): {class_weights[:5].tolist()}")

    train_loader = DataLoader(
        SentenceDataset(train_data, tokenizer, label2id, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(
        SentenceDataset(val_data, tokenizer, label2id, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )
    test_loader = DataLoader(
        SentenceDataset(test_data, tokenizer, label2id, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=False,
    )

    model = SentenceClassifier(MODEL_NAME, len(label2id), class_weights).to(DEVICE)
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

        val_loss, val_acc, val_f1 = evaluate(model, val_loader)
        print(
            f"Epoch {epoch + 1} | "
            f"train_loss={running_loss / len(train_loader):.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}"
        )

    test_loss, test_acc, test_f1 = evaluate(model, test_loader)
    print(f"\nTEST | loss={test_loss:.4f} | acc={test_acc:.4f} | f1={test_f1:.4f}")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Model saved to {args.save}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 2: Weighted BERT Classifier")
    parser.add_argument("--train", required=True)
    parser.add_argument("--val",   required=True)
    parser.add_argument("--test",  required=True)
    parser.add_argument("--save",  default="")
    train(parser.parse_args())
