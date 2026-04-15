"""
Task 5: Continual Learning across Time Eras
============================================
Trains a BERT sentence classifier sequentially on data from yearly
time eras (2010–2023), simulating real-world slang emergence.

Two complementary anti-forgetting mechanisms:

1. Elastic Weight Consolidation (EWC) — Kirkpatrick et al., 2017
   Penalizes changes to parameters that were important for previously
   learned tasks. Importance is estimated via the Fisher Information
   Matrix (squared gradients of the loss).

   L_total = L_task + λ · Σ_i F_i(θ_i − θ_i*)²

2. Experience Replay Buffer
   Keeps a sliding window of past examples (256 max). At each new era,
   128 random past samples are mixed into the training batch, directly
   reminding the model of older knowledge.

EWC operates at the parameter level; Replay operates at the data level.
Their combination provides complementary protection against forgetting.

Forgetting metric: average accuracy drop on previously seen eras
compared to their best performance immediately after training.
"""

import argparse
import json
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "bert-base-uncased"
MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS_PER_ERA = 2
LR = 2e-5
SEED = 42

EWC_LAMBDA = 0.5    # strength of EWC regularization
REPLAY_SIZE = 128   # past examples mixed into each era's training batch
MEMORY_CAP = 256    # max replay buffer size (sliding window)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list:
    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line))
    return data


def partition_by_era(stream: list) -> tuple[dict, list]:
    """Group samples by era and return eras in chronological order."""
    era_data: dict = defaultdict(list)
    for x in stream:
        era_data[x["era"]].append(x)
    eras = sorted(era_data.keys(), key=lambda x: int(x))
    return era_data, eras


class DatasetCL(Dataset):
    def __init__(self, data: list, tokenizer, label2id: dict, max_len: int = 64):
        self.data = data
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        x = self.data[idx]
        enc = self.tokenizer(
            x["sentence"],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.label2id[x["label"]], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ContinualClassifier(nn.Module):
    """Lightweight BERT classifier reused across all eras."""

    def __init__(self, backbone_name: str, num_labels: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        self.fc = nn.Linear(self.encoder.config.hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]
        logits = self.fc(cls)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return loss, logits


# ---------------------------------------------------------------------------
# EWC
# ---------------------------------------------------------------------------

class EWC:
    """
    Elastic Weight Consolidation (Kirkpatrick et al., 2017).

    After training on era T, snapshot model parameters and estimate
    the Fisher Information Matrix F_i for each parameter θ_i:

        F_i ≈ E[(∂L/∂θ_i)²]

    Parameters with large F_i are deemed critical for era T's knowledge.

    During training on era T+1:
        L_EWC = Σ_i (λ/2) · F_i · (θ_i − θ_i*)²

    This quadratic penalty discourages changing important weights,
    preventing catastrophic forgetting of earlier eras.
    """

    def __init__(self, model: nn.Module, loader: DataLoader):
        # Snapshot parameters after training on the previous era
        self.params = {n: p.clone() for n, p in model.named_parameters()}
        self.fisher = self._compute_fisher(model, loader)

    def _compute_fisher(
        self, model: nn.Module, loader: DataLoader
    ) -> dict[str, torch.Tensor]:
        """
        Approximate Fisher Information Matrix via squared gradients.
        Higher values = parameter contributed more to predictions
        = should be changed less in future training.
        """
        fisher: dict = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        model.eval()

        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            model.zero_grad()
            loss, _ = model(**batch)
            loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad ** 2

        return fisher

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute the EWC regularization term.
        Returns a scalar tensor to be added to the task loss.
        """
        loss = torch.tensor(0.0, device=DEVICE)
        for n, p in model.named_parameters():
            loss += (self.fisher[n] * (p - self.params[n]) ** 2).sum()
        return loss


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """
    Fixed-capacity sliding-window buffer of past training examples.
    Samples are drawn uniformly at random for inclusion in each era's
    training batch.
    """

    def __init__(self, capacity: int = MEMORY_CAP):
        self.buffer: list = []
        self.capacity = capacity

    def add(self, samples: list) -> None:
        self.buffer.extend(samples)
        self.buffer = self.buffer[-self.capacity :]

    def sample(self, n: int) -> list:
        if not self.buffer:
            return []
        return random.sample(self.buffer, min(n, len(self.buffer)))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(
    model: nn.Module, data: list, tokenizer, label2id: dict
) -> tuple[float, float]:
    loader = DataLoader(
        DatasetCL(data, tokenizer, label2id),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    model.eval()
    preds, labels = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            _, logits = model(**batch)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
            labels.extend(batch["labels"].cpu().numpy().tolist())

    return accuracy_score(labels, preds), f1_score(labels, preds, average="macro")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    set_seed(SEED)

    stream = load_jsonl(args.stream)
    print(f"Total stream samples: {len(stream)}")

    era_data, eras = partition_by_era(stream)
    print(f"Eras: {eras}")

    label_set = sorted(set(x["label"] for x in stream))
    label2id = {l: i for i, l in enumerate(label_set)}
    print(f"Labels: {len(label2id)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = ContinualClassifier(MODEL_NAME, len(label2id)).to(DEVICE)

    # Optionally warm-start from a pre-trained checkpoint (e.g. Task 2)
    if args.checkpoint:
        try:
            ckpt = torch.load(args.checkpoint, map_location=DEVICE)
            model.load_state_dict(ckpt, strict=False)
            print(f"Loaded checkpoint: {args.checkpoint}")
        except Exception as e:
            print(f"Warning: could not load checkpoint ({e}). Starting fresh.")

    optimizer = AdamW(model.parameters(), lr=LR)
    replay_buffer = ReplayBuffer(MEMORY_CAP)
    ewc: EWC | None = None
    best_scores: dict = {}

    for era in eras:
        print(f"\n{'=' * 50}")
        print(f"  ERA {era}")
        print(f"{'=' * 50}")

        era_samples = era_data[era]
        replay_samples = replay_buffer.sample(REPLAY_SIZE)
        combined = era_samples + replay_samples

        loader = DataLoader(
            DatasetCL(combined, tokenizer, label2id, MAX_LEN),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        for epoch in range(EPOCHS_PER_ERA):
            model.train()
            total_loss = 0.0

            for batch in loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                optimizer.zero_grad()
                loss, _ = model(**batch)

                # Add EWC penalty after the first era
                if ewc is not None:
                    loss = loss + EWC_LAMBDA * ewc.penalty(model)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            print(f"  Epoch {epoch + 1} | loss={total_loss / len(loader):.4f}")

        # --- Evaluate on all seen eras ---
        seen = [e for e in eras if int(e) <= int(era)]
        accs, f1s = [], []

        for e in seen:
            acc, f1 = evaluate(model, era_data[e], tokenizer, label2id)
            accs.append(acc)
            f1s.append(f1)
            if e not in best_scores:
                best_scores[e] = acc  # record best-seen accuracy right after learning

        # Forgetting = average accuracy drop on old eras vs their peak
        forgetting = np.mean([
            best_scores[e] - acc
            for e, acc in zip(seen, accs)
        ])

        print(f"  Avg Acc: {np.mean(accs):.4f} | Avg F1: {np.mean(f1s):.4f}")
        print(f"  Forgetting: {forgetting:.4f}  (lower is better)")

        # --- Update replay buffer and EWC anchor ---
        replay_buffer.add(era_samples)
        ewc = EWC(model, loader)

    print("\n✅ Continual training complete.")

    if args.save:
        torch.save(model.state_dict(), args.save)
        print(f"Final model saved to {args.save}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 5: Continual Learner (EWC + Replay)")
    parser.add_argument("--stream",     required=True, help="Path to continual_stream_full.jsonl")
    parser.add_argument("--checkpoint", default="",    help="Optional: pre-trained BERT classifier .pt")
    parser.add_argument("--save",       default="",    help="Path to save final model checkpoint")
    train(parser.parse_args())
