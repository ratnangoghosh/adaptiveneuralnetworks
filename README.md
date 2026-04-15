# Adaptive NLP — Internet Slang Understanding Pipeline

> **Submitted for Academic Review | EMNLP 2026**

A multi-task NLP baseline for classifying, detecting, normalizing, and continually learning internet slang across evolving time eras (2010–2023).

---

## Overview

This repository implements a five-task NLP pipeline built on top of BERT and T5, designed to handle the non-stationary nature of internet slang. The pipeline addresses the core challenge of *catastrophic forgetting*—the tendency of neural networks to overwrite previously learned knowledge when fine-tuned on new data.

| Task | Description | Model | Test Acc | Macro F1 |
|------|-------------|-------|----------|----------|
| 1 | Baseline Sentence Classifier | BERT + Linear | 41.4% | 0.197 |
| 2 | Weighted Sentence Classifier | BERT + Inv-Freq Weights | 54.8% | 0.558 |
| 3 | Slang Token Detection (BIO) | BERT + Token Classifier | 89.4% | 0.808 |
| 4 | Slang Normalization (Seq2Seq) | T5-small | — | — (loss: 0.736) |
| 5 | Continual Learning across Eras | BERT + EWC + Replay | per-era | — |

---

## Repository Structure

```
adaptive-nlp/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/                          # Source lexicon and annotation files
│   │   ├── slang_lexicon_full.csv        # 147 slang terms with metadata
│   │   ├── bio_tagged_sentences_full.csv # 6,467 BIO-tagged tokens
│   │   ├── normalization_pairs_full.csv  # 1,764 slang→standard pairs
│   │   ├── continual_stream_full.jsonl   # 1,764 temporal stream records
│   │   ├── augmented_sentences.csv       # 588 augmented examples
│   │   ├── negative_examples.csv         # 124 non-slang examples
│   │   └── multi_slang_sentences.csv     # 40 multi-slang examples
│   │
│   ├── splits/                       # Train/Val/Test splits (JSON)
│   │   ├── train_full.json               # 1,349 samples
│   │   ├── val_full.json                 # 289 samples
│   │   └── test_full.json                # 290 samples
│   │
│   └── build_large_dataset.py        # Script to regenerate all data files
│
├── notebooks/
│   └── NLP_Pipeline_Baseline.ipynb   # Full end-to-end Colab notebook
│
├── src/
│   ├── task1_classifier/
│   │   └── train.py                  # Baseline BERT sentence classifier
│   ├── task2_weighted/
│   │   └── train.py                  # Weighted BERT classifier
│   ├── task3_bio_tagger/
│   │   └── train.py                  # BIO sequence tagger
│   ├── task4_normalizer/
│   │   └── train.py                  # T5 slang normalizer
│   └── task5_continual/
│       └── train.py                  # EWC + Replay continual learner
│
├── docs/
│   ├── NLP_Pipeline_Walkthrough.pdf  # Line-by-line code walkthrough
│   └── paper.pdf                     # EMNLP 2026 submission
│
└── results/
    └── dataset_stats.txt             # Dataset statistics summary
```

---

## Dataset

The dataset contains **1,928 labeled sentences** spanning **44 slang categories** and **14 temporal eras (2010–2023)**.

| Statistic | Value |
|-----------|-------|
| Slang lexicon entries | 147 |
| Original sentences | 1,176 |
| Augmented sentences | 588 |
| Multi-slang sentences | 40 |
| Negative (non-slang) examples | 124 |
| BIO-tagged tokens | 6,467 |
| Normalization pairs | 1,764 |
| Train / Val / Test | 1,349 / 289 / 290 |

Each sentence record contains: `sentence`, `label`, `slang_term`, `normalized`, `era`, `sentiment_polarity`, `is_augmented`, `has_slang`.

---

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

### Hardware

All experiments were run on **Google Colab** with an NVIDIA Tesla T4 GPU. CPU fallback is supported but significantly slower.

---

## Running Each Task

### Task 1 — Baseline Classifier

```bash
python src/task1_classifier/train.py \
  --train data/splits/train_full.json \
  --val   data/splits/val_full.json \
  --test  data/splits/test_full.json
```

### Task 2 — Weighted Classifier

```bash
python src/task2_weighted/train.py \
  --train data/splits/train_full.json \
  --val   data/splits/val_full.json \
  --test  data/splits/test_full.json
```

### Task 3 — BIO Tagger

```bash
python src/task3_bio_tagger/train.py \
  --csv data/raw/bio_tagged_sentences_full.csv
```

### Task 4 — Normalizer

```bash
python src/task4_normalizer/train.py \
  --csv data/raw/normalization_pairs_full.csv
```

### Task 5 — Continual Learning

```bash
python src/task5_continual/train.py \
  --stream data/raw/continual_stream_full.jsonl \
  --checkpoint path/to/pretrained_classifier.pt  # optional
```

---

## Key Design Decisions

**Why BERT for classification and tagging?**  
BERT's bidirectional self-attention captures contextual relationships across the entire sentence, making it especially powerful for understanding slang that often depends on surrounding words.

**Why T5 for normalization?**  
Normalization is inherently generative — the output length differs from the input. T5's encoder-decoder architecture is the natural fit for seq2seq tasks.

**Why class weights?**  
The 46-class label distribution is heavily skewed (e.g., *positive sentiment*: 110 samples vs. *exposure*: 3 samples). Inverse-frequency weighting improved Macro F1 from 0.197 → 0.558.

**Why EWC + Replay?**  
EWC constrains weight updates based on parameter importance (parameter-level protection); Replay directly rehearses past data (data-level protection). Their combination provides complementary anti-forgetting coverage.

---

## Citation

```bibtex
@inproceedings{adaptive-nlp-2026,
  title     = {Adaptive NLP: An End-to-End Pipeline for Continually Evolving Language},
  booktitle = {Proceedings of EMNLP 2026},
  year      = {2026},
  note      = {Anonymous submission}
}
```

---

## License

This repository is released for academic review purposes only.
