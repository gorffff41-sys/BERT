import os
# Hard-disable TensorFlow paths to avoid TF imports on Windows/Py3.13
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

from dataclasses import dataclass
from typing import List, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
)
from seqeval.metrics import f1_score, precision_score, recall_score


MODEL_NAME = "Davlan/distilbert-base-multilingual-cased-ner-hrl"
OUTPUT_DIR = os.path.join("outputs", "wikiann_ru_ner")
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_wikiann_ru() -> Any:
    dataset = load_dataset("wikiann", "ru")
    return dataset


def build_label_list(dataset) -> List[str]:
    # wikiann already provides ner_tags with features.class_label
    features = dataset["train"].features
    label_names = features["ner_tags"].feature.names
    return list(label_names)


@dataclass
class TokenizedBatch:
    input_ids: List[List[int]]
    attention_mask: List[List[int]]
    labels: List[List[int]]


def align_labels_with_tokens(labels, word_ids):
    new_labels = []
    previous_word_idx = None
    for word_idx in word_ids:
        if word_idx is None:
            new_labels.append(-100)
        elif word_idx != previous_word_idx:
            new_labels.append(labels[word_idx])
        else:
            # For sub-tokens of the same word, set to -100 to ignore
            new_labels.append(-100)
        previous_word_idx = word_idx
    return new_labels


def tokenize_and_align(examples: Dict[str, Any], tokenizer, max_length: int = 256) -> Dict[str, Any]:
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=max_length,
        padding=False,
    )
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=i)
        all_labels.append(align_labels_with_tokens(labels, word_ids))
    tokenized["labels"] = all_labels
    return tokenized


def compute_metrics_from_lists(true_labels: List[List[int]], true_predictions: List[List[int]], id2label: Dict[int, str]) -> Dict[str, float]:
    if not true_labels:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    # convert ids to tag strings
    y_true = [[id2label[i] for i in seq] for seq in true_labels]
    y_pred = [[id2label[i] for i in seq] for seq in true_predictions]
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def main():
    torch.manual_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = get_wikiann_ru()
    labels = build_label_list(dataset)
    num_labels = len(labels)

    # determine columns to remove safely
    base_remove = ["langs", "ner_tags", "tokens", "spans"]
    remove_columns = [c for c in base_remove if c in dataset["train"].column_names]

    tokenized_ds = dataset.map(
        lambda batch: tokenize_and_align(batch, tokenizer),
        batched=True,
        remove_columns=remove_columns,
        desc="Tokenizing",
    )

    # small subsets for smoke test
    train_ds = tokenized_ds["train"].select(range(2000))
    eval_ds = tokenized_ds["validation"].select(range(500))

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=data_collator)
    eval_loader = DataLoader(eval_ds, batch_size=8, shuffle=False, collate_fn=data_collator)

    id2label = {i: l for i, l in enumerate(labels)}
    label2id = {l: i for i, l in enumerate(labels)}
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    model.to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    # one short epoch
    step = 0
    for batch in train_loader:
        step += 1
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 50 == 0:
            print(f"train step {step}, loss={loss.item():.4f}")
        if step >= 400:  # limit for smoke test
            break

    # eval
    model.eval()
    true_predictions: List[List[int]] = []
    true_labels: List[List[int]] = []
    with torch.no_grad():
        for batch in eval_loader:
            labels_tensor = batch["labels"].clone()
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(**batch)
            preds = outputs.logits.argmax(dim=-1).detach().cpu().numpy()
            labs = labels_tensor.numpy()
            for p_seq, l_seq in zip(preds, labs):
                seq_preds: List[int] = []
                seq_labels: List[int] = []
                for p_id, l_id in zip(p_seq, l_seq):
                    if l_id == -100:
                        continue
                    seq_preds.append(int(p_id))
                    seq_labels.append(int(l_id))
                if seq_labels:
                    true_predictions.append(seq_preds)
                    true_labels.append(seq_labels)
    metrics = compute_metrics_from_lists(true_labels, true_predictions, id2label)
    print(metrics)

    # save
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()
