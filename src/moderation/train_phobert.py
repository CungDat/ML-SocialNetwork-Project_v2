"""Fine-tune PhoBERT cho phân loại độc hại (Slice 1.3).

Chạy:
  python -m src.moderation.train_phobert --smoke   # 50 bước trên data/sample, CPU, không dùng số liệu
  python -m src.moderation.train_phobert           # đầy đủ, ViHOS, nên chạy trên Colab T4

Tách từ tiếng Việt (underthesea) áp dụng cho cả train, eval và inference qua segment_texts.
Số liệu chỉ ghi qua write_report: smoke -> results/smoke/ (synthetic=True), đầy đủ -> results/.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.common.config import ROOT, load_config
from src.common.console import setup_utf8
from src.data.load_vihos import build_vihos_splits
from src.moderation.evaluate import classification_metrics, write_report

LABELS = [0, 1]
NAMES = ["clean", "toxic"]


def segment_texts(texts: list[str]) -> list[str]:
    """Tách từ tiếng Việt: "sinh viên" -> "sinh_viên". PhoBERT yêu cầu đầu vào đã tách từ."""
    from underthesea import word_tokenize

    return [word_tokenize(t, format="text") if t.strip() else "" for t in texts]


class TextDataset(Dataset):
    def __init__(self, enc: dict, labels: np.ndarray | None):
        self.enc = enc
        self.labels = labels

    def __len__(self) -> int:
        return len(self.enc["input_ids"])

    def __getitem__(self, i: int) -> dict:
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[i]))
        return item


def encode(tokenizer, segmented: list[str], max_len: int) -> dict:
    return tokenizer(
        segmented, truncation=True, max_length=max_len, padding="max_length",
        return_tensors=None,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def predict_toxic_proba(model, loader: DataLoader, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**batch).logits
            out.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(model, loader: DataLoader, cfg: dict, device, max_steps: int | None, seed: int) -> int:
    t = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total = max_steps or (len(loader) * t["epochs"])
    sched = get_linear_schedule_with_warmup(opt, int(t["warmup_ratio"] * total), total)
    set_seed(seed)
    model.train()
    step = 0
    done = False
    # Có max_steps (smoke) thì lặp epoch cho đủ số bước; không có thì chạy đúng số epoch.
    n_epochs = 10**6 if max_steps else t["epochs"]
    for _ in range(n_epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if max_steps and step >= max_steps:
                done = True
                break
            if step >= total:
                done = True
                break
        if done:
            break
    return step


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def run(smoke: bool) -> Path:
    cfg = load_config("phobert")
    seed = int(load_config("base")["seed"])
    t = cfg["train"]
    device = resolve_device(t["device"])

    if smoke:
        s = cfg["smoke"]
        df = pd.read_csv(ROOT / s["dataset_path"], encoding="utf-8")
        train_df = df.reset_index(drop=True)
        eval_df = df.reset_index(drop=True)
        max_steps = s["max_steps"]
        batch_size = s["batch_size"]
        split_label = "smoke_sample"
    else:
        splits, _ = build_vihos_splits()
        train_df, eval_df = splits["train"], splits["test"]
        max_steps = t["max_steps"]
        batch_size = t["batch_size"]
        split_label = "test"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2)
    model.to(device)

    train_seg = segment_texts(train_df["text"].astype(str).tolist())
    eval_seg = segment_texts(eval_df["text"].astype(str).tolist())
    train_ds = TextDataset(encode(tokenizer, train_seg, t["max_len"]),
                           train_df["label"].to_numpy())
    eval_ds = TextDataset(encode(tokenizer, eval_seg, t["max_len"]), None)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    steps = train(model, train_loader, cfg, device, max_steps, seed)
    probs = predict_toxic_proba(model, eval_loader, device)
    preds = (probs >= 0.5).astype(int)
    metrics = classification_metrics(
        eval_df["label"].to_numpy(), preds, LABELS, NAMES, probs=probs
    )
    metrics["train_steps"] = int(steps)

    if smoke:
        report = cfg["output"]["smoke_report_name"]
        meta = {"dataset": "sample", "split": split_label, "synthetic": True,
                "model": cfg["model_name"], "purpose": "pipeline_smoke_only"}
    else:
        ckpt = ROOT / cfg["output"]["checkpoint_dir"]
        ckpt.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        report = cfg["output"]["report_name"]
        meta = {"dataset": cfg["dataset"], "split": split_label, "synthetic": False,
                "model": cfg["model_name"], "threshold": 0.5,
                "checkpoint_dir": cfg["output"]["checkpoint_dir"]}
    return write_report(report, metrics, meta)


def main() -> None:
    setup_utf8()
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="50 bước trên data/sample")
    args = parser.parse_args()
    out = run(smoke=args.smoke)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
