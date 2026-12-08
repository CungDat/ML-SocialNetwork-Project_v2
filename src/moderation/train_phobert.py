"""Fine-tune PhoBERT cho phân loại độc hại (Slice 1.3).

Chạy:
  python -m src.moderation.train_phobert --smoke   # 50 bước trên data/sample, CPU, không dùng số liệu
  python -m src.moderation.train_phobert           # đầy đủ, ViHOS, nên chạy trên Colab T4

- Tách từ tiếng Việt áp dụng cho cả train, eval và inference qua segment_texts (segmenter lấy từ config).
- Mỗi epoch: đánh giá trên tập val, lưu checkpoint `<checkpoint_dir>/epoch_<n>`; mô hình cuối là epoch
  có macro-F1 val cao nhất. Tập test chỉ được chạm đúng một lần, ở cuối.
- Số liệu chỉ ghi qua write_report: smoke -> results/smoke/ (synthetic=True), đầy đủ -> results/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Callable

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
from src.data.split import assert_no_leakage
from src.moderation.evaluate import classification_metrics, write_report
from src.moderation.feedback import forbidden_keys, gold_files, validate_feedback_config
from src.moderation.policy import load_policy
from src.moderation.retrain import load_feedback, merge_training

LABELS = [0, 1]
NAMES = ["clean", "toxic"]
SUPPORTED_SEGMENTERS = ("underthesea",)


def segment_texts(texts: list[str], segmenter: str = "underthesea") -> list[str]:
    """Tách từ tiếng Việt: "sinh viên" -> "sinh_viên". PhoBERT yêu cầu đầu vào đã tách từ."""
    if segmenter not in SUPPORTED_SEGMENTERS:
        raise ValueError(f"segmenter {segmenter!r} chưa được hỗ trợ; dùng một trong {SUPPORTED_SEGMENTERS}")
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
            out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def predict_toxic_logit(model, loader: DataLoader, device) -> np.ndarray:
    """Log-odds của lớp độc hại: logit[toxic] - logit[clean]. Đầu vào của temperature scaling."""
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            lg = model(**batch).logits.float()
            out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(
    model,
    loader: DataLoader,
    cfg: dict,
    device,
    max_steps: int | None,
    seed: int,
    on_epoch_end: Callable[[int, int], None] | None = None,
) -> int:
    """Trả số bước đã chạy. on_epoch_end(epoch, step) gọi sau mỗi epoch (và khi dừng vì max_steps)."""
    t = cfg["train"]
    use_amp = device.type == "cuda" and bool(t.get("fp16", False))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total = max_steps or (len(loader) * t["epochs"])
    sched = get_linear_schedule_with_warmup(opt, int(t["warmup_ratio"] * total), total)
    set_seed(seed)
    model.train()
    step = 0
    # Có max_steps (smoke) thì lặp epoch cho đủ số bước; không có thì chạy đúng số epoch.
    n_epochs = 10**6 if max_steps else t["epochs"]
    for epoch in range(1, n_epochs + 1):
        done = False
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
            step += 1
            if step >= total:
                done = True
                break
        if on_epoch_end is not None:
            on_epoch_end(epoch, step)
            model.train()
        if done:
            break
    return step


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def _loader(tokenizer, df: pd.DataFrame, cfg: dict, batch_size: int, with_labels: bool,
            shuffle: bool, seed: int) -> DataLoader:
    seg = segment_texts(df["text"].astype(str).tolist(), cfg["segmenter"])
    ds = TextDataset(encode(tokenizer, seg, cfg["train"]["max_len"]),
                     df["label"].to_numpy() if with_labels else None)
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


def _display_path(path: Path) -> str:
    """Đường dẫn tương đối với ROOT nếu nằm trong repo (tránh lộ tên máy vào results/*.json)."""
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def weights_sha256(model_dir: Path) -> str | None:
    """SHA-256 của file trọng số đã lưu (model.safetensors hoặc pytorch_model.bin)."""
    for name in ("model.safetensors", "pytorch_model.bin"):
        p = Path(model_dir) / name
        if p.exists():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    return None


def prepare_phobert_splits(splits: dict, feedback_paths: list[Path],
                           gold_paths: list[Path] | None = None,
                           demo: bool = False) -> tuple[dict, dict]:
    """Gộp nhãn phản hồi / nhãn tay CHỈ vào train, loại bỏ mọi trùng lặp với val/test/gold và kiểm rò rỉ."""
    fb_cfg = load_config("feedback")
    data_cfg = load_config("data")
    validate_feedback_config(fb_cfg, load_policy())
    records, sources = load_feedback([Path(p) for p in feedback_paths], demo=demo)
    g_paths = list(gold_files()) if gold_paths is None else [Path(p) for p in gold_paths]
    exact, loose, eval_sources = forbidden_keys(
        splits, g_paths, load_config("gold")["columns"]["text"], data_cfg["preprocess"]
    )
    merged_train, stats = merge_training(splits["train"], records, exact, loose, fb_cfg, data_cfg)
    new_splits = {"train": merged_train, "val": splits["val"], "test": splits["test"]}
    assert_no_leakage(new_splits)
    return new_splits, {"data": stats, "feedback_files": sources, "excluded_eval_sources": eval_sources}


def run(smoke: bool, feedback_paths: list[Path] | None = None,
        output_dir: Path | None = None, demo: bool = False,
        gold_paths: list[Path] | None = None) -> Path:
    cfg = load_config("phobert")
    seed = int(load_config("base")["seed"])
    t = cfg["train"]
    device = resolve_device(t["device"])
    default_ckpt_dir = (ROOT / cfg["output"]["checkpoint_dir"]).resolve()
    use_feedback = feedback_paths is not None and len(feedback_paths) > 0

    if use_feedback and smoke:
        raise ValueError("không kết hợp --smoke với --feedback")
    if use_feedback:
        if output_dir is None:
            ckpt_dir = ROOT / "models" / f"phobert_feedback_{time.strftime('%Y%m%d_%H%M%S')}"
        else:
            ckpt_dir = Path(output_dir)
            if ckpt_dir.resolve() == default_ckpt_dir:
                raise ValueError(
                    "không được ghi đè models/phobert_vihos khi train kèm nhãn phản hồi; chỉ định --output-dir riêng"
                )
    else:
        ckpt_dir = Path(output_dir) if output_dir is not None else ROOT / cfg["output"]["checkpoint_dir"]

    fb_info: dict | None = None
    if smoke:
        s = cfg["smoke"]
        df = pd.read_csv(ROOT / s["dataset_path"], encoding="utf-8").reset_index(drop=True)
        train_df, val_df, test_df = df, df, df
        max_steps, batch_size, split_label = s["max_steps"], s["batch_size"], "smoke_sample"
    else:
        splits, _ = build_vihos_splits()
        if use_feedback:
            splits, fb_info = prepare_phobert_splits(splits, feedback_paths, gold_paths=gold_paths, demo=demo)
        train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
        max_steps, batch_size, split_label = t["max_steps"], t["batch_size"], "test"

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2)
    model.to(device)

    train_loader = _loader(tokenizer, train_df, cfg, batch_size, True, True, seed)
    val_loader = _loader(tokenizer, val_df, cfg, batch_size, False, False, seed)
    test_loader = _loader(tokenizer, test_df, cfg, batch_size, False, False, seed)

    best = {"f1": -1.0, "epoch": 0, "state": None}
    val_history: list[dict] = []

    def on_epoch_end(epoch: int, step: int) -> None:
        probs = predict_toxic_proba(model, val_loader, device)
        m = classification_metrics(val_df["label"].to_numpy(), (probs >= 0.5).astype(int),
                                   LABELS, NAMES, probs=probs)
        val_history.append({"epoch": epoch, "step": step, "macro_f1": m["macro_f1"], "ece": m["ece"]})
        print(f"epoch {epoch} step {step} val macro_f1={m['macro_f1']:.4f} ece={m['ece']:.4f}")
        if m["macro_f1"] > best["f1"]:
            best.update(f1=m["macro_f1"], epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if not smoke:  # checkpoint theo epoch: Colab ngắt kết nối vẫn còn bản gần nhất
            d = ckpt_dir / f"epoch_{epoch}"
            d.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(d)

    steps = train(model, train_loader, cfg, device, max_steps, seed, on_epoch_end)
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    probs = predict_toxic_proba(model, test_loader, device)  # test chạm đúng một lần
    metrics = classification_metrics(
        test_df["label"].to_numpy(), (probs >= 0.5).astype(int), LABELS, NAMES, probs=probs
    )
    metrics.update(train_steps=int(steps), best_epoch=int(best["epoch"]), val_history=val_history)
    if fb_info is not None:
        metrics["feedback"] = fb_info

    if smoke:
        report = cfg["output"]["smoke_report_name"]
        meta = {"dataset": "sample", "split": split_label, "synthetic": True,
                "model": cfg["model_name"], "purpose": "pipeline_smoke_only"}
    else:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ckpt_dir)
        tokenizer.save_pretrained(ckpt_dir)
        # Logit val/test của mô hình tốt nhất cho scripts/calibrate.py (fit T trên val, đánh giá trên test)
        np.savez(ckpt_dir / load_config("calibration")["models"]["phobert"]["logits_file"],
                 val_logits=predict_toxic_logit(model, val_loader, device),
                 val_labels=val_df["label"].to_numpy(),
                 test_logits=predict_toxic_logit(model, test_loader, device),
                 test_labels=test_df["label"].to_numpy())
        sha = weights_sha256(ckpt_dir)
        if fb_info is not None:
            manifest = {
                "auto_activated": False,
                "model_dir": str(ckpt_dir),
                "weights_sha256": sha,
                "expected_sha256_prefix": sha[:16] if sha else None,
                "data": fb_info["data"],
                "feedback_files": fb_info["feedback_files"],
                "excluded_eval_sources": fb_info["excluded_eval_sources"],
                "activation_instructions": (
                    "Mô hình ứng viên KHÔNG tự kích hoạt. Để chuyển sang bản này: "
                    "(1) chạy hiệu chỉnh nhiệt độ trên val_logits (scripts/calibrate.py), "
                    "(2) kiểm tra lại trên gold_dev, "
                    "(3) cập nhật configs/service.yaml: scorer.phobert.model_dir, calibration và "
                    "expected_sha256_prefix bằng 16 ký tự đầu của weights_sha256, rồi khởi động lại service."
                ),
            }
            (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
        report = f"{cfg['output']['report_name']}_feedback" if use_feedback else cfg["output"]["report_name"]
        meta = {"dataset": "vihos+feedback" if use_feedback else cfg["dataset"], "split": split_label,
                "synthetic": bool(demo) if use_feedback else False,
                "model": cfg["model_name"], "threshold": 0.5, "fp16": bool(t.get("fp16", False)),
                "device": str(device), "checkpoint_dir": _display_path(ckpt_dir)}
    return write_report(report, metrics, meta)


def main() -> None:
    setup_utf8()
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="50 bước trên data/sample")
    parser.add_argument("--feedback", nargs="+", default=None,
                        help="các file jsonl nhãn phản hồi / export_train_batch.py để gộp vào train")
    parser.add_argument("--output-dir", default=None,
                        help="thư mục lưu mô hình riêng (bắt buộc khác models/phobert_vihos khi dùng --feedback)")
    parser.add_argument("--demo", action="store_true", help="cho phép file feedback demo (ghi kết quả vào smoke/)")
    args = parser.parse_args()
    fb_paths = [Path(p) for p in args.feedback] if args.feedback else None
    out_dir = Path(args.output_dir) if args.output_dir else None
    out = run(smoke=args.smoke, feedback_paths=fb_paths, output_dir=out_dir, demo=args.demo)
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
