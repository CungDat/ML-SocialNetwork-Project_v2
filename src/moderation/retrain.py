"""Retrain TF-IDF trên ViHOS train + nhãn phản hồi -> gói ứng viên (Slice 4.2).

Phản hồi chỉ vào train. Val dùng để hiệu chỉnh và báo cáo; test ViHOS không được chấm ở đây.
Không tin nhãn nhị phân hay khóa ghi trong file xuất: tính lại, và loại lại mọi thứ chạm val/test/gold
(gold có thể được thêm sau lần xuất). Ứng viên không tự trở thành bản đang dùng.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common.config import load_config
from src.data.preprocess import dedup_key, loose_key, normalize_text
from src.data.split import assert_no_leakage
from src.moderation import registry
from src.moderation.calibrate import TemperatureScaler, probs_to_logits
from src.moderation.evaluate import classification_metrics, git_info
from src.moderation.feedback import forbidden_keys, validate_feedback_config
from src.moderation.policy import load_policy
from src.moderation.train_tfidf import LABELS, NAMES, TfidfLR


class RetrainError(RuntimeError):
    pass


def load_feedback(paths: list[Path], demo: bool) -> tuple[list[dict], list[dict]]:
    records, sources = [], []
    for path in map(Path, paths):
        manifest_path = path.with_suffix(".manifest.json")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            data = path.read_bytes()
        except (OSError, ValueError) as e:
            raise RetrainError(f"{path.name}: thiếu file hoặc manifest hỏng (xuất chưa hoàn tất?)") from e
        if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
            raise RetrainError(f"{path.name}: sha256 không khớp manifest")
        if manifest.get("demo") is not False and not demo:
            raise RetrainError(f"{path.name} là file demo; chỉ dùng được với --demo")
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        records += rows
        sources.append({"file": path.name, "sha256": manifest["sha256"], "n": len(rows),
                        "demo": bool(manifest.get("demo"))})
    return records, sources


def merge_training(train: pd.DataFrame, records: list[dict], exact_forbidden: set, loose_forbidden: set,
                   cfg: dict, data_cfg: dict) -> tuple[pd.DataFrame, dict]:
    pre, mapping = data_cfg["preprocess"], cfg["binary_label"]
    stats = {"n_vihos_train": len(train), "n_feedback_input": len(records)}
    try:
        rows = [{"text": normalize_text(r["text"], pre), "label": mapping[r["moderation_label"]],
                 "reviewed_at": r["reviewed_at"], "case_id": r["case_id"]} for r in records]
    except (KeyError, TypeError) as e:
        raise RetrainError(f"bản ghi phản hồi thiếu trường hoặc nhãn lạ: {e}") from e
    fb = pd.DataFrame(rows, columns=["text", "label", "reviewed_at", "case_id"])
    fb["label"] = fb["label"].astype("int64")
    fb["source"] = "feedback"
    fb["_key"] = fb["text"].map(lambda t: dedup_key(t, pre)).astype(str)
    fb["_loose_key"] = fb["text"].map(lambda t: loose_key(t, pre)).astype(str)

    def drop(frame: pd.DataFrame, mask, name: str) -> pd.DataFrame:
        stats[name] = int(mask.sum())
        return frame[~mask]

    fb = drop(fb, ~fb["text"].str.len().between(pre["min_chars"], pre["max_chars"]).astype(bool),
              "n_feedback_dropped_length")
    fb = drop(fb, fb["_key"].isin(exact_forbidden) | fb["_loose_key"].isin(loose_forbidden),
              "n_feedback_dropped_eval_overlap")
    distinct = fb.groupby("_key")["label"].nunique()
    fb = drop(fb, fb["_key"].isin(set(distinct[distinct > 1].index)), "n_feedback_dropped_conflict_rows")
    before = len(fb)
    fb = fb.sort_values(["reviewed_at", "case_id"], kind="mergesort").drop_duplicates("_key", keep="last")
    stats["n_feedback_dropped_duplicates"] = before - len(fb)

    known = train.set_index("_key")["label"]
    in_train = fb["_key"].isin(known.index)
    same = in_train & (fb["label"] == fb["_key"].map(known))
    conflict = in_train & ~same
    stats["n_train_conflicts"] = int(conflict.sum())
    stats["n_feedback_dropped_already_in_train"] = int(same.sum())
    if cfg["on_train_conflict"] == "feedback_wins":
        stats["n_feedback_dropped_train_conflict"] = 0
        replaced = set(fb[conflict]["_key"])
        fb = fb[~same]
    else:
        stats["n_feedback_dropped_train_conflict"] = int(conflict.sum())
        replaced = set(fb[conflict]["_key"])
        fb = fb[~in_train]
    kept = train[~train["_key"].isin(replaced)]
    stats["n_vihos_train_removed"] = len(train) - len(kept)
    stats["n_feedback_added"] = len(fb)
    columns = ["text", "label", "source", "_key", "_loose_key"]
    merged = pd.concat([kept[columns], fb[columns]], ignore_index=True) if len(fb) else kept[columns].copy()
    stats["n_train"] = len(merged)
    stats["train_toxic"] = int(merged["label"].sum())
    return merged.sort_values("_key", kind="mergesort").reset_index(drop=True), stats


def _data_hash(df: pd.DataFrame) -> str:
    lines = sorted(f"{k}\t{y}\t{t}" for k, y, t in zip(df["_key"], df["label"], df["text"]))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def run_retrain(splits: dict, feedback_paths: list[Path], gold_paths: list[Path], registry_dir: Path,
                demo: bool = False, tfidf_cfg: dict | None = None) -> dict:
    """Trả {"path", "created", "metrics"}. Cùng dữ liệu, cấu hình, seed và commit -> cùng một gói."""
    cfg, data_cfg = load_config("feedback"), load_config("data")
    validate_feedback_config(cfg, load_policy())
    tfidf_cfg = tfidf_cfg or load_config("tfidf")
    cal_cfg, seed = load_config("calibration"), int(load_config("base")["seed"])

    records, sources = load_feedback(feedback_paths, demo)
    exact, loose, eval_sources = forbidden_keys(splits, gold_paths, load_config("gold")["columns"]["text"],
                                                data_cfg["preprocess"])
    train, stats = merge_training(splits["train"], records, exact, loose, cfg, data_cfg)
    val = splits["val"]
    assert_no_leakage({"train": train, "val": val, "test": splits["test"]})

    code = git_info()
    identity = {
        "train_sha256": _data_hash(train), "val_sha256": _data_hash(val), "tfidf": tfidf_cfg,
        "calibration": {"bounds": cal_cfg["temperature"]["bounds"], "logit_eps": cal_cfg["logit_eps"]},
        "preprocess": data_cfg["preprocess"], "seed": seed, "git_commit": code["git_commit"], "demo": bool(demo),
    }
    if code["git_dirty"] is not False:
        identity["dirty_at"] = datetime.now(timezone.utc).isoformat()  # mã chưa commit: không dùng lại gói cũ
    bundle_id = "tfidf-" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    target = Path(registry_dir) / bundle_id
    if target.exists():
        manifest = registry.verify_bundle(target)
        return {"path": target, "created": False, "metrics": manifest["summary"]}

    model = TfidfLR(tfidf_cfg, seed).fit(train["text"], train["label"])
    logits = probs_to_logits(model.predict_proba_toxic(val["text"]), cal_cfg["logit_eps"])
    scaler = TemperatureScaler(tuple(cal_cfg["temperature"]["bounds"])).fit(logits, val["label"].to_numpy())
    probs = scaler.transform(logits)
    metrics = {
        "val": classification_metrics(val["label"], (probs >= 0.5).astype(int), LABELS, NAMES, probs=probs),
        "temperature": scaler.temperature, "temperature_at_bound": scaler.at_bound,
        "data": stats, "feedback_files": sources, "excluded_eval_sources": eval_sources, "bundle_id": bundle_id,
    }
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), "demo": bool(demo), "model_version": bundle_id,
        "data": {**stats, "train_sha256": identity["train_sha256"], "val_sha256": identity["val_sha256"]},
        "feedback_files": sources, "seed": seed, **code, "summary": metrics,
    }
    path = registry.save_bundle(registry_dir, bundle_id, model, scaler.temperature, manifest)
    return {"path": path, "created": True, "metrics": metrics}
