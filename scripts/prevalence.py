"""Đo prevalence và proactive rate từ service đang chạy (cần MODERATOR_TOKEN).

python scripts/prevalence.py sample              # lấy mẫu ngẫu nhiên đều -> CSV để NGƯỜI gán nhãn
python scripts/prevalence.py compute --file F    # sau khi gán xong -> results/prevalence_estimate.json
python scripts/prevalence.py ops                 # proactive rate -> results/ops_summary.json
--demo: dữ liệu trong service là dữ liệu thử; kết quả vào results/smoke/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.ops import prevalence_estimate  # noqa: E402


def write_sample(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(items, columns=["case_id", "text"]).assign(label="")
    with path.open("x", encoding="utf-8", newline="") as f:  # không bao giờ ghi đè file đang gán
        df.to_csv(f, index=False)


def _get(url: str, path: str, params: dict | None = None) -> dict:
    import httpx

    token = os.environ.get(load_config("service")["auth"]["token_env"], "")
    if not token:
        raise ValueError("đặt biến môi trường MODERATOR_TOKEN giống phía service")
    try:
        r = httpx.get(url + path, params=params, headers={"Authorization": f"Bearer {token}"}, timeout=60)
    except httpx.HTTPError as e:
        raise ValueError(f"không gọi được service: {type(e).__name__}") from e
    if r.status_code != 200:
        raise ValueError(f"{path} trả {r.status_code}")
    return r.json()


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("quality")["prevalence"]
    seed = int(load_config("base")["seed"])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["sample", "compute", "ops"])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--file", default=str(ROOT / cfg["dir"] / "sample.csv"))
    p.add_argument("--demo", action="store_true")
    a = p.parse_args(argv)
    meta = {"dataset": "service_content", "synthetic": bool(a.demo)}
    try:
        if a.command == "sample":
            items = _get(a.url, "/export/sample", {"n": cfg["sample_size"], "seed": seed})["items"]
            write_sample(items, Path(a.file))
            print(f"Written: {a.file} ({len(items)} dòng). Gán cột label theo docs/community_standards.md.")
        elif a.command == "compute":
            df = pd.read_csv(a.file, encoding="utf-8", dtype=str, keep_default_na=False)
            m = prevalence_estimate(df, load_config("gold"), cfg["confidence"])
            print(f"Written: {write_report('prevalence_estimate', m, meta={**meta, 'split': 'random_sample'})}")
        else:
            m = _get(a.url, "/export/ops")
            print(f"Written: {write_report('ops_summary', m, meta={**meta, 'split': 'all'})}")
    except (ValueError, OSError, KeyError) as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
