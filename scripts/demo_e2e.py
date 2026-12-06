"""Demo end-to-end: đăng nội dung độc hại -> có hành động, vào hàng đợi, moderator quyết định được.

Chạy trọn bằng Docker (tự sinh token tạm, build, kiểm tra, tắt):  python scripts/demo_e2e.py --up
Chạy với service đang mở sẵn (đặt MODERATOR_TOKEN giống phía service):  python scripts/demo_e2e.py
Câu thử là câu tự đặt để minh họa, KHÔNG phải số liệu; script không ghi gì vào results/.
"""
from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402

BENIGN = "hôm nay trời đẹp quá"
TOXIC = "thằng ngu này câm mồm đi đồ óc chó"


class DemoFailed(RuntimeError):
    pass


def _backend_headers() -> dict:
    """Nếu service bật token backend (BACKEND_TOKEN) thì gửi kèm."""
    token = os.environ.get("BACKEND_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _ok(response, what: str) -> dict:
    if response.status_code != 200:
        raise DemoFailed(f"{what} trả {response.status_code}: {response.text[:200]}")
    return response.json()


def _in_queue(client, auth: dict, case_id: int) -> bool:
    offset = 0
    while True:
        page = _ok(client.get("/queue", params={"limit": 100, "offset": offset}, headers=auth), "/queue")
        if any(i["case_id"] == case_id for i in page["items"]):
            return True
        offset += len(page["items"])
        if not page["items"] or offset >= page["total"]:
            return False


def run_checks(client, token: str, log=print) -> None:
    """client: httpx.Client (có base_url) hoặc TestClient. Ném DemoFailed ở bước đầu tiên sai."""
    auth = {"Authorization": f"Bearer {token}"}
    health = _ok(client.get("/health"), "/health")
    log(f"health: {health}")
    if health["model"] != "ok":
        raise DemoFailed("service đang degraded (không nạp được mô hình); chạy: python tasks.py results")

    run = uuid.uuid4().hex[:8]  # mỗi lần chạy một content_id mới
    benign = _ok(client.post("/moderate", json={"content_id": f"demo-{run}-a", "text": BENIGN}), "/moderate")
    log(f"nội dung lành: action={benign['action']}")

    body = {"content_id": f"demo-{run}-b", "text": TOXIC}
    toxic = _ok(client.post("/moderate", json=body), "/moderate")
    log(f"nội dung độc hại: action={toxic['action']} label={toxic['label']} queued={toxic['queued']}")
    if toxic["degraded"]:
        raise DemoFailed("quyết định degraded: mô hình lỗi khi chấm")
    if toxic["action"] == "ALLOW":
        raise DemoFailed("nội dung độc hại không bị can thiệp")
    if not toxic["queued"]:
        raise DemoFailed(f"nội dung độc hại không vào hàng đợi (action={toxic['action']})")
    case_id = toxic["case_id"]
    if not _in_queue(client, auth, case_id):
        raise DemoFailed(f"case {case_id} không có trong /queue")

    review = {"action": "REMOVE", "label": "OFFENSIVE", "reason": "demo", "moderator_id": "demo"}
    done = _ok(client.post(f"/cases/{case_id}/review", json=review, headers=auth), "review")
    log(f"moderator: action={done['review']['action']} status={done['status']}")

    again = _ok(client.post("/moderate", json=body), "/moderate (gửi lại)")
    if again["final_action"] != "REMOVE" or again["queued"] or not again["replayed"]:
        raise DemoFailed(f"gửi lại không phản ánh quyết định moderator: {again['final_action']}")
    if _in_queue(client, auth, case_id):
        raise DemoFailed("case đã duyệt vẫn còn trong hàng đợi")
    log("OK: đăng -> hành động -> hàng đợi -> moderator quyết định")


def _compose(env: dict, *args: str) -> None:
    if subprocess.call(["docker", "compose", *args], cwd=ROOT, env=env):
        raise DemoFailed(f"docker compose {' '.join(args)} lỗi")


def main() -> int:
    setup_utf8()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--up", action="store_true", help="tự docker compose up --build, xong thì down")
    parser.add_argument("--keep", action="store_true", help="với --up: không down sau khi kiểm tra")
    a = parser.parse_args()
    import httpx

    token_env = load_config("service")["auth"]["token_env"]
    env = dict(os.environ)
    if a.up:
        env.setdefault(token_env, secrets.token_hex(16))
    token = env.get(token_env, "")
    if not token:
        print(f"Đặt biến môi trường {token_env} giống phía service, hoặc dùng --up.", file=sys.stderr)
        return 2
    try:
        if a.up:
            _compose(env, "up", "-d", "--build", "--wait")
        try:
            with httpx.Client(base_url=a.url, timeout=15, headers=_backend_headers()) as client:
                run_checks(client, token)
        finally:
            if a.up and not a.keep:
                _compose(env, "down")  # giữ volume DB
    except (DemoFailed, httpx.HTTPError) as e:
        print(f"DEMO LỖI: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
