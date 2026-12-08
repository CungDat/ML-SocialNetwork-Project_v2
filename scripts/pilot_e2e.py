"""Kiểm tra đầu-cuối (E2E) hệ thống pilot: moderation + live feed + gateway (H2).

Chạy: python scripts/pilot_e2e.py
Tự mở 3 service trên 127.0.0.1 với DB tạm trong thư mục tạm, dùng MODERATION_SCORER_KIND=tfidf
(không cần PhoBERT, không cần Docker). Thoát mã 0 nếu mọi bước đạt, mã khác 0 nếu lỗi.
"""
from __future__ import annotations

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(url: str, proc: subprocess.Popen | None = None, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    with httpx.Client(timeout=2.0, trust_env=False) as hc:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"Service tại {url} đã thoát sớm (mã {proc.poll()})")
            try:
                r = hc.get(f"{url}/health")
                if r.status_code == 200:
                    return
                last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(0.25)
    raise RuntimeError(f"Service tại {url} không sẵn sàng sau {timeout_s}s ({last_err})")


def _must(resp: httpx.Response, expected: tuple[int, ...], step: str) -> dict:
    if resp.status_code not in expected:
        raise RuntimeError(f"Bước '{step}' thất bại: HTTP {resp.status_code} - {resp.text[:300]}")
    return resp.json()


HIDDEN_ACTIONS = ("REVIEW", "REMOVE")


def _check_visibility(feed: dict, post_id: str, action: str, step: str) -> None:
    """Thang hành động phụ thuộc điểm mô hình: chờ duyệt/gỡ thì ẩn; giảm phân phối thì còn hiện nhưng bị hạ."""
    item = next((it for it in feed["items"] if it["post_id"] == post_id), None)
    if action in HIDDEN_ACTIONS:
        if item is not None:
            raise RuntimeError(f"{step}: {post_id} ({action}) phải bị ẩn khỏi feed")
    elif item is None or (action == "DEMOTE" and not item["demoted"]):
        raise RuntimeError(f"{step}: {post_id} ({action}) phải còn trên feed và bị đánh dấu hạ, nhận {item}")


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    _ = argv
    mod_port, feed_port, gw_port = _free_port(), _free_port(), _free_port()
    mod_url = f"http://127.0.0.1:{mod_port}"
    feed_url = f"http://127.0.0.1:{feed_port}"
    gw_url = f"http://127.0.0.1:{gw_port}"

    mod_tok = "mod-" + secrets.token_hex(12)
    mod_bk = "mbk-" + secrets.token_hex(12)
    feed_api = "fap-" + secrets.token_hex(12)
    feed_adm = "fad-" + secrets.token_hex(12)
    gw_tok = "gwk-" + secrets.token_hex(12)

    rules = load_config("rules")["rules"]
    flagged_sample = f"câu kiểm thử vi phạm {rules[0]['pattern']}" if rules else "câu kiểm thử vi phạm"

    procs: list[subprocess.Popen] = []
    with tempfile.TemporaryDirectory(prefix="pilot_e2e_") as tmp:
        tmp_path = Path(tmp)
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "MODERATION_SCORER_KIND": "tfidf",
            "MODERATION_REQUIRE_TOKENS": "true",
            "MODERATOR_TOKEN": mod_tok,
            "BACKEND_TOKEN": mod_bk,
            "MODERATION_DB_PATH": str(tmp_path / "moderation.sqlite"),
            "RECOMMENDATION_MODE": "live",
            "RECOMMENDATION_API_TOKEN": feed_api,
            "RECOMMENDATION_ADMIN_TOKEN": feed_adm,
            "RECOMMENDATION_LIVE_DB_PATH": str(tmp_path / "feed.sqlite"),
            "RECOMMENDATION_LIVE_REGISTRY_DIR": str(tmp_path / "registry"),
            "GATEWAY_API_TOKEN": gw_tok,
            "GATEWAY_DB_PATH": str(tmp_path / "gateway.sqlite"),
            "MODERATION_URL": mod_url,
            "RECOMMENDATION_URL": feed_url,
        }
        try:
            cmds = [
                ["-m", "uvicorn", "services.moderation.app:create_default_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(mod_port), "--log-level", "warning"],
                ["-m", "uvicorn", "services.recommendation.app:create_default_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(feed_port), "--log-level", "warning"],
                ["-m", "uvicorn", "services.gateway.app:create_default_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(gw_port), "--log-level", "warning"],
            ]
            for cmd in cmds:
                procs.append(subprocess.Popen(
                    [sys.executable, *cmd], cwd=ROOT, env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ))

            for url, proc in zip((mod_url, feed_url, gw_url), procs):
                _wait_health(url, proc=proc)

            now = int(time.time())
            h_feed = {"Authorization": f"Bearer {feed_api}"}
            h_feed_adm = {"Authorization": f"Bearer {feed_adm}"}
            h_gw = {"Authorization": f"Bearer {gw_tok}"}
            h_mod = {"Authorization": f"Bearer {mod_tok}"}
            h_mod_bk = {"Authorization": f"Bearer {mod_bk}"}

            with httpx.Client(timeout=10.0, trust_env=False) as client:
                # 1. Tạo người dùng và kết bạn
                for uid in ("author_1", "viewer_1"):
                    _must(client.put(f"{feed_url}/users/{uid}", json={"created_at": now - 1000}, headers=h_feed),
                          (200,), f"upsert {uid}")
                _must(client.put(f"{feed_url}/friendships", json={
                    "user_a": "author_1", "user_b": "viewer_1", "created_at": now - 900,
                }, headers=h_feed), (200,), "add friendship")

                # 2. Đăng bài sạch và bài vi phạm qua gateway
                clean = _must(client.post(f"{gw_url}/posts", json={
                    "post_id": "post_clean", "author_id": "author_1",
                    "text": "Hôm nay trời đẹp quá mọi người ơi", "topic": "life", "created_at": now - 100,
                }, headers=h_gw), (200,), "submit clean post")
                if clean["moderation_action"] != "ALLOW":
                    raise RuntimeError(f"Bài sạch phải được ALLOW, nhận {clean}")

                flagged = _must(client.post(f"{gw_url}/posts", json={
                    "post_id": "post_flagged", "author_id": "author_1",
                    "text": flagged_sample, "topic": "life", "created_at": now - 90,
                }, headers=h_gw), (200,), "submit flagged post")
                if flagged["moderation_action"] == "ALLOW":
                    raise RuntimeError(f"Bài chạm rule không được ALLOW, nhận {flagged}")
                case_id = flagged["case_id"]

                # Kiểm tra feed: bài sạch hiện; bài chạm rule bị ẩn hoặc bị hạ theo đúng hành động
                feed1 = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now, "limit": 10, "explain": True,
                }, headers=h_feed), (200,), "rank 1")
                _check_visibility(feed1, "post_clean", "ALLOW", "feed 1")
                _check_visibility(feed1, "post_flagged", flagged["moderation_action"], "feed 1")

                # 3. Đủ báo cáo để case vào hàng đợi -> duyệt tay REMOVE -> đồng bộ -> biến mất khỏi feed
                reopen_n = int(load_config("service")["reports"]["reopen_threshold"])
                for r_i in range(reopen_n):
                    _must(client.post(f"{mod_url}/cases/{case_id}/report", json={
                        "reporter_id": f"flag_rep_{r_i}", "reason": "báo cáo kiểm thử",
                    }, headers=h_mod_bk), (201,), f"report flagged post #{r_i}")
                _must(client.post(f"{mod_url}/cases/{case_id}/review", json={
                    "action": "REMOVE", "label": "HATE", "reason": "vi phạm tiêu chuẩn", "moderator_id": "mod_e2e",
                }, headers=h_mod), (200,), "manual review")
                _must(client.post(f"{gw_url}/sync", headers=h_gw), (200,), "sync after review")
                feed_removed = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now + 5, "limit": 10,
                }, headers=h_feed), (200,), "rank after review")
                _check_visibility(feed_removed, "post_flagged", "REMOVE", "sau khi duyệt tay")

                # 4. Kháng nghị -> đảo ngược (overturned) -> đồng bộ -> bài quay lại feed
                ap = _must(client.post(f"{mod_url}/cases/{case_id}/appeal", json={
                    "reason": "ngữ cảnh trích dẫn tin tức",
                }, headers=h_mod_bk), (201,), "appeal")
                _must(client.post(f"{mod_url}/appeals/{ap['id']}/resolve", json={
                    "outcome": "overturned", "moderator_id": "mod_lead", "reason": "chấp nhận kháng nghị",
                }, headers=h_mod), (200,), "resolve appeal")
                _must(client.post(f"{gw_url}/sync", headers=h_gw), (200,), "sync after appeal")

                feed2 = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now + 10, "limit": 10,
                }, headers=h_feed), (200,), "rank 2")
                ids2 = [it["post_id"] for it in feed2["items"]]
                if set(ids2) != {"post_clean", "post_flagged"}:
                    raise RuntimeError(f"Feed 2 sau khi đảo kháng nghị phải có cả 2 bài, nhận {ids2}")

                # 4b. Chiều gỡ bài sạch: đủ báo cáo mở lại case -> moderator REMOVE -> bài biến mất khỏi feed
                for r_i in range(reopen_n):
                    _must(client.post(f"{mod_url}/cases/{clean['case_id']}/report", json={
                        "reporter_id": f"rep_{r_i}", "reason": "báo cáo kiểm thử",
                    }, headers=h_mod_bk), (201,), f"report clean post #{r_i}")
                _must(client.post(f"{mod_url}/cases/{clean['case_id']}/review", json={
                    "action": "REMOVE", "label": "OFFENSIVE", "reason": "gỡ sau báo cáo", "moderator_id": "mod_e2e",
                }, headers=h_mod), (200,), "review clean post to REMOVE")
                _must(client.post(f"{gw_url}/sync", headers=h_gw), (200,), "sync after removing clean post")
                feed_after_rm = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now + 12, "limit": 10,
                }, headers=h_feed), (200,), "rank after removing clean post")
                if "post_clean" in [it["post_id"] for it in feed_after_rm["items"]]:
                    raise RuntimeError("post_clean phải biến mất khỏi feed sau khi moderator gỡ")

                # 4c. Sửa bài sạch thành bản vi phạm (version 2) -> bài bị ẩn khỏi feed
                _must(client.post(f"{gw_url}/posts", json={
                    "post_id": "post_editable", "author_id": "author_1",
                    "text": "Bài viết ban đầu hoàn toàn sạch sẽ", "topic": "life",
                    "created_at": now - 80, "content_version": 1,
                }, headers=h_gw), (200,), "submit editable v1")
                feed_v1 = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now + 13, "limit": 10,
                }, headers=h_feed), (200,), "rank after editable v1")
                if "post_editable" not in [it["post_id"] for it in feed_v1["items"]]:
                    raise RuntimeError("post_editable v1 phải hiện trên feed")
                edit_v2 = _must(client.post(f"{gw_url}/posts", json={
                    "post_id": "post_editable", "author_id": "author_1",
                    "text": flagged_sample, "topic": "life",
                    "created_at": now - 80, "content_version": 2,
                }, headers=h_gw), (200,), "edit post to toxic v2")
                if edit_v2["moderation_action"] == "ALLOW":
                    raise RuntimeError(f"post_editable v2 chạm rule không được ALLOW, nhận {edit_v2}")
                feed_v2 = _must(client.post(f"{feed_url}/rank", json={
                    "user_id": "viewer_1", "now": now + 14, "limit": 10,
                }, headers=h_feed), (200,), "rank after editable v2")
                _check_visibility(feed_v2, "post_editable", edit_v2["moderation_action"], "sau khi sửa bài")

                # 5. Ghi hiển thị + bấm gắn request_id và kiểm tra thống kê
                req_id = feed2["request_id"]
                _must(client.post(f"{feed_url}/impressions/batch", json={"items": [
                    {"event_id": "e2e-imp-1", "request_id": req_id, "user_id": "viewer_1",
                     "post_id": ids2[0], "position": 0, "shown_at": now + 15},
                ]}, headers=h_feed), (200,), "record impression")
                _must(client.post(f"{feed_url}/events", json={
                    "event_id": "e2e-clk-1", "request_id": req_id, "user_id": "viewer_1",
                    "post_id": ids2[0], "type": "click", "at": now + 20,
                }, headers=h_feed), (200,), "record click")

                stats = _must(client.get(f"{feed_url}/stats", headers=h_feed_adm), (200,), "get stats")
                if stats["total_feeds"] < 2 or stats["total_impressions"] < 1 or stats["total_clicks"] < 1:
                    raise RuntimeError(f"Thống kê không khớp: {stats}")

            print("PILOT E2E OK: moderation -> gateway -> live feed -> review -> appeal -> stats đạt.")
            return 0
        except Exception as e:
            print(f"PILOT E2E LỖI: {e}", file=sys.stderr)
            return 1
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.terminate()
            for proc in procs:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    sys.exit(main())
