#!/usr/bin/env python3
"""
Step 3 (サーバー側): Spirit-v1.8-Moz1 をシンプルな HTTP 推論サーバーとして起動します。

Isaac Sim とは Python 環境が異なるため、このサーバーを .venv-spirit で起動しておき、
Isaac Sim 側のクライアント (04_run_isaac_moz1_client.py) から HTTP で呼び出します。

使い方:
  source .venv-spirit/bin/activate
  python scripts/03_run_spirit_server.py --port 8000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image


def build_handler(executor):
    cfg = executor.policy.config
    obs_cfg = getattr(cfg, "observation_config", None) or {}
    action_min = None
    action_max = None
    if hasattr(executor.policy, "action_norm"):
        action_min = executor.policy.action_norm.min.detach().float().cpu().tolist()
        action_max = executor.policy.action_norm.max.detach().float().cpu().tolist()
    meta = {
        "status": "ok",
        "state_dim": int(cfg.state_dim),
        "action_dim": int(cfg.action_dim),
        "delta_space": obs_cfg.get("delta_space", "relative"),
        "use_state": bool(getattr(cfg, "use_state", True)),
        "gripper_scale": 0.12,
        "action_min": action_min,
        "action_max": action_max,
        "image_sizes": {k: list(v) for k, v in cfg.image_sizes.items()},
    }

    class SpiritHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, meta)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/infer":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))

                state = np.asarray(req["state"], dtype=np.float32)
                task = req.get("task", "pick up the object")
                embodiment = req.get("embodiment", "moz1")

                obs: dict[str, np.ndarray] = {"observation.state": state}
                images_b64: dict[str, str] = req.get("images", {})
                for cam_key, (h, w) in cfg.image_sizes.items():
                    if cam_key in images_b64:
                        raw = base64.b64decode(images_b64[cam_key])
                        img = Image.open(io.BytesIO(raw)).convert("RGB")
                        obs[cam_key] = np.asarray(img, dtype=np.uint8)
                    else:
                        # 未指定のカメラは黒画像で補完
                        obs[cam_key] = np.zeros((h, w, 3), dtype=np.uint8)

                t0 = time.time()
                actions = executor.infer(obs, task=task, embodiment=embodiment)
                latency_ms = (time.time() - t0) * 1000.0
                self._send_json(
                    200,
                    {
                        "actions": actions.tolist(),
                        "shape": list(actions.shape),
                        "latency_ms": round(latency_ms, 1),
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            print(f"[SpiritServer] {self.address_string()} - {format % args}")

    return SpiritHandler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="HTTP inference server for Spirit-v1.8-Moz1")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root / "checkpoints" / "Spirit-v1.8-Moz1",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    spirit_repo = repo_root / "external" / "spirit-v1.8"
    if str(spirit_repo) not in sys.path:
        sys.path.insert(0, str(spirit_repo))

    from inference.executor import SpiritExecutor

    print(f"🧠 Spirit-v1.8-Moz1 をロード中: {args.checkpoint}")
    executor = SpiritExecutor(str(args.checkpoint), device=args.device, bf16=not args.fp32)
    server = HTTPServer((args.host, args.port), build_handler(executor))
    print(f"🚀 Spirit 推論サーバー起動: http://{args.host}:{args.port}")
    print("   GET  /health  -> モデル情報確認")
    print("   POST /infer   -> 推論実行")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n⏹️ サーバーを停止しました")


if __name__ == "__main__":
    main()
