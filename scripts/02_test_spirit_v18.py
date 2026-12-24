#!/usr/bin/env python3
"""
Step 2: Spirit-v1.8-Moz1 単体の動作確認スクリプト。
ダミーのカメラ画像と状態ベクトルを AI に渡して、アクションが返ってくるか確認します。

使い方:
  source .venv-spirit/bin/activate
  python scripts/02_test_spirit_v18.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Smoke test for Spirit-v1.8-Moz1")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=repo_root / "checkpoints" / "Spirit-v1.8-Moz1",
        help="Path to downloaded Spirit-v1.8-Moz1 checkpoint directory",
    )
    parser.add_argument("--task", type=str, default="pick up the cup on the table")
    parser.add_argument("--embodiment", type=str, default="moz1")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()

    spirit_repo = repo_root / "external" / "spirit-v1.8"
    if str(spirit_repo) not in sys.path:
        sys.path.insert(0, str(spirit_repo))

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"モデルが見つかりません: {args.checkpoint}\n"
            "先に 'bash scripts/01_setup_spirit_env.sh' を実行してください。"
        )

    from inference.executor import SpiritExecutor

    print(f"🧠 Spirit-v1.8-Moz1 をロード中: {args.checkpoint} (device={args.device})")
    t0 = time.time()
    executor = SpiritExecutor(str(args.checkpoint), device=args.device, bf16=not args.fp32)
    cfg = executor.policy.config
    print(f"✅ ロード完了 ({time.time() - t0:.1f}s)")
    print(f"   state_dim   : {cfg.state_dim}")
    print(f"   action_dim  : {cfg.action_dim}")
    print(f"   image_sizes : {dict(cfg.image_sizes)}")

    # チェックポイントが要求するカメラキーとサイズに合わせてダミー観測を作成
    obs: dict[str, np.ndarray] = {
        "observation.state": np.zeros(cfg.state_dim, dtype=np.float32),
    }
    for cam_key, (h, w) in cfg.image_sizes.items():
        obs[cam_key] = np.zeros((h, w, 3), dtype=np.uint8)

    print(f"▶️ 推論を実行中... (task='{args.task}')")
    t1 = time.time()
    actions = executor.infer(obs, task=args.task, embodiment=args.embodiment)
    dt = time.time() - t1

    print(f"✅ 推論成功！ ({dt:.2f}s)")
    print(f"   出力アクション形状: {actions.shape}  (例: [horizon, {cfg.action_dim}])")
    print(f"   最初のステップの値: {np.round(actions[0], 4)}")


if __name__ == "__main__":
    main()
