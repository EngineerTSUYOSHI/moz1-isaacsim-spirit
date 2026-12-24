#!/usr/bin/env python3
"""
Step 3 (クライアント側): Isaac Sim 上の Moz1 と Spirit 推論サーバーを繋ぐ疎通確認クライアント。

1. Isaac Sim で MOZ1.usda を読み込む
2. カメラ画像と状態を取得して Spirit サーバー (03_run_spirit_server.py) に送信
3. AI から返ってきた 20 次元アクションチャンクを受け取り、ログ表示＆簡易動作を確認

※ 本スクリプトは「Isaac Sim ⇔ Spirit v1.8」の疎通確認用プロトタイプです。
  実タスク（コップを掴む等）を精度良く行うには、20次元 EEF 出力を Moz1 の各関節角度に
  変換する IK (Lula / cuRobo 等) とカメラキャリブレーション調整をここに追加します。

使い方（Isaac Sim の python.sh 経由で実行）:
  /isaac-sim/python.sh scripts/04_run_isaac_moz1_client.py --headless --cycles 5
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path


def http_get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_args() -> argparse.Namespace:
    default_usd = (
        Path(__file__).resolve().parent.parent
        / "external"
        / "robot_usds"
        / "humanoid"
        / "Spirit AI"
        / "MOZ1"
        / "MOZ1.usda"
    )
    parser = argparse.ArgumentParser(description="Isaac Sim Moz1 client for Spirit v1.8")
    parser.add_argument("--usd", type=Path, default=default_usd)
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--task", type=str, default="pick up the cup on the table")
    parser.add_argument("--embodiment", type=str, default="moz1")
    parser.add_argument("--cycles", type=int, default=5, help="Number of inference cycles to run")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--livestream", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.usd.exists():
        raise FileNotFoundError(f"MOZ1.usda が見つかりません: {args.usd}")

    # 1. Spirit サーバー疎通確認
    print(f"🔌 Spirit サーバーに接続中: {args.server}/health")
    meta = http_get_json(f"{args.server}/health")
    state_dim = int(meta["state_dim"])
    image_sizes: dict[str, list[int]] = meta["image_sizes"]
    print(f"✅ サーバー接続OK! state_dim={state_dim}, cameras={list(image_sizes.keys())}")

    # 2. Isaac Sim 起動
    try:
        from isaacsim import SimulationApp
    except ImportError:
        from omni.isaac.kit import SimulationApp  # type: ignore

    simulation_app = SimulationApp({"headless": args.headless or args.livestream, "width": 1280, "height": 720})

    if args.livestream:
        from omni.isaac.core.utils.extensions import enable_extension

        enable_extension("omni.kit.livestream.webrtc")

    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom

    try:
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.utils.stage import add_reference_to_stage
    except ImportError:
        from omni.isaac.core import World  # type: ignore
        from omni.isaac.core.articulations import Articulation as SingleArticulation  # type: ignore
        from omni.isaac.core.utils.stage import add_reference_to_stage  # type: ignore

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    moz1_path = "/World/MOZ1"
    prim = add_reference_to_stage(usd_path=str(args.usd.resolve()), prim_path=moz1_path)
    vsets = prim.GetVariantSets()
    if vsets.HasVariantSet("ROS"):
        vsets.GetVariantSet("ROS").SetVariantSelection("none")
    if vsets.HasVariantSet("Physics"):
        vsets.GetVariantSet("Physics").SetVariantSelection("physx")

    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1037))

    # 観測用の簡易カメラを作成（Moz1 の前方を映す）
    stage = omni.usd.get_context().get_stage()
    obs_cam_path = "/World/SpiritObsCamera"
    cam_prim = UsdGeom.Camera.Define(stage, obs_cam_path)
    cam_xform = UsdGeom.Xformable(cam_prim)
    cam_xform.AddTranslateOp().Set(Gf.Vec3d(0.25, 0.0, 1.55))
    cam_xform.AddRotateXYZOp().Set(Gf.Vec3f(60.0, 0.0, -90.0))

    rp = rep.create.render_product(obs_cam_path, (640, 480))
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb_annotator.attach([rp])

    world.reset()
    moz1 = SingleArticulation(prim_path=moz1_path, name="moz1")
    moz1.initialize()

    # ウォームアップ
    for _ in range(15):
        world.step(render=True)

    print(f"▶️ Spirit v1.8 連携ループ開始 ({args.cycles} サイクル, task='{args.task}')")
    for cycle in range(args.cycles):
        if not simulation_app.is_running():
            break

        # カメラ画像を取得して PNG (base64) 化
        rgba = rgb_annotator.get_data()
        if rgba is not None and rgba.size > 0:
            pil_img = Image.fromarray(rgba[..., :3].astype(np.uint8))
        else:
            pil_img = Image.new("RGB", (640, 480), color=(0, 0, 0))
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        # すべてのカメラキーに画像を割り当て（疎通確認用）
        images_payload = {cam_key: img_b64 for cam_key in image_sizes}

        # 状態ベクトル (20次元: 左腕6+グリッパー1, 右腕6+グリッパー1, 胴体6)
        # 疎通確認フェーズでは 0 ベクトル（実制御では各リンクの現在姿勢を格納）
        state_vec = [0.0] * state_dim

        res = http_post_json(
            f"{args.server}/infer",
            {
                "state": state_vec,
                "images": images_payload,
                "task": args.task,
                "embodiment": args.embodiment,
            },
        )
        actions = np.asarray(res["actions"], dtype=np.float32)
        print(
            f"  [Cycle {cycle + 1}/{args.cycles}] "
            f"latency={res['latency_ms']}ms, actions.shape={actions.shape}, "
            f"step0_head={np.round(actions[0, :6], 4)}"
        )

        # 数ステップ物理を進める
        for _ in range(10):
            world.step(render=True)

    print("✅ Isaac Sim ⇔ Spirit v1.8 連携テスト完了！")
    simulation_app.close()


if __name__ == "__main__":
    main()
