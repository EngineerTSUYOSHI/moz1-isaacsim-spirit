#!/usr/bin/env python3
"""
Step 1: Isaac Sim で Spirit AI Moz1 (MOZ1.usda) を読み込み、動作確認するスクリプト。

使い方（Isaac Sim の python.sh 経由で実行）:
  # 画面なし (headless) で読み込みテスト + 関節を動かしてログ確認 + 画像保存
  /isaac-sim/python.sh scripts/01_launch_moz1_isaac.py --headless --steps 120 --save-snapshot outputs/moz1_snapshot.png

  # GUI / WebRTC ストリーミング付きで起動してブラウザから見る場合
  /isaac-sim/python.sh scripts/01_launch_moz1_isaac.py --livestream
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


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
    parser = argparse.ArgumentParser(description="Load and test Spirit AI Moz1 in Isaac Sim")
    parser.add_argument("--usd", type=Path, default=default_usd, help="Path to MOZ1.usda")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument(
        "--livestream",
        action="store_true",
        help="Enable WebRTC livestreaming (useful on AWS EC2)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of simulation steps to run (0 = run until closed)",
    )
    parser.add_argument(
        "--save-snapshot",
        type=Path,
        default=None,
        help="Optional PNG path to save a verification screenshot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.usd.exists():
        raise FileNotFoundError(
            f"MOZ1.usda が見つかりません: {args.usd}\n"
            "先に 'bash scripts/00_setup_assets.sh' を実行してください。"
        )

    # Isaac Sim 4.5 / 5.x どちらでも動くように SimulationApp をインポート
    try:
        from isaacsim import SimulationApp
    except ImportError:
        from omni.isaac.kit import SimulationApp  # type: ignore

    app_config = {
        "headless": args.headless or args.livestream,
        "width": 1280,
        "height": 720,
    }
    simulation_app = SimulationApp(app_config)

    if args.livestream:
        from omni.isaac.core.utils.extensions import enable_extension

        enable_extension("omni.kit.livestream.webrtc")
        print("🌐 WebRTC Livestream を有効化しました (ポート 8211 / 49100 等)")

    import numpy as np
    import omni.usd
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

    # Moz1 をステージに追加 (env/empty.usda の高さ 0.1037m に合わせる)
    moz1_prim_path = "/World/MOZ1"
    print(f"🤖 Moz1 を読み込み中: {args.usd}")
    prim = add_reference_to_stage(usd_path=str(args.usd.resolve()), prim_path=moz1_prim_path)

    # ROS2 なしで単体起動できるよう、ROS バリアントを "none" に切り替え
    vsets = prim.GetVariantSets()
    if vsets.HasVariantSet("ROS"):
        vsets.GetVariantSet("ROS").SetVariantSelection("none")
    if vsets.HasVariantSet("Physics"):
        vsets.GetVariantSet("Physics").SetVariantSelection("physx")

    # 初期位置を設定
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.1037))

    # 確認用カメラを正面斜め上に配置
    stage = omni.usd.get_context().get_stage()
    overview_cam_path = "/World/OverviewCamera"
    cam_prim = UsdGeom.Camera.Define(stage, overview_cam_path)
    cam_xform = UsdGeom.Xformable(cam_prim)
    cam_xform.AddTranslateOp().Set(Gf.Vec3d(2.2, 1.4, 1.8))
    cam_xform.AddRotateXYZOp().Set(Gf.Vec3f(65.0, 0.0, 122.0))

    world.reset()

    moz1 = SingleArticulation(prim_path=moz1_prim_path, name="moz1")
    moz1.initialize()

    dof_names = list(moz1.dof_names or [])
    num_dof = len(dof_names)
    print(f"✅ Moz1 読み込み成功！ 検出された関節数: {num_dof}")
    for i, name in enumerate(dof_names):
        print(f"   [{i:02d}] {name}")

    # 腕の関節っぽい名前を自動検出して軽く動かすデモ
    arm_indices = [
        i for i, n in enumerate(dof_names) if any(k in n.lower() for k in ("left", "right", "arm", "shoulder", "elbow"))
    ]
    base_positions = moz1.get_joint_positions()
    if base_positions is None:
        base_positions = np.zeros(num_dof, dtype=np.float32)

    snapshot_taken = False
    step = 0
    print("▶️ シミュレーション開始（腕をゆっくり動かします）...")
    while simulation_app.is_running():
        if args.steps > 0 and step >= args.steps:
            break

        if num_dof > 0 and arm_indices:
            target = base_positions.copy()
            wave = 0.25 * math.sin(step * 0.05)
            for idx in arm_indices[:4]:
                target[idx] = base_positions[idx] + wave
            moz1.set_joint_position_targets(target)

        world.step(render=True)

        if args.save_snapshot and not snapshot_taken and step == min(30, max(1, args.steps - 1)):
            try:
                from PIL import Image
                import omni.replicator.core as rep

                rp = rep.create.render_product(overview_cam_path, (960, 540))
                rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                rgb.attach([rp])
                for _ in range(5):
                    world.step(render=True)
                data = rgb.get_data()
                if data is not None and data.size > 0:
                    args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(data[..., :3]).save(args.save_snapshot)
                    print(f"📸 スナップショットを保存しました: {args.save_snapshot}")
                snapshot_taken = True
            except Exception as exc:
                print(f"⚠️ スナップショット保存をスキップしました: {exc}")
                snapshot_taken = True

        step += 1

    print(f"✅ 完了（{step} ステップ実行）")
    simulation_app.close()


if __name__ == "__main__":
    main()
