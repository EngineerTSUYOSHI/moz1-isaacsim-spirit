#!/usr/bin/env python3
"""
Step 1 (Isaac Lab 3.0 / Kit-less / Newton 版):
Learning-about-NVIDIA の uv 環境 (isaaclab==3.0.0) のまま、
コンテナなし・追加インストールなしで Spirit AI Moz1 (MOZ1.usda) を読み込んで動かすスクリプト。

使い方（Learning-about-NVIDIA フォルダで実行）:
  # 画面なし (最速テスト)
  uv run python ~/moz1-isaacsim-spirit/scripts/01_launch_moz1_isaaclab3.py --visualizer none --steps 120

  # Newton ビューアで画面表示しながら動かす場合
  uv run python ~/moz1-isaacsim-spirit/scripts/01_launch_moz1_isaaclab3.py --visualizer newton --steps 600
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    from isaaclab.app import add_launcher_args

    default_usd = (
        Path(__file__).resolve().parent.parent
        / "external"
        / "robot_usds"
        / "humanoid"
        / "Spirit AI"
        / "MOZ1"
        / "MOZ1.usda"
    )
    parser = argparse.ArgumentParser(description="Load and test Spirit AI Moz1 in Isaac Lab 3.0 (Kit-less)")
    parser.add_argument("--usd", type=Path, default=default_usd, help="Path to MOZ1.usda")
    parser.add_argument("--steps", type=int, default=120, help="Number of simulation steps to run")
    parser.add_argument(
        "--backend",
        choices=("newton", "ovphysx"),
        default="newton",
        help="Physics backend (default: newton)",
    )
    add_launcher_args(parser)
    return parser.parse_args()


def _spawn_moz1_usd(prim_path: str, cfg, translation=None, orientation=None, stage=None, **kwargs):
    """MOZ1.usda を読み込み、ROS バリアントを none に切り替えてスタンドアロン動作させる。"""
    import isaaclab.sim as sim_utils

    prim = sim_utils.spawn_from_usd(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        stage=stage,
        **kwargs,
    )
    if prim is not None and prim.IsValid():
        vsets = prim.GetVariantSets()
        if vsets.HasVariantSet("ROS"):
            vsets.GetVariantSet("ROS").SetVariantSelection("none")
        if vsets.HasVariantSet("Physics"):
            target_variant = getattr(cfg, "moz1_physics_variant", "mujoco")
            vsets.GetVariantSet("Physics").SetVariantSelection(target_variant)
    return prim


def main() -> int:
    args = parse_args()
    if not args.usd.exists():
        raise FileNotFoundError(
            f"MOZ1.usda が見つかりません: {args.usd}\n"
            "先に ~/moz1-isaacsim-spirit で 'bash scripts/00_setup_assets.sh' を実行してください。"
        )

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.app import launch_simulation
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils.configclass import configclass
    from isaaclab.visualizers import VisualizerCfg

    if args.backend == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

        physics_cfg = NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=500,
                nconmax=400,
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            num_substeps=2,
            debug_mode=False,
        )
        moz1_variant = "mujoco"
    else:
        from isaaclab_ov.physics import OvPhysxCfg

        physics_cfg = OvPhysxCfg()
        moz1_variant = "physx"

    @configclass
    class Moz1UsdFileCfg(sim_utils.UsdFileCfg):
        func = _spawn_moz1_usd
        moz1_physics_variant: str = moz1_variant

    @configclass
    class Moz1SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.GroundPlaneCfg(),
        )
        light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.95)),
        )
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/MOZ1",
            spawn=Moz1UsdFileCfg(
                usd_path=str(args.usd.resolve()),
                moz1_physics_variant=moz1_variant,
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.1037),
            ),
            actuators={
                "all_joints": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=80.0,
                    damping=10.0,
                ),
            },
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 60.0,
        device=args.device,
        physics=physics_cfg,
        default_visualizer_cfg=VisualizerCfg(eye=(2.4, 1.4, 1.8), lookat=(0.0, 0.0, 0.9)),
    )

    print(f"🤖 Moz1 を Isaac Lab 3.0 ({args.backend}) で読み込み中: {args.usd}")
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(Moz1SceneCfg(num_envs=1, env_spacing=2.5))
        sim.reset()
        scene.reset()

        robot = scene["robot"]
        joint_names = list(robot.joint_names)
        num_joints = len(joint_names)
        print(f"✅ Moz1 読み込み成功！ 検出された関節数: {num_joints}")
        for i, name in enumerate(joint_names):
            print(f"   [{i:02d}] {name}")

        arm_indices = [
            i
            for i, n in enumerate(joint_names)
            if any(k in n.lower() for k in ("left", "right", "arm", "shoulder", "elbow"))
        ]
        default_pos = robot.data.default_joint_pos.clone()

        print(f"▶️ シミュレーション開始 ({args.steps} ステップ)...")
        for step in range(args.steps):
            if not sim.is_running():
                break

            if num_joints > 0 and arm_indices:
                target = default_pos.clone()
                wave = 0.25 * math.sin(step * 0.08)
                for idx in arm_indices[:4]:
                    target[:, idx] = default_pos[:, idx] + wave
                robot.set_joint_position_target(target)

            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

        print(f"✅ 完了！（{args.steps} ステップ正常終了）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
