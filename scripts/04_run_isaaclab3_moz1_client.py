#!/usr/bin/env python3
"""
Step 3 (Isaac Lab 3.0 / Newton 版クライアント):
Learning-about-NVIDIA の uv 環境で Moz1 を描画・シミュレーションしながら、
別ターミナルで起動した Spirit v1.8 サーバー (03_run_spirit_server.py) と通信します。

使い方:
  # ターミナル 1 (~/moz1-isaacsim-spirit):
  source .venv-spirit/bin/activate
  python scripts/03_run_spirit_server.py --port 8000

  # ターミナル 2 (~/Learning-about-NVIDIA):
  uv run python ~/moz1-isaacsim-spirit/scripts/04_run_isaaclab3_moz1_client.py --visualizer newton --cycles 10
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
    parser = argparse.ArgumentParser(description="Isaac Lab 3.0 Moz1 client for Spirit v1.8")
    parser.add_argument("--usd", type=Path, default=default_usd)
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--task", type=str, default="pick up the cup on the table")
    parser.add_argument("--embodiment", type=str, default="moz1")
    parser.add_argument("--cycles", type=int, default=10, help="Number of AI inference cycles")
    parser.add_argument("--steps-per-action", type=int, default=2, help="Sim steps per action step in chunk")
    parser.add_argument(
        "--action-scale",
        type=float,
        default=3.0,
        help="Gain applied to Spirit delta outputs so motion is clearly visible in joint space",
    )
    add_launcher_args(parser)
    return parser.parse_args()


def _spawn_moz1_usd(prim_path: str, cfg, translation=None, orientation=None, stage=None, **kwargs):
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
            vsets.GetVariantSet("Physics").SetVariantSelection("mujoco")
    return prim


def _make_dummy_png_b64(width: int = 224, height: int = 224) -> str:
    """疎通確認用のダミー PNG (カメラ未接続時用)。"""
    from PIL import Image

    img = Image.new("RGB", (width, height), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    args = parse_args()
    if not args.usd.exists():
        raise FileNotFoundError(f"MOZ1.usda が見つかりません: {args.usd}")

    # 1. Spirit サーバー疎通確認
    print(f"🔌 Spirit サーバーに接続中: {args.server}/health")
    meta = http_get_json(f"{args.server}/health")
    state_dim = int(meta["state_dim"])
    image_sizes: dict[str, list[int]] = meta["image_sizes"]
    print(f"✅ サーバー接続OK! state_dim={state_dim}, cameras={list(image_sizes.keys())}")

    import numpy as np
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.app import launch_simulation
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils.configclass import configclass
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    @configclass
    class Moz1UsdFileCfg(sim_utils.UsdFileCfg):
        func = _spawn_moz1_usd

    @configclass
    class Moz1SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.95, 0.95, 0.95)),
        )
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/MOZ1",
            spawn=Moz1UsdFileCfg(usd_path=str(args.usd.resolve())),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.1037)),
            actuators={
                "all_joints": ImplicitActuatorCfg(
                    joint_names_expr=[".*"],
                    stiffness=800.0,
                    damping=80.0,
                ),
            },
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 60.0,
        device=args.device,
        physics=NewtonCfg(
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
        ),
        default_visualizer_cfg=VisualizerCfg(eye=(2.4, 1.4, 1.8), lookat=(0.0, 0.0, 0.9)),
    )

    dummy_img_b64 = _make_dummy_png_b64()

    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(Moz1SceneCfg(num_envs=1, env_spacing=2.5))
        sim.reset()
        scene.reset()

        robot = scene["robot"]
        joint_names = list(robot.joint_names)
        name_to_idx = {n: i for i, n in enumerate(joint_names)}

        # Moz1 の 20次元 (左腕6+グリッパ1, 右腕6+グリッパ1, 胴体6) を対応する関節へ割り当て
        ordered_joint_names = [
            "left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5", "left_joint6", "left_joint7",
            "right_joint1", "right_joint2", "right_joint3", "right_joint4", "right_joint5", "right_joint6", "right_joint7",
            "body_joint1", "body_joint2", "body_joint3", "body_joint4", "body_joint5", "body_joint6",
        ]
        mapped_pairs = [
            (action_col, name_to_idx[jname])
            for action_col, jname in enumerate(ordered_joint_names)
            if jname in name_to_idx
        ]
        print(f"🦾 制御対象の関節数: {len(mapped_pairs)} / {len(joint_names)}")

        current_target = robot.data.joint_pos.clone()

        print(f"▶️ Spirit v1.8 連携ループ開始 ({args.cycles} サイクル, task='{args.task}')")
        for cycle in range(args.cycles):
            if not sim.is_running():
                break

            images_payload = {cam_key: dummy_img_b64 for cam_key in image_sizes}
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
            horizon = actions.shape[0]
            pos_before = robot.data.joint_pos[0].detach().cpu().numpy()

            # 返ってきたアクションチャンク (horizon ステップ分) を順番に再生
            base_target = current_target.clone()
            for t in range(horizon):
                if not sim.is_running():
                    break
                step_target = base_target.clone()
                for action_col, j_idx in mapped_pairs:
                    if action_col < actions.shape[1]:
                        delta = float(np.clip(actions[t, action_col] * args.action_scale, -1.2, 1.2))
                        step_target[:, j_idx] = base_target[:, j_idx] + delta

                for _ in range(args.steps_per_action):
                    if not sim.is_running():
                        break
                    robot.set_joint_position_target(step_target)
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(sim.get_physics_dt())

            current_target = robot.data.joint_pos.clone()
            pos_after = current_target[0].detach().cpu().numpy()
            max_moved = float(np.max(np.abs(pos_after - pos_before))) if len(pos_after) > 0 else 0.0
            print(
                f"  [Cycle {cycle + 1}/{args.cycles}] "
                f"latency={res['latency_ms']}ms, chunk={actions.shape}, "
                f"action_max={float(np.max(np.abs(actions))):.4f}, "
                f"joint_moved_rad={max_moved:.4f}",
                flush=True,
            )

        print("✅ Isaac Lab 3.0 ⇔ Spirit v1.8 連携テスト完了！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
