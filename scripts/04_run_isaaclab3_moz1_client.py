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
    parser.add_argument("--steps-per-cycle", type=int, default=20, help="Sim steps per AI cycle")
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
                    stiffness=80.0,
                    damping=10.0,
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
        arm_indices = [
            i
            for i, n in enumerate(joint_names)
            if any(k in n.lower() for k in ("left", "right", "arm", "shoulder", "elbow"))
        ]
        default_pos = robot.data.default_joint_pos.clone()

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
            print(
                f"  [Cycle {cycle + 1}/{args.cycles}] "
                f"latency={res['latency_ms']}ms, actions.shape={actions.shape}, "
                f"step0_head={np.round(actions[0, :6], 4)}",
                flush=True,
            )

            # 疎通確認用に AI 出力の先頭成分で腕を小さく動かして反応を可視化
            target = default_pos.clone()
            for k, j_idx in enumerate(arm_indices[: min(len(arm_indices), actions.shape[1])]):
                delta = float(np.clip(actions[0, k], -0.35, 0.35))
                target[:, j_idx] = default_pos[:, j_idx] + delta

            for _ in range(args.steps_per_cycle):
                if not sim.is_running():
                    break
                robot.set_joint_position_target(target)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim.get_physics_dt())

        print("✅ Isaac Lab 3.0 ⇔ Spirit v1.8 連携テスト完了！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
