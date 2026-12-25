#!/usr/bin/env python3
"""
Step 4 (机＋コップ＋実カメラ＋IK 制御):
Isaac Lab 3.0 (Newton) 上に「机と赤いコップ」を配置し、
Moz1 の頭部・手首カメラの映像と 20 次元姿勢を Spirit v1.8 サーバーへ送信して、
AI の手先移動命令を幾何ヤコビアン IK (Damped Least Squares) で両腕 7 軸の関節角度へ変換して動かします。

使い方:
  # 1. AI 連携モード (ターミナル1で 03_run_spirit_server.py --port 8000 --fp32 を起動しておく)
  cd ~/Learning-about-NVIDIA
  uv run python ~/moz1-isaacsim-spirit/scripts/05_moz1_table_cup_ik_spirit.py \
    --visualizer newton \
    --server http://127.0.0.1:8000 \
    --task "pick up the red cup on the table" \
    --cycles 15

  # 2. IK 単体テストモード (AI なしでコップに向かって右手を伸ばす動きを確認)
  cd ~/Learning-about-NVIDIA
  uv run python ~/moz1-isaacsim-spirit/scripts/05_moz1_table_cup_ik_spirit.py \
    --visualizer newton \
    --test-ik-reach
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import urllib.request
from pathlib import Path

import numpy as np


# ==============================================================================
# HTTP ヘルパー
# ==============================================================================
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


def _to_torch(x):
    """Isaac Lab 3.0 の Warp 配列 / PyTorch テンソルを統一的に PyTorch テンソルへ変換。"""
    return x.torch if hasattr(x, "torch") else x


# ==============================================================================
# 3D 姿勢・回転ヘルパー (依存ゼロ、Isaac Lab 3.0 / Newton の XYZW クォータニオン規約)
# ==============================================================================
def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    trace = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    angle = math.acos(float(trace))
    if angle < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    denom = 2.0 * math.sin(angle)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / denom
    return axis * angle


def rotvec_to_rotmat(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = v / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def make_transform(pos: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotmat
    T[:3, 3] = pos
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = T[:3, :3].T
    inv[:3, 3] = -inv[:3, :3] @ T[:3, 3]
    return inv


def transform_to_pose6(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3], rotmat_to_rotvec(T[:3, :3])]).astype(np.float32)


def pose6_to_transform(pose6: np.ndarray) -> np.ndarray:
    return make_transform(np.asarray(pose6[:3], dtype=np.float64), rotvec_to_rotmat(np.asarray(pose6[3:6], dtype=np.float64)))


# ==============================================================================
# USD ステージから各関節の正確な回転軸・子リンク情報を取得して幾何ヤコビアン IK を解く
# ==============================================================================
def extract_revolute_joint_meta(stage, root_prim_prefix: str) -> dict[str, dict]:
    """USD ステージの PhysicsRevoluteJoint から関節軸・ローカル位置・子リンク名を取得する。"""
    from pxr import UsdPhysics

    axis_map = {
        "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    meta: dict[str, dict] = {}
    for prim in stage.Traverse():
        path_str = str(prim.GetPath())
        if not path_str.startswith(root_prim_prefix):
            continue
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        joint = UsdPhysics.RevoluteJoint(prim)
        jname = prim.GetName()
        axis_token = joint.GetAxisAttr().Get() or "Z"
        axis_local = axis_map.get(str(axis_token).upper(), axis_map["Z"])

        local_pos1 = joint.GetLocalPos1Attr().Get()
        lp1 = np.array([local_pos1[0], local_pos1[1], local_pos1[2]], dtype=np.float64) if local_pos1 else np.zeros(3)

        local_rot1 = joint.GetLocalRot1Attr().Get()
        if local_rot1 is not None:
            imag = local_rot1.GetImaginary()
            q1 = np.array([imag[0], imag[1], imag[2], local_rot1.GetReal()], dtype=np.float64)
            rot1 = quat_xyzw_to_rotmat(q1)
        else:
            rot1 = np.eye(3, dtype=np.float64)

        body1_targets = joint.GetBody1Rel().GetTargets()
        child_body = body1_targets[0].name if body1_targets else None
        meta[jname] = {
            "axis_in_child": rot1 @ axis_local,
            "pos_in_child": lp1,
            "child_body": child_body,
        }
    return meta


def solve_arm_dls_ik_step(
    *,
    arm_joint_names: list[str],
    arm_joint_ids: list[int],
    joint_meta: dict[str, dict],
    body_name_to_id: dict[str, int],
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    ee_body_id: int,
    target_ee_pos_w: np.ndarray,
    target_ee_rot_w: np.ndarray | None = None,
    damping: float = 0.08,
    pos_gain: float = 0.65,
    rot_gain: float = 0.35,
    max_dq: float = 0.12,
) -> np.ndarray:
    """7軸アームの幾何ヤコビアンを計算し、Damped Least Squares で 1 ステップ分の関節角増分 dq を返す。"""
    n_j = len(arm_joint_names)
    ee_pos = body_pos_w[ee_body_id]
    ee_rot = quat_xyzw_to_rotmat(body_quat_w[ee_body_id])

    J_pos = np.zeros((3, n_j), dtype=np.float64)
    J_rot = np.zeros((3, n_j), dtype=np.float64)

    for col, jname in enumerate(arm_joint_names):
        info = joint_meta.get(jname)
        if info is None or info["child_body"] not in body_name_to_id:
            continue
        bid = body_name_to_id[info["child_body"]]
        b_pos = body_pos_w[bid]
        b_rot = quat_xyzw_to_rotmat(body_quat_w[bid])
        j_pos_w = b_pos + b_rot @ info["pos_in_child"]
        j_axis_w = b_rot @ info["axis_in_child"]
        J_pos[:, col] = np.cross(j_axis_w, ee_pos - j_pos_w)
        J_rot[:, col] = j_axis_w

    pos_err = (target_ee_pos_w - ee_pos) * pos_gain
    # 大きすぎる目標ジャンプを 1 ステップあたり 8cm 以内に制限して安定化
    err_norm = float(np.linalg.norm(pos_err))
    if err_norm > 0.08:
        pos_err = pos_err * (0.08 / err_norm)

    if target_ee_rot_w is not None:
        R_err = target_ee_rot_w @ ee_rot.T
        rot_err = rotmat_to_rotvec(R_err) * rot_gain
        J = np.vstack([J_pos, J_rot])  # (6, n_j)
        err = np.concatenate([pos_err, rot_err])  # (6,)
        lam2 = (damping ** 2) * np.eye(6, dtype=np.float64)
    else:
        J = J_pos  # (3, n_j)
        err = pos_err  # (3,)
        lam2 = (damping ** 2) * np.eye(3, dtype=np.float64)

    dq = J.T @ np.linalg.solve(J @ J.T + lam2, err)
    return np.clip(dq, -max_dq, max_dq)


# ==============================================================================
# CLI 引数・シーン定義
# ==============================================================================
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
    parser = argparse.ArgumentParser(description="Moz1 tabletop cup scene with real cameras and Jacobian IK")
    parser.add_argument("--usd", type=Path, default=default_usd)
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--task", type=str, default="pick up the red cup on the table")
    parser.add_argument("--embodiment", type=str, default="moz1")
    parser.add_argument("--cycles", type=int, default=15, help="Number of Spirit inference cycles")
    parser.add_argument("--chunk-steps", type=int, default=16, help="How many steps from each action chunk to execute")
    parser.add_argument("--sim-steps-per-action", type=int, default=3, help="Physics steps per action step")
    parser.add_argument("--save-cam-dir", type=Path, default=Path("outputs/cams"), help="Save camera PNGs here")
    parser.add_argument(
        "--test-ik-reach",
        action="store_true",
        help="Run a standalone IK reach demo toward the red cup without Spirit server",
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


def _camera_rgb_to_png_b64(camera_sensor, save_path: Path | None = None) -> str:
    from PIL import Image

    rgb_t = _to_torch(camera_sensor.data.output["rgb"])[0, ..., :3]
    arr = rgb_t.detach().cpu().numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    args = parse_args()
    if not args.usd.exists():
        raise FileNotFoundError(f"MOZ1.usda が見つかりません: {args.usd}")

    meta = None
    image_sizes: dict[str, list[int]] = {}
    if not args.test_ik_reach:
        print(f"🔌 Spirit サーバーに接続中: {args.server}/health")
        meta = http_get_json(f"{args.server}/health")
        image_sizes = meta["image_sizes"]
        print(f"✅ サーバー接続OK! state_dim={meta['state_dim']}, cameras={list(image_sizes.keys())}")

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.app import launch_simulation
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg, SimulationCfg, SimulationContext
    from isaaclab.utils.configclass import configclass
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
    from isaaclab_tasks.utils.presets import MultiBackendRendererCfg

    def _renderer_cfg():
        cfg = MultiBackendRendererCfg().newton_renderer
        cfg.enable_shadows = True
        return cfg

    @configclass
    class Moz1UsdFileCfg(sim_utils.UsdFileCfg):
        func = _spawn_moz1_usd

    @configclass
    class Moz1TabletopSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.95, 0.95)),
        )
        key_light = AssetBaseCfg(
            prim_path="/World/KeyLight",
            spawn=sim_utils.DistantLightCfg(intensity=800.0, color=(1.0, 0.98, 0.95), angle=10.0),
        )

        # Moz1 本体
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

        # 正面の机（固定オブジェクト、天板高さ z = 0.72m）
        table = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=(0.65, 1.10, 0.72),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=50.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.58, 0.42)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.72, 0.0, 0.36)),
        )

        # 机の上の赤いコップ（物理あり・掴めるサイズ）
        cup = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/RedCup",
            spawn=sim_utils.CylinderCfg(
                radius=0.036,
                height=0.11,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=0.15),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.12, 0.12)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.52, -0.10, 0.78)),
        )

        # 頭部視点カメラ（Moz1 の頭の位置から机と赤いコップを確実に見下ろす）
        head_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/HeadViewCamera",
            spawn=PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955),
            offset=CameraCfg.OffsetCfg(
                pos=(0.12, 0.0, 1.50),
                rot=(0.0, 0.4226, 0.0, 0.9063),  # +50deg pitch downward (world XYZW)
                convention="world",
            ),
            data_types=["rgb"],
            width=320,
            height=240,
            update_period=0.0,
            update_latest_camera_pose=True,
            renderer_cfg=_renderer_cfg(),
            background_color=(0.25, 0.25, 0.28),
        )

        # 左手首カメラ
        left_wrist_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/MOZ1/left07/spirit_left_cam",
            spawn=PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955),
            offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
            data_types=["rgb"],
            width=224,
            height=224,
            update_period=0.0,
            update_latest_camera_pose=True,
            renderer_cfg=_renderer_cfg(),
            background_color=(0.25, 0.25, 0.28),
        )

        # 右手首カメラ
        right_wrist_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/MOZ1/right07/spirit_right_cam",
            spawn=PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955),
            offset=CameraCfg.OffsetCfg(pos=(0.05, 0.0, 0.05), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
            data_types=["rgb"],
            width=224,
            height=224,
            update_period=0.0,
            update_latest_camera_pose=True,
            renderer_cfg=_renderer_cfg(),
            background_color=(0.25, 0.25, 0.28),
        )

    sim_cfg = SimulationCfg(
        dt=1.0 / 60.0,
        device=args.device,
        physics=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=600,
                nconmax=500,
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            num_substeps=2,
            debug_mode=False,
        ),
        default_visualizer_cfg=VisualizerCfg(eye=(1.8, 1.3, 1.55), lookat=(0.35, 0.0, 0.85)),
    )

    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(Moz1TabletopSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        scene.reset()

        robot = scene["robot"]
        cup = scene["cup"]
        head_cam = scene.sensors["head_camera"]
        left_cam = scene.sensors["left_wrist_camera"]
        right_cam = scene.sensors["right_wrist_camera"]

        joint_names = list(robot.joint_names)
        body_names = list(robot.body_names)
        joint_name_to_id = {n: i for i, n in enumerate(joint_names)}
        body_name_to_id = {n: i for i, n in enumerate(body_names)}

        left_arm_names = [f"left_joint{i}" for i in range(1, 8) if f"left_joint{i}" in joint_name_to_id]
        right_arm_names = [f"right_joint{i}" for i in range(1, 8) if f"right_joint{i}" in joint_name_to_id]
        left_arm_ids = [joint_name_to_id[n] for n in left_arm_names]
        right_arm_ids = [joint_name_to_id[n] for n in right_arm_names]

        # グリッパー関節を自動検出 (OmniPicker の可動関節)
        left_grip_ids = [
            i for i, n in enumerate(joint_names)
            if "left" in n.lower() and any(k in n.lower() for k in ("grip", "finger", "knuckle", "picker"))
        ]
        right_grip_ids = [
            i for i, n in enumerate(joint_names)
            if "right" in n.lower() and any(k in n.lower() for k in ("grip", "finger", "knuckle", "picker"))
        ]

        # 手先・胴体リンク ID
        left_ee_id = body_name_to_id.get("left07", 0)
        right_ee_id = body_name_to_id.get("right07", 0)
        torso_id = body_name_to_id.get("waist03", body_name_to_id.get("body06", 0))

        # USD ステージから各関節の厳密な回転軸を取得
        stage = sim.stage
        joint_meta = extract_revolute_joint_meta(stage, "/World/envs/env_0/MOZ1")
        print(
            f"🦾 IK 初期化完了: left_arm={len(left_arm_ids)}軸, right_arm={len(right_arm_ids)}軸, "
            f"extracted_joints={len(joint_meta)}, ee=(left07:{left_ee_id}, right07:{right_ee_id})"
        )

        # 頭部カメラを確実に机の上の赤いコップへ向ける
        try:
            eyes = torch.tensor([[0.12, 0.0, 1.50]], device=sim.device, dtype=torch.float32)
            targets = torch.tensor([[0.55, 0.0, 0.78]], device=sim.device, dtype=torch.float32)
            head_cam.set_world_poses_from_view(eyes, targets)
        except Exception as exc:
            print(f"⚠️ set_world_poses_from_view スキップ（OffsetCfg を使用）: {exc}")

        # 少し物理を安定させる＋顔を少し下に向ける
        q_init = _to_torch(robot.data.joint_pos).clone()
        if "head_joint2" in joint_name_to_id:
            q_init[0, joint_name_to_id["head_joint2"]] = 0.45
        for _ in range(20):
            robot.set_joint_position_target(q_init)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

        # ======================================================================
        # モード A: IK 単体テスト（赤いコップの上まで右手をスーッと伸ばす）
        # ======================================================================
        if args.test_ik_reach:
            print("🎯 [IK 単体テスト] 机の上の赤いコップに向かって右手を伸ばします...")
            q_target = _to_torch(robot.data.joint_pos).clone()

            # 初回カメラ画像を保存して確認できるようにする
            _camera_rgb_to_png_b64(head_cam, args.save_cam_dir / "head_cam.png")
            print(f"📸 頭部カメラ映像を保存しました: {args.save_cam_dir / 'head_cam.png'}")

            for step in range(240):
                if not sim.is_running():
                    break
                b_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
                b_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
                cup_pos = _to_torch(cup.data.root_pos_w)[0].detach().cpu().numpy()

                # 最初の 120 ステップはコップの少し上、後半はコップの位置へ
                goal_pos = cup_pos + np.array([-0.04, 0.0, 0.14 if step < 120 else 0.05], dtype=np.float64)
                dq = solve_arm_dls_ik_step(
                    arm_joint_names=right_arm_names,
                    arm_joint_ids=right_arm_ids,
                    joint_meta=joint_meta,
                    body_name_to_id=body_name_to_id,
                    body_pos_w=b_pos,
                    body_quat_w=b_quat,
                    ee_body_id=right_ee_id,
                    target_ee_pos_w=goal_pos,
                    target_ee_rot_w=None,
                )
                for col, jid in enumerate(right_arm_ids):
                    q_target[0, jid] = float(_to_torch(robot.data.joint_pos)[0, jid]) + float(dq[col])

                robot.set_joint_position_target(q_target)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim.get_physics_dt())

                if step % 30 == 0:
                    dist = float(np.linalg.norm(goal_pos - b_pos[right_ee_id]))
                    print(f"  [Step {step:03d}] 右手先 → コップ目標までの距離: {dist * 100:.1f} cm", flush=True)

            print("✅ IK 単体テスト完了！")
            return 0

        # ======================================================================
        # モード B: Spirit v1.8 連携モード（実カメラ映像 → AI 推論 → IK で両腕制御）
        # ======================================================================
        assert meta is not None
        delta_space = meta.get("delta_space", "relative")
        q_target = _to_torch(robot.data.joint_pos).clone()

        # スタート前に両手を机の上（ホーム構え）へ移動させてから AI に引き継ぐ
        print("🙌 両手を机の上のホーム構えに移動中...")
        left_ready = np.array([0.40, 0.22, 0.90], dtype=np.float64)
        right_ready = np.array([0.40, -0.22, 0.90], dtype=np.float64)
        for _ in range(70):
            if not sim.is_running():
                break
            cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            cur_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
            cur_q = _to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()
            dq_l = solve_arm_dls_ik_step(
                arm_joint_names=left_arm_names,
                arm_joint_ids=left_arm_ids,
                joint_meta=joint_meta,
                body_name_to_id=body_name_to_id,
                body_pos_w=cur_pos,
                body_quat_w=cur_quat,
                ee_body_id=left_ee_id,
                target_ee_pos_w=left_ready,
            )
            dq_r = solve_arm_dls_ik_step(
                arm_joint_names=right_arm_names,
                arm_joint_ids=right_arm_ids,
                joint_meta=joint_meta,
                body_name_to_id=body_name_to_id,
                body_pos_w=cur_pos,
                body_quat_w=cur_quat,
                ee_body_id=right_ee_id,
                target_ee_pos_w=right_ready,
            )
            for col, jid in enumerate(left_arm_ids):
                q_target[0, jid] = float(cur_q[jid] + dq_l[col])
            for col, jid in enumerate(right_arm_ids):
                q_target[0, jid] = float(cur_q[jid] + dq_r[col])
            robot.set_joint_position_target(q_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

        print(
            f"▶️ Spirit v1.8 × 実カメラ × IK ループ開始 "
            f"({args.cycles} サイクル, delta_space={delta_space}, task='{args.task}')"
        )

        for cycle in range(args.cycles):
            if not sim.is_running():
                break

            # 1. 実カメラ 3 台の RGB 映像を取得（初回は確認用 PNG を保存）
            save_head = (args.save_cam_dir / f"head_cycle{cycle:02d}.png") if cycle == 0 else None
            save_left = (args.save_cam_dir / f"left_cycle{cycle:02d}.png") if cycle == 0 else None
            save_right = (args.save_cam_dir / f"right_cycle{cycle:02d}.png") if cycle == 0 else None

            head_b64 = _camera_rgb_to_png_b64(head_cam, save_head)
            left_b64 = _camera_rgb_to_png_b64(left_cam, save_left)
            right_b64 = _camera_rgb_to_png_b64(right_cam, save_right)
            if cycle == 0:
                print(f"📸 カメラ映像を保存しました: {args.save_cam_dir}/ (head / left / right)")

            images_payload: dict[str, str] = {}
            for cam_key in image_sizes:
                low = cam_key.lower()
                if "left" in low:
                    images_payload[cam_key] = left_b64
                elif "right" in low:
                    images_payload[cam_key] = right_b64
                else:
                    images_payload[cam_key] = head_b64

            # 2. 現在の 20 次元状態ベクトルを構築 (胴体基準の左手先6+G1, 右手先6+G1, ベース基準の胴体6)
            b_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            b_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
            root_pos = _to_torch(robot.data.root_pos_w)[0].detach().cpu().numpy()
            root_quat = _to_torch(robot.data.root_quat_w)[0].detach().cpu().numpy()

            T_base = make_transform(root_pos, quat_xyzw_to_rotmat(root_quat))
            T_torso = make_transform(b_pos[torso_id], quat_xyzw_to_rotmat(b_quat[torso_id]))
            T_left = make_transform(b_pos[left_ee_id], quat_xyzw_to_rotmat(b_quat[left_ee_id]))
            T_right = make_transform(b_pos[right_ee_id], quat_xyzw_to_rotmat(b_quat[right_ee_id]))

            state_vec = np.zeros(int(meta["state_dim"]), dtype=np.float32)
            state_vec[0:6] = transform_to_pose6(invert_transform(T_torso) @ T_left)
            state_vec[7:13] = transform_to_pose6(invert_transform(T_torso) @ T_right)
            state_vec[14:20] = transform_to_pose6(invert_transform(T_base) @ T_torso)

            # 3. Spirit v1.8 へ推論リクエスト
            res = http_post_json(
                f"{args.server}/infer",
                {
                    "state": state_vec.tolist(),
                    "images": images_payload,
                    "task": args.task,
                    "embodiment": args.embodiment,
                },
            )
            actions = np.asarray(res["actions"], dtype=np.float32)
            n_exec = min(args.chunk_steps, actions.shape[0])

            # 4. 返ってきた手先デルタ (20次元) を現在の手先ワールド姿勢に適用し、IK で両腕を動かす
            T_left_ref = T_left.copy()
            T_right_ref = T_right.copy()
            R_torso = T_torso[:3, :3]

            for t in range(n_exec):
                if not sim.is_running():
                    break
                act = actions[t]
                if delta_space == "rotary":
                    # 胴体フレーム基準の平行移動差分 + 回転差分
                    left_goal_pos = T_left_ref[:3, 3] + R_torso @ act[0:3]
                    right_goal_pos = T_right_ref[:3, 3] + R_torso @ act[7:10]
                    left_goal_rot = R_torso @ rotvec_to_rotmat(act[3:6]) @ R_torso.T @ T_left_ref[:3, :3]
                    right_goal_rot = R_torso @ rotvec_to_rotmat(act[10:13]) @ R_torso.T @ T_right_ref[:3, :3]
                else:
                    T_left_goal = T_left_ref @ pose6_to_transform(act[0:6])
                    T_right_goal = T_right_ref @ pose6_to_transform(act[7:13])
                    left_goal_pos, left_goal_rot = T_left_goal[:3, 3], T_left_goal[:3, :3]
                    right_goal_pos, right_goal_rot = T_right_goal[:3, 3], T_right_goal[:3, :3]

                for _ in range(args.sim_steps_per_action):
                    if not sim.is_running():
                        break
                    cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
                    cur_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
                    cur_q = _to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()

                    dq_l = solve_arm_dls_ik_step(
                        arm_joint_names=left_arm_names,
                        arm_joint_ids=left_arm_ids,
                        joint_meta=joint_meta,
                        body_name_to_id=body_name_to_id,
                        body_pos_w=cur_pos,
                        body_quat_w=cur_quat,
                        ee_body_id=left_ee_id,
                        target_ee_pos_w=left_goal_pos,
                        target_ee_rot_w=left_goal_rot,
                    )
                    dq_r = solve_arm_dls_ik_step(
                        arm_joint_names=right_arm_names,
                        arm_joint_ids=right_arm_ids,
                        joint_meta=joint_meta,
                        body_name_to_id=body_name_to_id,
                        body_pos_w=cur_pos,
                        body_quat_w=cur_quat,
                        ee_body_id=right_ee_id,
                        target_ee_pos_w=right_goal_pos,
                        target_ee_rot_w=right_goal_rot,
                    )
                    for col, jid in enumerate(left_arm_ids):
                        q_target[0, jid] = float(cur_q[jid] + dq_l[col])
                    for col, jid in enumerate(right_arm_ids):
                        q_target[0, jid] = float(cur_q[jid] + dq_r[col])

                    # グリッパー指令があれば反映
                    for gid in left_grip_ids:
                        q_target[0, gid] = float(np.clip(act[6], 0.0, 1.0))
                    for gid in right_grip_ids:
                        q_target[0, gid] = float(np.clip(act[13], 0.0, 1.0))

                    robot.set_joint_position_target(q_target)
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(sim.get_physics_dt())

            cup_pos = _to_torch(cup.data.root_pos_w)[0].detach().cpu().numpy()
            cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            dist_r = float(np.linalg.norm(cup_pos - cur_pos[right_ee_id]))
            dist_l = float(np.linalg.norm(cup_pos - cur_pos[left_ee_id]))
            print(
                f"  [Cycle {cycle + 1:02d}/{args.cycles}] latency={res['latency_ms']}ms | "
                f"コップまでの距離: 左手={dist_l * 100:.1f}cm, 右手={dist_r * 100:.1f}cm",
                flush=True,
            )

        print("✅ 実カメラ × IK × Spirit v1.8 デモ完了！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
