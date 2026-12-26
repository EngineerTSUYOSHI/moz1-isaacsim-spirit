#!/usr/bin/env python3
"""
Step 5 (ボールを掴んで箱に入れるタスク — 2本指 OmniPicker 版):
机の上に「赤いボール」と「青い箱（上が開いた箱）」を配置し、
以下の 2 モードで Moz1 を動かしてテストできます。

1. IK 自動デモモード (AI なしで物理的に「掴む→運ぶ→箱へ入れる」を検証):
   cd ~/Learning-about-NVIDIA
   uv run python ~/moz1-isaacsim-spirit/scripts/06_moz1_ball_to_box.py \
     --visualizer newton \
     --demo-pick-place

2. Spirit v1.8 (VLA) 連携モード (ターミナル1で 03_run_spirit_server.py --port 8000 --fp32 を起動):
   cd ~/Learning-about-NVIDIA
   uv run python ~/moz1-isaacsim-spirit/scripts/06_moz1_ball_to_box.py \
     --visualizer newton \
     --server http://127.0.0.1:8000 \
     --task "pick up the red ball and put it into the blue box" \
     --chunk-steps 8 \
     --cycles 30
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
# HTTP / テンソル / 3D 姿勢ヘルパー (Isaac Lab 3.0 / Newton XYZW クォータニオン)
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
    return x.torch if hasattr(x, "torch") else x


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
    return make_transform(
        np.asarray(pose6[:3], dtype=np.float64),
        rotvec_to_rotmat(np.asarray(pose6[3:6], dtype=np.float64)),
    )


# ==============================================================================
# 幾何ヤコビアン IK (USD の RevoluteJoint から厳密な回転軸を取得)
# ==============================================================================
def extract_revolute_joint_meta(stage, root_prim_prefix: str) -> dict[str, dict]:
    from pxr import UsdPhysics

    axis_map = {
        "X": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "Y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "Z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    meta: dict[str, dict] = {}
    for prim in stage.Traverse():
        path_str = str(prim.GetPath())
        if not path_str.startswith(root_prim_prefix) or not prim.IsA(UsdPhysics.RevoluteJoint):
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
    joint_meta: dict[str, dict],
    body_name_to_id: dict[str, int],
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    ee_body_id: int,
    target_ee_pos_w: np.ndarray,
    target_ee_rot_w: np.ndarray | None = None,
    ee_pos_override_w: np.ndarray | None = None,
    damping: float = 0.08,
    pos_gain: float = 0.70,
    rot_gain: float = 0.35,
    max_dq: float = 0.12,
) -> np.ndarray:
    n_j = len(arm_joint_names)
    ee_pos = ee_pos_override_w if ee_pos_override_w is not None else body_pos_w[ee_body_id]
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
    err_norm = float(np.linalg.norm(pos_err))
    if err_norm > 0.08:
        pos_err = pos_err * (0.08 / err_norm)

    if target_ee_rot_w is not None:
        R_err = target_ee_rot_w @ ee_rot.T
        rot_err = rotmat_to_rotvec(R_err) * rot_gain
        J = np.vstack([J_pos, J_rot])
        err = np.concatenate([pos_err, rot_err])
        lam2 = (damping ** 2) * np.eye(6, dtype=np.float64)
    else:
        J = J_pos
        err = pos_err
        lam2 = (damping ** 2) * np.eye(3, dtype=np.float64)

    dq = J.T @ np.linalg.solve(J @ J.T + lam2, err)
    return np.clip(dq, -max_dq, max_dq)


# ==============================================================================
# CLI 引数・シーン定義
# ==============================================================================
def make_tabletop_positions(table_height: float) -> tuple[np.ndarray, np.ndarray]:
    """机の高さに応じて青い箱の底面中心と赤いボールの初期位置を返す。"""
    box_center = np.array([0.43, 0.16, table_height], dtype=np.float64)
    ball_init = np.array([0.43, -0.14, table_height + 0.04], dtype=np.float64)
    return box_center, ball_init


def is_ball_in_box(ball_pos: np.ndarray, box_center: np.ndarray) -> bool:
    dx = abs(float(ball_pos[0] - box_center[0]))
    dy = abs(float(ball_pos[1] - box_center[1]))
    z = float(ball_pos[2])
    bz = float(box_center[2])
    return dx < 0.095 and dy < 0.095 and bz <= z <= bz + 0.13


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
    parser = argparse.ArgumentParser(description="Moz1 ball-to-box task (2-finger OmniPicker)")
    parser.add_argument("--usd", type=Path, default=default_usd)
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--task", type=str, default="pick up the red ball and put it into the blue box")
    parser.add_argument("--embodiment", type=str, default="Moz1")
    parser.add_argument("--cycles", type=int, default=25)
    parser.add_argument("--chunk-steps", type=int, default=20)
    parser.add_argument("--sim-steps-per-action", type=int, default=3)
    parser.add_argument(
        "--base-yaw-deg",
        type=float,
        default=-90.0,
        help="Yaw alignment (deg) from robot frame (+X forward) to Spirit model frame (default: -90, matching frankarobot/processing.py)",
    )
    parser.add_argument(
        "--action-gain",
        type=float,
        default=1.0,
        help="Optional multiplier on Spirit XYZ deltas (default: 1.0)",
    )
    parser.add_argument(
        "--use-rot-ik",
        action="store_true",
        help="Also constrain wrist orientation in IK (default: position-only IK so elbow bends freely)",
    )
    parser.add_argument("--save-cam-dir", type=Path, default=Path("outputs/ball_box_cams"))
    parser.add_argument(
        "--table-height",
        type=float,
        default=0.84,
        help="Table top height in meters (default: 0.84, raised so Moz1 arms reach comfortably)",
    )
    parser.add_argument(
        "--arm",
        choices=("auto", "left", "right"),
        default="auto",
        help="Which arm to use in --demo-pick-place (default: auto = closest arm to ball)",
    )
    parser.add_argument(
        "--invert-gripper",
        action="store_true",
        help="Invert gripper open/close direction if fingers move opposite",
    )
    parser.add_argument(
        "--demo-pick-place",
        action="store_true",
        help="Run a scripted IK pick-and-place demo (ball -> blue box) without Spirit server",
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
    if not args.demo_pick_place:
        print(f"🔌 Spirit サーバーに接続中: {args.server}/health")
        meta = http_get_json(f"{args.server}/health")
        image_sizes = meta["image_sizes"]
        print(f"✅ サーバー接続OK! state_dim={meta['state_dim']}, delta_space={meta.get('delta_space')}")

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

    def _box_wall(prim_path: str, size: tuple[float, float, float], pos: tuple[float, float, float]):
        return RigidObjectCfg(
            prim_path=prim_path,
            spawn=sim_utils.CuboidCfg(
                size=size,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=5.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.42, 0.85)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        )

    table_h = float(args.table_height)
    box_center, ball_init = make_tabletop_positions(table_h)
    bx, by, bz = float(box_center[0]), float(box_center[1]), float(box_center[2])
    bw, bh, bt = 0.22, 0.09, 0.014  # 箱の幅 22cm, 壁高さ 9cm, 壁厚 1.4cm

    @configclass
    class Moz1UsdFileCfg(sim_utils.UsdFileCfg):
        func = _spawn_moz1_usd

    @configclass
    class Moz1BallBoxSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(
            prim_path="/World/Light",
            spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.95, 0.95)),
        )
        key_light = AssetBaseCfg(
            prim_path="/World/KeyLight",
            spawn=sim_utils.DistantLightCfg(intensity=800.0, color=(1.0, 0.98, 0.95), angle=10.0),
        )

        # Moz1 本体 (2本指 OmniPicker 付き)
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

        # 机（天板高さ z = table_h、少し手前に寄せて腕が届きやすくする）
        table = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            spawn=sim_utils.CuboidCfg(
                size=(0.65, 1.10, table_h),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=50.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.74, 0.62, 0.46)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.66, 0.0, table_h * 0.5)),
        )

        # 赤いボール（直径 7cm、掴みやすいサイズ）
        ball = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/RedBall",
            spawn=sim_utils.SphereCfg(
                radius=0.035,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=0.08),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.90, 0.14, 0.14)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(v) for v in ball_init)),
        )

        # 青い箱（底板 + 4枚の壁）
        box_bottom = _box_wall("{ENV_REGEX_NS}/BlueBoxBottom", (bw, bw, bt), (bx, by, bz + bt * 0.5))
        box_wall_px = _box_wall("{ENV_REGEX_NS}/BlueBoxWallPX", (bt, bw, bh), (bx + (bw - bt) * 0.5, by, bz + bh * 0.5))
        box_wall_nx = _box_wall("{ENV_REGEX_NS}/BlueBoxWallNX", (bt, bw, bh), (bx - (bw - bt) * 0.5, by, bz + bh * 0.5))
        box_wall_py = _box_wall("{ENV_REGEX_NS}/BlueBoxWallPY", (bw, bt, bh), (bx, by + (bw - bt) * 0.5, bz + bh * 0.5))
        box_wall_ny = _box_wall("{ENV_REGEX_NS}/BlueBoxWallNY", (bw, bt, bh), (bx, by - (bw - bt) * 0.5, bz + bh * 0.5))

        # 頭部視点カメラ（机・ボール・青い箱・両手をしっかり見下ろす）
        head_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/HeadViewCamera",
            spawn=PinholeCameraCfg(focal_length=12.0, horizontal_aperture=20.955),
            offset=CameraCfg.OffsetCfg(pos=(0.12, 0.0, 1.50), rot=(0.0, 0.4226, 0.0, 0.9063), convention="world"),
            data_types=["rgb"],
            width=320,
            height=240,
            update_period=0.0,
            update_latest_camera_pose=True,
            renderer_cfg=_renderer_cfg(),
            background_color=(0.25, 0.25, 0.28),
        )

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
                njmax=700,
                nconmax=600,
                use_mujoco_contacts=False,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            num_substeps=2,
            debug_mode=False,
        ),
        default_visualizer_cfg=VisualizerCfg(eye=(1.75, 1.25, 1.50), lookat=(0.45, 0.0, 0.80)),
    )

    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        scene = InteractiveScene(Moz1BallBoxSceneCfg(num_envs=1, env_spacing=3.0))
        sim.reset()
        scene.reset()

        robot = scene["robot"]
        ball = scene["ball"]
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

        # グリッパー関節を自動検出 (OmniPicker の gripper_joint 等)
        all_grip_ids = [
            i for i, n in enumerate(joint_names)
            if any(k in n.lower() for k in ("gripper_joint", "grip", "finger", "picker"))
        ]
        left_grip_ids = [i for i in all_grip_ids if "left" in joint_names[i].lower()]
        right_grip_ids = [i for i in all_grip_ids if "right" in joint_names[i].lower()]
        # もし左右プレフィックスが付かない場合は前半を左・後半を右として割り当て
        if not left_grip_ids and not right_grip_ids and len(all_grip_ids) >= 2:
            mid = len(all_grip_ids) // 2
            left_grip_ids = all_grip_ids[:mid]
            right_grip_ids = all_grip_ids[mid:]

        # 各関節のリミットを取得してグリッパー全開/全閉の値を自動決定
        limits = _to_torch(robot.data.joint_pos_limits)[0].detach().cpu().numpy()

        def set_gripper(q_tensor, grip_ids: list[int], openness: float) -> None:
            """openness: 1.0=全開, 0.0=全閉"""
            alpha = float(np.clip(openness, 0.0, 1.0))
            if args.invert_gripper:
                alpha = 1.0 - alpha
            for gid in grip_ids:
                lo, hi = float(limits[gid, 0]), float(limits[gid, 1])
                if not (math.isfinite(lo) and math.isfinite(hi)) or abs(hi - lo) < 1e-4:
                    lo, hi = 0.0, 1.0
                q_tensor[0, gid] = lo + alpha * (hi - lo)

        left_ee_id = body_name_to_id.get("left07", 0)
        right_ee_id = body_name_to_id.get("right07", 0)
        torso_id = body_name_to_id.get("waist03", body_name_to_id.get("body06", 0))

        # 指先リンク (narrow3_Link / wide3_Link) があれば、その中点を「ボールを挟む点」として使う
        def find_fingertip_pair(side_ee_id: int, body_pos_arr: np.ndarray) -> list[int]:
            candidates = [
                i for i, n in enumerate(body_names)
                if any(k in n.lower() for k in ("narrow3", "wide3", "narrow4", "wide4"))
            ]
            if not candidates:
                return []
            ee_p = body_pos_arr[side_ee_id]
            # この手首に 30cm 以内にある指先リンクだけ抽出
            near = [i for i in candidates if float(np.linalg.norm(body_pos_arr[i] - ee_p)) < 0.30]
            return near

        joint_meta = extract_revolute_joint_meta(sim.stage, "/World/envs/env_0/MOZ1")
        print(
            f"🦾 初期化完了: left_arm={len(left_arm_ids)}軸, right_arm={len(right_arm_ids)}軸, "
            f"left_grip={[joint_names[i] for i in left_grip_ids]}, "
            f"right_grip={[joint_names[i] for i in right_grip_ids]}"
        )

        # 頭部カメラを机（ボールと箱の中央）へ向ける
        try:
            eyes = torch.tensor([[0.12, 0.0, 1.50]], device=sim.device, dtype=torch.float32)
            targets = torch.tensor([[0.45, 0.0, table_h + 0.04]], device=sim.device, dtype=torch.float32)
            head_cam.set_world_poses_from_view(eyes, targets)
        except Exception as exc:
            print(f"⚠️ set_world_poses_from_view スキップ: {exc}")

        q_target = _to_torch(robot.data.joint_pos).clone()
        if "head_joint2" in joint_name_to_id:
            q_target[0, joint_name_to_id["head_joint2"]] = 0.45
        set_gripper(q_target, left_grip_ids, 1.0)
        set_gripper(q_target, right_grip_ids, 1.0)

        for _ in range(25):
            robot.set_joint_position_target(q_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

        # 左右手首・指先・ボールの現在座標を表示（左右の確認用）
        init_bpos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
        init_ball = _to_torch(ball.data.root_pos_w)[0].detach().cpu().numpy()
        left_tip_ids = find_fingertip_pair(left_ee_id, init_bpos)
        right_tip_ids = find_fingertip_pair(right_ee_id, init_bpos)

        def get_grasp_point_w(body_pos_arr: np.ndarray, ee_id: int, tip_ids: list[int]) -> np.ndarray:
            if tip_ids:
                return np.mean(body_pos_arr[tip_ids], axis=0)
            # 指先リンクが見つからない場合は手首から 12cm 下を仮の把持点とする
            return body_pos_arr[ee_id] + np.array([0.0, 0.0, -0.12], dtype=np.float64)

        print(f"📍 left07 位置 : {np.round(init_bpos[left_ee_id], 3)} (tip_links={len(left_tip_ids)})")
        print(f"📍 right07 位置: {np.round(init_bpos[right_ee_id], 3)} (tip_links={len(right_tip_ids)})")
        print(f"📍 ボール 位置 : {np.round(init_ball, 3)} / 青い箱: {np.round(box_center, 3)} (机高さ={table_h:.2f}m)")

        # ======================================================================
        # モード A: IK 自動デモ（赤いボール → 掴む → 持ち上げる → 青い箱へ落とす）
        # ======================================================================
        if args.demo_pick_place:
            dist_l0 = float(np.linalg.norm(init_bpos[left_ee_id] - init_ball))
            dist_r0 = float(np.linalg.norm(init_bpos[right_ee_id] - init_ball))
            if args.arm == "auto":
                use_left = dist_l0 < dist_r0
            else:
                use_left = args.arm == "left"

            active_label = "左手 (left)" if use_left else "右手 (right)"
            active_arm_names = left_arm_names if use_left else right_arm_names
            active_arm_ids = left_arm_ids if use_left else right_arm_ids
            active_grip_ids = left_grip_ids if use_left else right_grip_ids
            active_ee_id = left_ee_id if use_left else right_ee_id
            active_tip_ids = left_tip_ids if use_left else right_tip_ids

            print(
                f"🎯 [IK 自動デモ] {active_label} で赤いボールを掴んで青い箱へ運びます "
                f"(初期距離: 左={dist_l0 * 100:.1f}cm, 右={dist_r0 * 100:.1f}cm)"
            )
            _camera_rgb_to_png_b64(head_cam, args.save_cam_dir / "head_start.png")
            print(f"📸 頭部カメラ映像を保存しました: {args.save_cam_dir / 'head_start.png'}")

            # (フェーズ名, ステップ数, 把持点(指先中点)の目標位置, グリッパー開度 1=開/0=閉)
            phases = [
                ("1. ボールの上へ接近", 100, lambda b: b + np.array([0.0, 0.0, 0.14]), 1.0),
                ("2. ボールの中心まで下降", 90, lambda b: b + np.array([0.0, 0.0, 0.005]), 1.0),
                ("3. ボールを把持 (閉じる)", 60, lambda b: b + np.array([0.0, 0.0, 0.005]), 0.0),
                ("4. ボールを持ち上げ", 90, lambda b: ball_init + np.array([0.0, 0.0, 0.20]), 0.0),
                ("5. 青い箱の真上へ運搬", 120, lambda b: box_center + np.array([0.0, 0.0, 0.20]), 0.0),
                ("6. 箱の中へ解放 (開く)", 80, lambda b: box_center + np.array([0.0, 0.0, 0.15]), 1.0),
            ]

            for phase_name, n_steps, goal_fn, grip_open in phases:
                print(f"  ▶️ {phase_name} ({n_steps} steps)", flush=True)
                for _ in range(n_steps):
                    if not sim.is_running():
                        return 0
                    cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
                    cur_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
                    cur_q = _to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()
                    b_pos_now = _to_torch(ball.data.root_pos_w)[0].detach().cpu().numpy()

                    grasp_pt = get_grasp_point_w(cur_pos, active_ee_id, active_tip_ids)
                    goal_pos = goal_fn(b_pos_now)
                    dq = solve_arm_dls_ik_step(
                        arm_joint_names=active_arm_names,
                        joint_meta=joint_meta,
                        body_name_to_id=body_name_to_id,
                        body_pos_w=cur_pos,
                        body_quat_w=cur_quat,
                        ee_body_id=active_ee_id,
                        ee_pos_override_w=grasp_pt,
                        target_ee_pos_w=goal_pos,
                        target_ee_rot_w=None,
                    )
                    for col, jid in enumerate(active_arm_ids):
                        q_target[0, jid] = float(cur_q[jid] + dq[col])
                    set_gripper(q_target, active_grip_ids, grip_open)

                    robot.set_joint_position_target(q_target)
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(sim.get_physics_dt())

                b_end = _to_torch(ball.data.root_pos_w)[0].detach().cpu().numpy()
                cur_end = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
                g_end = get_grasp_point_w(cur_end, active_ee_id, active_tip_ids)
                print(
                    f"     {active_label}指先→ボール={np.linalg.norm(b_end - g_end) * 100:.1f}cm, "
                    f"ボール→箱={np.linalg.norm(b_end[:2] - box_center[:2]) * 100:.1f}cm",
                    flush=True,
                )

            final_ball = _to_torch(ball.data.root_pos_w)[0].detach().cpu().numpy()
            if is_ball_in_box(final_ball, box_center):
                print("🎉 タスク成功！赤いボールが青い箱に入りました！")
            else:
                print(f"ℹ️ デモ終了（最終ボール位置: {np.round(final_ball, 3)} / 箱中心: {np.round(box_center, 3)}）")
            return 0

        # ======================================================================
        # モード B: Spirit v1.8 (VLA) 連携モード
        # ======================================================================
        assert meta is not None
        delta_space = meta.get("delta_space", "rotary")
        gripper_scale = float(meta.get("gripper_scale", 0.12))

        # ロボット座標 (+X 前方) <-> Spirit モデル座標 (Rz(base_yaw_deg)) の変換行列
        yaw_rad = math.radians(float(args.base_yaw_deg))
        c_y, s_y = math.cos(yaw_rad), math.sin(yaw_rad)
        R_robot_to_spirit = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_spirit_to_robot = R_robot_to_spirit.T
        T_r2s = make_transform(np.zeros(3), R_robot_to_spirit)

        # スタート前に両手を机の上（ホーム構え）へ移動
        print("🙌 両手を机の上のホーム構えに移動中...")
        left_ready = np.array([0.38, 0.22, table_h + 0.16], dtype=np.float64)
        right_ready = np.array([0.38, -0.22, table_h + 0.16], dtype=np.float64)
        for _ in range(70):
            if not sim.is_running():
                return 0
            cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            cur_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
            cur_q = _to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()
            dq_l = solve_arm_dls_ik_step(
                arm_joint_names=left_arm_names,
                joint_meta=joint_meta,
                body_name_to_id=body_name_to_id,
                body_pos_w=cur_pos,
                body_quat_w=cur_quat,
                ee_body_id=left_ee_id,
                ee_pos_override_w=get_grasp_point_w(cur_pos, left_ee_id, left_tip_ids),
                target_ee_pos_w=left_ready,
            )
            dq_r = solve_arm_dls_ik_step(
                arm_joint_names=right_arm_names,
                joint_meta=joint_meta,
                body_name_to_id=body_name_to_id,
                body_pos_w=cur_pos,
                body_quat_w=cur_quat,
                ee_body_id=right_ee_id,
                ee_pos_override_w=get_grasp_point_w(cur_pos, right_ee_id, right_tip_ids),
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
            f"▶️ Spirit v1.8 連携開始 ({args.cycles} サイクル, delta_space={delta_space}, "
            f"base_yaw={args.base_yaw_deg}°, rot_ik={args.use_rot_ik}, task='{args.task}')"
        )
        for cycle in range(args.cycles):
            if not sim.is_running():
                break

            save_h = (args.save_cam_dir / f"head_cycle{cycle:02d}.png") if cycle == 0 else None
            save_l = (args.save_cam_dir / f"left_cycle{cycle:02d}.png") if cycle == 0 else None
            save_r = (args.save_cam_dir / f"right_cycle{cycle:02d}.png") if cycle == 0 else None
            head_b64 = _camera_rgb_to_png_b64(head_cam, save_h)
            left_b64 = _camera_rgb_to_png_b64(left_cam, save_l)
            right_b64 = _camera_rgb_to_png_b64(right_cam, save_r)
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

            b_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            b_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
            root_pos = _to_torch(robot.data.root_pos_w)[0].detach().cpu().numpy()
            root_quat = _to_torch(robot.data.root_quat_w)[0].detach().cpu().numpy()

            T_base = make_transform(root_pos, quat_xyzw_to_rotmat(root_quat))
            T_torso = make_transform(b_pos[torso_id], quat_xyzw_to_rotmat(b_quat[torso_id]))
            T_left = make_transform(
                get_grasp_point_w(b_pos, left_ee_id, left_tip_ids),
                quat_xyzw_to_rotmat(b_quat[left_ee_id]),
            )
            T_right = make_transform(
                get_grasp_point_w(b_pos, right_ee_id, right_tip_ids),
                quat_xyzw_to_rotmat(b_quat[right_ee_id]),
            )

            # ロボット座標 → Spirit モデル座標 (Rz(base_yaw_deg)) へ変換して state を渡す
            state_vec = np.zeros(int(meta["state_dim"]), dtype=np.float32)
            state_vec[0:6] = transform_to_pose6(T_r2s @ invert_transform(T_torso) @ T_left)
            state_vec[6] = gripper_scale
            state_vec[7:13] = transform_to_pose6(T_r2s @ invert_transform(T_torso) @ T_right)
            state_vec[13] = gripper_scale
            state_vec[14:20] = transform_to_pose6(T_r2s @ invert_transform(T_base) @ T_torso)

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

            # 基準姿勢（サイクル開始時の指先位置）
            left_ref_pos = T_left[:3, 3].copy()
            right_ref_pos = T_right[:3, 3].copy()
            left_ref_rot = T_left[:3, :3].copy()
            right_ref_rot = T_right[:3, :3].copy()
            R_torso = T_torso[:3, :3]

            # AI がこのチャンクで出そうとしている最大移動量とグリッパー指令をログ表示
            end_act = actions[n_exec - 1]
            d_left_robot = (R_spirit_to_robot @ end_act[0:3]) * float(args.action_gain)
            d_right_robot = (R_spirit_to_robot @ end_act[7:10]) * float(args.action_gain)

            for t in range(n_exec):
                if not sim.is_running():
                    break
                act = actions[t]
                d_l_w = R_torso @ (R_spirit_to_robot @ act[0:3]) * float(args.action_gain)
                d_r_w = R_torso @ (R_spirit_to_robot @ act[7:10]) * float(args.action_gain)
                left_goal_pos = left_ref_pos + d_l_w
                right_goal_pos = right_ref_pos + d_r_w

                if args.use_rot_ik:
                    left_goal_rot = R_torso @ R_spirit_to_robot @ rotvec_to_rotmat(act[3:6]) @ R_robot_to_spirit @ R_torso.T @ left_ref_rot
                    right_goal_rot = R_torso @ R_spirit_to_robot @ rotvec_to_rotmat(act[10:13]) @ R_robot_to_spirit @ R_torso.T @ right_ref_rot
                else:
                    left_goal_rot = None
                    right_goal_rot = None

                # Spirit のグリッパー値 (0.0=閉 〜 0.12=全開) を 0..1 に正規化
                left_open = float(np.clip(act[6] / max(gripper_scale, 1e-4), 0.0, 1.0))
                right_open = float(np.clip(act[13] / max(gripper_scale, 1e-4), 0.0, 1.0))

                for _ in range(args.sim_steps_per_action):
                    if not sim.is_running():
                        break
                    cur_pos = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
                    cur_quat = _to_torch(robot.data.body_quat_w)[0].detach().cpu().numpy()
                    cur_q = _to_torch(robot.data.joint_pos)[0].detach().cpu().numpy()

                    dq_l = solve_arm_dls_ik_step(
                        arm_joint_names=left_arm_names,
                        joint_meta=joint_meta,
                        body_name_to_id=body_name_to_id,
                        body_pos_w=cur_pos,
                        body_quat_w=cur_quat,
                        ee_body_id=left_ee_id,
                        ee_pos_override_w=get_grasp_point_w(cur_pos, left_ee_id, left_tip_ids),
                        target_ee_pos_w=left_goal_pos,
                        target_ee_rot_w=left_goal_rot,
                    )
                    dq_r = solve_arm_dls_ik_step(
                        arm_joint_names=right_arm_names,
                        joint_meta=joint_meta,
                        body_name_to_id=body_name_to_id,
                        body_pos_w=cur_pos,
                        body_quat_w=cur_quat,
                        ee_body_id=right_ee_id,
                        ee_pos_override_w=get_grasp_point_w(cur_pos, right_ee_id, right_tip_ids),
                        target_ee_pos_w=right_goal_pos,
                        target_ee_rot_w=right_goal_rot,
                    )
                    for col, jid in enumerate(left_arm_ids):
                        q_target[0, jid] = float(cur_q[jid] + dq_l[col])
                    for col, jid in enumerate(right_arm_ids):
                        q_target[0, jid] = float(cur_q[jid] + dq_r[col])

                    set_gripper(q_target, left_grip_ids, left_open)
                    set_gripper(q_target, right_grip_ids, right_open)

                    robot.set_joint_position_target(q_target)
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(sim.get_physics_dt())

            b_now = _to_torch(ball.data.root_pos_w)[0].detach().cpu().numpy()
            cur_end = _to_torch(robot.data.body_pos_w)[0].detach().cpu().numpy()
            r_now = get_grasp_point_w(cur_end, right_ee_id, right_tip_ids)
            l_now = get_grasp_point_w(cur_end, left_ee_id, left_tip_ids)
            in_box = is_ball_in_box(b_now, box_center)
            print(
                f"  [Cycle {cycle + 1:02d}/{args.cycles}] {res['latency_ms']}ms | "
                f"AI指示(cm): L={np.round(d_left_robot * 100, 1)} g={end_act[6]:.3f}, "
                f"R={np.round(d_right_robot * 100, 1)} g={end_act[13]:.3f} | "
                f"ボール距離: L={np.linalg.norm(b_now - l_now) * 100:.1f}cm, R={np.linalg.norm(b_now - r_now) * 100:.1f}cm"
                + (" 🎉 箱に入った！" if in_box else ""),
                flush=True,
            )
            if in_box:
                print("🎉 タスク成功！Spirit v1.8 が赤いボールを青い箱に入れました！")
                break

        print("✅ ボール→箱タスク 完了！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
