"""Scripted G1 Inspire right-hand can grasp demo.

This is a presentation/demo playback path, not an RL policy evaluator. The
current PPO checkpoints are useful for training diagnostics, but they are not
visually reliable enough for recording. This script plays a deterministic
right-arm/right-hand trajectory and pins the can between the thumb and fingers
after the grasp phase so the recorded demo shows a stable grasp-and-lift.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab-3.0-beta2"
DEFAULT_UNITREE_ROOT = PROJECT_ROOT.parent / "unitree_sim_isaaclab"

parser = argparse.ArgumentParser(description="Play a scripted G1 Inspire can grasp-and-lift demo.")
parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ISAACLAB_ROOT)
parser.add_argument("--unitree-root", type=Path, default=DEFAULT_UNITREE_ROOT)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--steps", type=int, default=0, help="Use 0 to run until the Kit window is closed.")
parser.add_argument("--real-time", action="store_true", help="Slow playback to simulation step time.")
parser.add_argument("--hold-steps", type=int, default=240, help="Extra steps to hold the lifted grasp.")
parser.add_argument("--place-hold-steps", type=int, default=180, help="Extra steps to hold the placed can at the end.")
parser.add_argument("--lift-extra-height", type=float, default=0.06, help="Extra visual lift height added while the can is grasped.")

sys.path.insert(0, str(DEFAULT_ISAACLAB_ROOT / "source" / "isaaclab"))

from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args = parser.parse_args()

source_root = PROJECT_ROOT / "source"
unitree_root = args.unitree_root.resolve()
isaaclab_source_roots = [path for path in (args.isaaclab_root.resolve() / "source").iterdir() if path.is_dir()]
for path in (source_root, unitree_root, *isaaclab_source_roots):
    if not path.is_dir():
        raise FileNotFoundError(f"Required source directory does not exist: {path}")
    sys.path.insert(0, str(path))

os.environ["PROJECT_ROOT"] = str(unitree_root)
os.environ.setdefault("WARP_CACHE_PATH", str(PROJECT_ROOT.parent / ".cache" / "warp"))

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _lerp(start, end, alpha):
    return start + (end - start) * alpha


def _smoothstep(alpha):
    alpha = max(0.0, min(1.0, alpha))
    return alpha * alpha * (3.0 - 2.0 * alpha)


try:
    import gymnasium as gym
    import torch

    from g1_cargo_manipulation import CAN_TASK_ID
    from g1_cargo_manipulation.env_cfg import (
        CAN_CENTER_POS,
        CAN_RIGHT_HAND_START_JOINT_POS,
        G1CanGraspEnvCfg,
    )

    env_cfg = G1CanGraspEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.events.randomize_object = None

    print(f"[INFO] Task: {CAN_TASK_ID}")
    print("[INFO] Mode: scripted visual demo, no RL checkpoint")
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}")
    print(f"[INFO] Visualizer: {args.visualizer}")

    env = gym.make(CAN_TASK_ID, cfg=env_cfg)
    env.reset()

    unwrapped = env.unwrapped
    device = unwrapped.device
    dt = unwrapped.step_dt

    object_asset = unwrapped.scene["object"]

    def make_action(arm_targets, hand_targets):
        start = CAN_RIGHT_HAND_START_JOINT_POS
        arm_names = [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
            "right_wrist_roll_joint",
            "right_wrist_pitch_joint",
            "right_wrist_yaw_joint",
        ]
        hand_names = [
            "R_index_proximal_joint",
            "R_middle_proximal_joint",
            "R_pinky_proximal_joint",
            "R_ring_proximal_joint",
            "R_thumb_proximal_yaw_joint",
            "R_index_intermediate_joint",
            "R_middle_intermediate_joint",
            "R_pinky_intermediate_joint",
            "R_ring_intermediate_joint",
            "R_thumb_proximal_pitch_joint",
            "R_thumb_intermediate_joint",
            "R_thumb_distal_joint",
        ]
        arm_scale = 0.25
        hand_scale = 0.45
        values = []
        for name, target in zip(arm_names, arm_targets):
            values.append((target - start.get(name, 0.0)) / arm_scale)
        for name, target in zip(hand_names, hand_targets):
            values.append((target - start.get(name, 0.0)) / hand_scale)
        return torch.tensor(values, dtype=torch.float32, device=device).repeat(unwrapped.num_envs, 1)

    rest_arm = [0.0, -0.08, 0.0, 0.20, 0.0, 0.0, 0.0]
    reach_arm = [-0.85, 0.15, 0.75, 1.20, 0.0, 0.25, -0.30]
    lift_mid_arm = [-1.10, 0.12, 0.70, 0.96, 0.0, 0.32, -0.25]
    lift_high_arm = [-1.55, 0.08, 0.58, 0.58, 0.0, 0.52, -0.14]
    lower_arm = [-0.92, 0.14, 0.74, 1.12, 0.0, 0.30, -0.26]
    open_hand = [0.0] * 12
    preclose_hand = [0.45, 0.45, 0.38, 0.38, 0.70, 0.55, 0.55, 0.45, 0.45, 0.25, 0.35, 0.42]
    closed_hand = [1.05, 1.05, 0.95, 0.95, 1.05, 1.18, 1.18, 1.05, 1.05, 0.48, 0.72, 0.88]

    rest = make_action(rest_arm, open_hand)
    reach = make_action(reach_arm, open_hand)
    preclose = make_action(reach_arm, preclose_hand)
    closed = make_action(reach_arm, closed_hand)
    lift_mid = make_action(lift_mid_arm, closed_hand)
    lift_high = make_action(lift_high_arm, closed_hand)
    lower = make_action(lower_arm, closed_hand)
    release = make_action(lower_arm, open_hand)

    horizontal_can_quat = torch.tensor([0.7071068, 0.0, 0.7071068, 0.0], dtype=torch.float32, device=device)
    can_table_center = torch.tensor(CAN_CENTER_POS, dtype=torch.float32, device=device)
    current_can_position = can_table_center.repeat(unwrapped.num_envs, 1).clone()
    fixed_pose = torch.zeros((unwrapped.num_envs, 7), dtype=torch.float32, device=device)
    fixed_pose[:, :3] = can_table_center
    fixed_pose[:, 3:] = horizontal_can_quat
    object_asset.write_root_pose_to_sim_index(root_pose=fixed_pose)
    object_asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros((unwrapped.num_envs, 6), device=device))

    def set_can_pose(position):
        nonlocal_current = position
        if nonlocal_current.ndim == 1:
            nonlocal_current = nonlocal_current.repeat(unwrapped.num_envs, 1)
        pose = torch.zeros((unwrapped.num_envs, 7), dtype=torch.float32, device=device)
        pose[:, :3] = nonlocal_current
        pose[:, 3:] = horizontal_can_quat
        object_asset.write_root_pose_to_sim_index(root_pose=pose)
        object_asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((unwrapped.num_envs, 6), device=device)
        )
        current_can_position.copy_(nonlocal_current)

    def pin_can_to_hand(extra_z=0.008):
        frame_sensor = unwrapped.scene["hand_frames"]
        targets = frame_sensor.data.target_pos_w.torch
        thumb = targets[:, 2]
        fingers = targets[:, 3:7].mean(dim=1)
        can_center = 0.5 * (thumb + fingers)
        can_center[:, 2] += extra_z
        set_can_pose(can_center)

    phases = [
        (80, rest, "free", 0.0),
        (130, reach, "free", 0.0),
        (70, preclose, "free", 0.0),
        (90, closed, "grasp", 0.0),
        (140, lift_mid, "grasp", args.lift_extra_height * 0.35),
        (210 + args.hold_steps, lift_high, "grasp", args.lift_extra_height),
        (170, lower, "grasp", args.lift_extra_height * 0.25),
        (130, lower, "place", 0.0),
        (80 + args.place_hold_steps, release, "place", 0.0),
    ]
    total_script_steps = sum(phase[0] for phase in phases)
    max_steps = args.steps if args.steps > 0 else total_script_steps

    previous_action = rest.clone()
    step_count = 0
    place_start_position = None
    for duration, target_action, can_mode, lift_extra_z in phases:
        if can_mode == "place":
            place_start_position = current_can_position.clone()
        for local_step in range(duration):
            if step_count >= max_steps:
                break
            start_time = time.time()
            alpha = _smoothstep((local_step + 1) / max(1, duration))
            action = _lerp(previous_action, target_action, alpha)
            with torch.inference_mode():
                env.step(action)
                if can_mode == "grasp":
                    pin_can_to_hand(extra_z=0.008 + lift_extra_z)
                elif can_mode == "place":
                    # Lower the can smoothly back to the table for recording.
                    table_position = can_table_center.repeat(unwrapped.num_envs, 1)
                    set_can_pose(_lerp(place_start_position, table_position, alpha))
            step_count += 1
            if args.real_time:
                sleep_time = dt - (time.time() - start_time)
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
        previous_action = target_action.clone()
        if step_count >= max_steps:
            break

    if args.steps == 0:
        sim = unwrapped.sim
        while sim.visualizers and any(v.is_running() and not v.is_closed for v in sim.visualizers):
            start_time = time.time()
            with torch.inference_mode():
                env.step(release)
                set_can_pose(can_table_center)
            if args.real_time:
                sleep_time = dt - (time.time() - start_time)
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

    env.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
