"""Keyboard teleoperation and demonstration recording for the G1 Inspire hand.

This script keeps the arm action neutral and drives the 24 Inspire RH56DFQ finger
joints directly. It is the first data-collection step for hand-only imitation
learning.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import weakref
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab-3.0-beta2"
DEFAULT_UNITREE_ROOT = PROJECT_ROOT.parent / "unitree_sim_isaaclab"

parser = argparse.ArgumentParser(description="Teleoperate G1 Inspire fingers and optionally record demos.")
parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ISAACLAB_ROOT)
parser.add_argument("--unitree-root", type=Path, default=DEFAULT_UNITREE_ROOT)
parser.add_argument("--record-file", type=Path, default=None, help="Optional HDF5 demo output path.")
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--step-size", type=float, default=0.08, help="Increment for per-key finger commands.")
parser.add_argument("--seed", type=int, default=42)

sys.path.insert(0, str(DEFAULT_ISAACLAB_ROOT / "source" / "isaaclab"))

from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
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


def _torch(value):
    return value.torch if hasattr(value, "torch") else value


class Hdf5DemoRecorder:
    """Append-only HDF5 recorder for hand teleoperation frames."""

    def __init__(self, path: Path, hand_joint_names: list[str]):
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required for --record-file. Install h5py in the Isaac Sim Python env.") from exc

        self._h5py = h5py
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = h5py.File(self.path, "w")
        self.file.attrs["format"] = "g1_inspire_hand_teleop_v1"
        self.file.attrs["action_layout"] = "14 arm actions followed by 24 Inspire finger actions"
        self.file.create_dataset("hand_joint_names", data=np.asarray(hand_joint_names, dtype="S"))
        self.count = 0
        self.datasets: dict[str, h5py.Dataset] = {}

    def _append(self, name: str, value: np.ndarray):
        value = np.asarray(value, dtype=np.float32)
        if name not in self.datasets:
            self.datasets[name] = self.file.create_dataset(
                name,
                shape=(0, *value.shape),
                maxshape=(None, *value.shape),
                chunks=(1, *value.shape),
                dtype=np.float32,
            )
        dataset = self.datasets[name]
        dataset.resize(self.count + 1, axis=0)
        dataset[self.count] = value

    def write(
        self,
        *,
        sim_time: float,
        policy_obs: np.ndarray,
        action: np.ndarray,
        hand_pos: np.ndarray,
        hand_vel: np.ndarray,
        object_pose: np.ndarray,
    ):
        self._append("time", np.asarray([sim_time], dtype=np.float32))
        self._append("policy_obs", policy_obs)
        self._append("action", action)
        self._append("hand_joint_pos", hand_pos)
        self._append("hand_joint_vel", hand_vel)
        self._append("object_pose_w", object_pose)
        self.count += 1

    def close(self):
        self.file.attrs["num_frames"] = self.count
        self.file.flush()
        self.file.close()


class InspireHandKeyboard:
    """Keyboard state for 24 normalized Inspire finger actions."""

    # Relative order inside the 24-dim hand action term, as resolved by Isaac Lab.
    GROUP_IDS = {
        "index": [0, 5, 10, 15],
        "middle": [1, 6, 11, 16],
        "ring": [3, 8, 13, 18],
        "pinky": [2, 7, 12, 17],
        "thumb": [4, 9, 14, 19, 20, 21, 22, 23],
    }

    def __init__(self, step_size: float):
        import carb
        import omni
        import omni.appwindow

        self._carb = carb
        self.step_size = step_size
        self.hand_command = np.zeros(24, dtype=np.float32)
        self.reset_requested = False
        self.quit_requested = False
        self.recording_enabled = True

        app_window = omni.appwindow.get_default_app_window()
        if app_window is None:
            raise RuntimeError("Keyboard teleop needs a Kit window. Run without --headless.")
        self._input = carb.input.acquire_input_interface()
        self._keyboard = app_window.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            lambda event, *args, obj=weakref.proxy(self): obj._on_keyboard_event(event, *args),
        )

    def __del__(self):
        if hasattr(self, "_input") and getattr(self, "_keyboard_sub", None) is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._keyboard_sub)
            self._keyboard_sub = None

    def help_text(self) -> str:
        return (
            "G1 Inspire hand teleop keys:\n"
            "  O/C : open/close all fingers\n"
            "  U/J : increment/decrement all fingers\n"
            "  I/K : index close/open\n"
            "  M/N : middle close/open\n"
            "  E/D : ring close/open\n"
            "  P/L : pinky close/open\n"
            "  T/G : thumb close/open\n"
            "  R   : reset env and open hand\n"
            "  B   : toggle recording on/off\n"
            "  ESC : quit"
        )

    def consume_reset(self) -> bool:
        requested = self.reset_requested
        self.reset_requested = False
        return requested

    def action_tensor(self, device: str):
        import torch

        action = torch.zeros((1, 38), dtype=torch.float32, device=device)
        action[:, 14:] = torch.tensor(self.hand_command, dtype=torch.float32, device=device)
        return action

    def _set_all(self, value: float):
        self.hand_command[:] = np.clip(value, 0.0, 1.0)

    def _offset_all(self, amount: float):
        self.hand_command[:] = np.clip(self.hand_command + amount, 0.0, 1.0)

    def _offset_group(self, group: str, amount: float):
        ids = self.GROUP_IDS[group]
        self.hand_command[ids] = np.clip(self.hand_command[ids] + amount, 0.0, 1.0)

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type != self._carb.input.KeyboardEventType.KEY_PRESS:
            return True

        key = event.input.name.upper()
        if key == "O":
            self._set_all(0.0)
        elif key == "C":
            self._set_all(1.0)
        elif key == "U":
            self._offset_all(self.step_size)
        elif key == "J":
            self._offset_all(-self.step_size)
        elif key == "I":
            self._offset_group("index", self.step_size)
        elif key == "K":
            self._offset_group("index", -self.step_size)
        elif key == "M":
            self._offset_group("middle", self.step_size)
        elif key == "N":
            self._offset_group("middle", -self.step_size)
        elif key == "E":
            self._offset_group("ring", self.step_size)
        elif key == "D":
            self._offset_group("ring", -self.step_size)
        elif key == "P":
            self._offset_group("pinky", self.step_size)
        elif key == "L":
            self._offset_group("pinky", -self.step_size)
        elif key == "T":
            self._offset_group("thumb", self.step_size)
        elif key == "G":
            self._offset_group("thumb", -self.step_size)
        elif key == "R":
            self._set_all(0.0)
            self.reset_requested = True
        elif key == "B":
            self.recording_enabled = not self.recording_enabled
            print(f"[INFO] Recording {'enabled' if self.recording_enabled else 'paused'}")
        elif key in {"ESCAPE", "ESC"}:
            self.quit_requested = True
        return True


try:
    import gymnasium as gym
    import torch

    from g1_cargo_manipulation import TASK_ID
    from g1_cargo_manipulation.env_cfg import G1CrateGraspLiftEnvCfg, HAND_JOINTS

    if "kit" not in args.visualizer:
        raise RuntimeError("Keyboard teleop needs the Kit viewport. Run with '--viz kit' and do not use '--headless'.")
    if args.num_envs != 1:
        raise ValueError("Keyboard hand teleop records exactly one environment. Use --num-envs 1.")

    env_cfg = G1CrateGraspLiftEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.terminations.time_out = None

    env = gym.make(TASK_ID, cfg=env_cfg).unwrapped
    obs, _ = env.reset()

    robot = env.scene["robot"]
    object_ = env.scene["object"]
    hand_joint_ids, hand_joint_names = robot.find_joints(HAND_JOINTS, preserve_order=True)

    keyboard = InspireHandKeyboard(args.step_size)
    print(keyboard.help_text())

    recorder = Hdf5DemoRecorder(args.record_file, hand_joint_names) if args.record_file else None
    if recorder is not None:
        print(f"[INFO] Recording hand teleop demo to: {recorder.path}")

    while simulation_app.is_running() and not keyboard.quit_requested:
        with torch.inference_mode():
            if keyboard.consume_reset():
                obs, _ = env.reset()

            action = keyboard.action_tensor(env.device)
            obs, _, _, _, _ = env.step(action)

            if recorder is not None and keyboard.recording_enabled:
                policy_obs = obs["policy"][0].detach().cpu().numpy()
                hand_pos = _torch(robot.data.joint_pos)[0, hand_joint_ids].detach().cpu().numpy()
                hand_vel = _torch(robot.data.joint_vel)[0, hand_joint_ids].detach().cpu().numpy()
                object_pos = _torch(object_.data.root_pos_w)[0].detach().cpu().numpy()
                object_quat = _torch(object_.data.root_quat_w)[0].detach().cpu().numpy()
                recorder.write(
                    sim_time=time.time(),
                    policy_obs=policy_obs,
                    action=action[0].detach().cpu().numpy(),
                    hand_pos=hand_pos,
                    hand_vel=hand_vel,
                    object_pose=np.concatenate([object_pos, object_quat]),
                )

    if recorder is not None:
        recorder.close()
        print(f"[INFO] Wrote {recorder.count} frames to: {recorder.path}")
    env.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
