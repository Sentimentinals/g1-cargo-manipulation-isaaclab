"""Headless PPO training entry point for G1 crate grasp-and-lift."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab-3.0-beta2"
DEFAULT_UNITREE_ROOT = PROJECT_ROOT.parent / "unitree_sim_isaaclab"


def _sanitize_windows_dll_search_path() -> None:
    """Remove PATH entries that Windows cannot register as DLL directories."""
    if os.name != "nt":
        return
    accessible_entries = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry or "githubdesktop\\bin" in entry.lower():
            continue
        try:
            handle = os.add_dll_directory(entry)
        except OSError:
            continue
        else:
            handle.close()
            accessible_entries.append(entry)
    os.environ["PATH"] = os.pathsep.join(accessible_entries)


def _major_version(version_file: Path) -> int | None:
    if not version_file.is_file():
        return None
    text = version_file.read_text(encoding="utf-8", errors="ignore").strip()
    first_component = text.split(".", maxsplit=1)[0]
    return int(first_component) if first_component.isdigit() else None


parser = argparse.ArgumentParser(description="Train G1 Inspire grasp-and-lift with PPO.")
parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ISAACLAB_ROOT)
parser.add_argument("--unitree-root", type=Path, default=DEFAULT_UNITREE_ROOT)
parser.add_argument("--num-envs", type=int, default=512)
parser.add_argument("--max-iterations", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--resume-checkpoint", type=Path, default=None)
parser.add_argument(
    "--lift-target-height",
    type=float,
    default=None,
    help="Override the IK can lift distance in meters (for example 0.25 for chest height).",
)
parser.add_argument(
    "--curriculum-stage",
    choices=("easy", "medium", "full"),
    default="full",
    help="Can mass, friction, and reset-pose curriculum. Only affects can tasks.",
)

# Only AppLauncher may be imported before SimulationApp starts. The Unitree
# asset module imports USD/pxr transitively and therefore must be loaded later.
_sanitize_windows_dll_search_path()
sys.path.insert(0, str(DEFAULT_ISAACLAB_ROOT / "source" / "isaaclab"))

from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

isaaclab_root = args.isaaclab_root.resolve()
isaaclab_major = _major_version(isaaclab_root / "VERSION")
isaacsim_major = _major_version(isaaclab_root / "_isaac_sim" / "VERSION")
if isaacsim_major is not None and isaacsim_major >= 6 and (isaaclab_major is None or isaaclab_major < 3):
    raise RuntimeError(
        "Incompatible training stack: this Isaac Lab checkout cannot use Isaac Sim 6. "
        "Run this task with Isaac Sim 5.1 + Isaac Lab 2.3.x, or use an Isaac Lab release "
        "that explicitly supports Isaac Sim 6."
    )

source_root = PROJECT_ROOT / "source"
unitree_root = args.unitree_root.resolve()
isaaclab_source_roots = [
    path for path in (args.isaaclab_root.resolve() / "source").iterdir() if path.is_dir()
]
for path in (source_root, unitree_root, *isaaclab_source_roots):
    if not path.is_dir():
        raise FileNotFoundError(f"Required source directory does not exist: {path}")
    sys.path.insert(0, str(path))

os.environ["PROJECT_ROOT"] = str(unitree_root)
os.environ.setdefault("WARP_CACHE_PATH", str(PROJECT_ROOT.parent / ".cache" / "warp"))

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

try:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    from g1_cargo_manipulation import CAN_IK_TASK_ID, CAN_TASK_ID, TASK_ID
    from g1_cargo_manipulation.env_cfg import (
        G1CanGraspEnvCfg,
        G1CanGraspIkEnvCfg,
        G1CrateGraspLiftEnvCfg,
        apply_can_curriculum_stage,
        apply_can_lift_target,
    )
    from g1_cargo_manipulation.ppo_cfg import (
        G1CanGraspIkPPORunnerCfg,
        G1CanGraspPPORunnerCfg,
        G1CrateLiftPPORunnerCfg,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    task_id = args.task or TASK_ID
    if task_id == CAN_TASK_ID:
        env_cfg = G1CanGraspEnvCfg()
        agent_cfg = G1CanGraspPPORunnerCfg()
    elif task_id == CAN_IK_TASK_ID:
        env_cfg = G1CanGraspIkEnvCfg()
        agent_cfg = G1CanGraspIkPPORunnerCfg()
    elif task_id == TASK_ID:
        env_cfg = G1CrateGraspLiftEnvCfg()
        agent_cfg = G1CrateLiftPPORunnerCfg()
    else:
        raise ValueError(f"Unsupported task '{task_id}'. Expected '{TASK_ID}', '{CAN_TASK_ID}', or '{CAN_IK_TASK_ID}'.")

    if task_id in (CAN_TASK_ID, CAN_IK_TASK_ID):
        apply_can_curriculum_stage(env_cfg, args.curriculum_stage)
        agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_{args.curriculum_stage}"
    if args.lift_target_height is not None:
        if task_id != CAN_IK_TASK_ID:
            raise ValueError("--lift-target-height is only supported by the IK can task.")
        apply_can_lift_target(env_cfg, args.lift_target_height)
        target_cm = round(100.0 * args.lift_target_height)
        agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_lift_{target_cm}cm"
    if task_id in (CAN_TASK_ID, CAN_IK_TASK_ID):
        agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_tray"

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device

    agent_cfg.max_iterations = args.max_iterations
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    log_dir = (
        PROJECT_ROOT
        / "logs"
        / "rsl_rl"
        / agent_cfg.experiment_name
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Task: {task_id}")
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}")
    print(f"[INFO] Visualizer: {args.visualizer}")
    if task_id in (CAN_TASK_ID, CAN_IK_TASK_ID):
        print(f"[INFO] Curriculum stage: {args.curriculum_stage}")
    if args.lift_target_height is not None:
        print(f"[INFO] Lift target: {args.lift_target_height:.3f} m")
    print(f"[INFO] Log directory: {log_dir}")
    if args.resume_checkpoint is not None:
        print(f"[INFO] Resume checkpoint: {args.resume_checkpoint.resolve()}")

    env = gym.make(task_id, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=str(log_dir), device=agent_cfg.device)
    if args.resume_checkpoint is not None:
        runner.load(str(args.resume_checkpoint.resolve()))
    # The can task contains a deterministic 1.5 s arm-to-pregrasp phase.
    # Starting at random episode lengths truncates that phase and trains on
    # invalid partial sequences, so every rollout starts from a complete task.
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=False)
    env.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
