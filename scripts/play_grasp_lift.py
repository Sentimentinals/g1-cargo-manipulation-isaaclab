"""Replay a trained G1 crate grasp-and-lift policy."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab-3.0-beta2"
DEFAULT_UNITREE_ROOT = PROJECT_ROOT.parent / "unitree_sim_isaaclab"


def _latest_checkpoint(log_root: Path) -> Path:
    runs = sorted((path for path in log_root.glob("*") if path.is_dir()), key=lambda path: path.stat().st_mtime)
    for run in reversed(runs):
        checkpoints = sorted(run.glob("model_*.pt"), key=lambda path: path.stat().st_mtime)
        if checkpoints:
            return checkpoints[-1]
    raise FileNotFoundError(f"No model_*.pt checkpoint found under: {log_root}")


parser = argparse.ArgumentParser(description="Play a trained G1 Inspire grasp-and-lift policy.")
parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ISAACLAB_ROOT)
parser.add_argument("--unitree-root", type=Path, default=DEFAULT_UNITREE_ROOT)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=3000, help="Number of policy steps to play. Use 0 to run until Ctrl+C.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--real-time", action="store_true", help="Slow playback to simulation step time.")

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

try:
    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    from g1_cargo_manipulation import CAN_IK_TASK_ID, CAN_TASK_ID, TASK_ID
    from g1_cargo_manipulation.env_cfg import G1CanGraspEnvCfg, G1CanGraspIkEnvCfg, G1CrateGraspLiftEnvCfg
    from g1_cargo_manipulation.ppo_cfg import (
        G1CanGraspIkPPORunnerCfg,
        G1CanGraspPPORunnerCfg,
        G1CrateLiftPPORunnerCfg,
    )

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

    default_log_root = PROJECT_ROOT / "logs" / "rsl_rl" / agent_cfg.experiment_name
    checkpoint = args.checkpoint.resolve() if args.checkpoint else _latest_checkpoint(default_log_root)

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device

    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    print(f"[INFO] Task: {task_id}")
    print(f"[INFO] Checkpoint: {checkpoint}")
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}")
    print(f"[INFO] Visualizer: {args.visualizer}")

    env = gym.make(task_id, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations()
    dt = env.unwrapped.step_dt
    step_count = 0
    while args.steps == 0 or step_count < args.steps:
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy, "reset"):
                policy.reset(dones)
        step_count += 1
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
