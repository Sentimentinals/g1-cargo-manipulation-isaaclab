"""Run a trained ACT imitation policy in the G1 crate grasp environment."""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import torch
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_ROOT = PROJECT_ROOT.parent / "IsaacLab-3.0-beta2"
DEFAULT_UNITREE_ROOT = PROJECT_ROOT.parent / "unitree_sim_isaaclab"
DEFAULT_LOG_ROOT = PROJECT_ROOT / "logs" / "act" / "g1_crate_grasp"


class ActChunkPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.query_embed = nn.Parameter(torch.randn(chunk_size, hidden_dim) * 0.02)
        self.step_embed = nn.Parameter(torch.randn(chunk_size, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.action_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        context = self.obs_encoder(obs).unsqueeze(1)
        tokens = context + self.query_embed.unsqueeze(0) + self.step_embed.unsqueeze(0)
        return self.action_head(self.transformer(tokens))


def _latest_checkpoint(log_root: Path) -> Path:
    runs = sorted((path for path in log_root.glob("*") if path.is_dir()), key=lambda path: path.stat().st_mtime)
    for run in reversed(runs):
        checkpoint = run / "act_best.pt"
        if checkpoint.is_file():
            return checkpoint
    raise FileNotFoundError(f"No act_best.pt checkpoint found under: {log_root}")


parser = argparse.ArgumentParser(description="Play a trained ACT G1 Inspire manipulation policy.")
parser.add_argument("--isaaclab-root", type=Path, default=DEFAULT_ISAACLAB_ROOT)
parser.add_argument("--unitree-root", type=Path, default=DEFAULT_UNITREE_ROOT)
parser.add_argument("--checkpoint", type=Path, default=None)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=3000)
parser.add_argument("--replan-every", type=int, default=4)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--real-time", action="store_true")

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

    from g1_cargo_manipulation import TASK_ID
    from g1_cargo_manipulation.env_cfg import G1CrateGraspLiftEnvCfg

    checkpoint = args.checkpoint.resolve() if args.checkpoint else _latest_checkpoint(DEFAULT_LOG_ROOT)
    payload = torch.load(checkpoint, map_location=args.device, weights_only=False)
    model = ActChunkPolicy(
        obs_dim=int(payload["obs_dim"]),
        action_dim=int(payload["action_dim"]),
        chunk_size=int(payload["chunk_size"]),
        hidden_dim=int(payload["hidden_dim"]),
        num_layers=int(payload["num_layers"]),
        num_heads=int(payload["num_heads"]),
    ).to(args.device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    obs_mean = payload["obs_mean"].to(args.device)
    obs_std = payload["obs_std"].to(args.device)
    action_mean = payload["action_mean"].to(args.device)
    action_std = payload["action_std"].to(args.device)

    env_cfg = G1CrateGraspLiftEnvCfg()
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    env_cfg.terminations.time_out = None
    env = gym.make(TASK_ID, cfg=env_cfg).unwrapped

    print(f"[INFO] Task: {TASK_ID}")
    print(f"[INFO] Checkpoint: {checkpoint}")
    print(f"[INFO] Chunk size: {payload['chunk_size']}, replan every: {args.replan_every}")

    obs, _ = env.reset()
    dt = env.step_dt
    step_count = 0
    chunk_actions: torch.Tensor | None = None
    chunk_index = 0

    while simulation_app.is_running() and (args.steps == 0 or step_count < args.steps):
        start_time = time.time()
        with torch.inference_mode():
            if chunk_actions is None or chunk_index >= min(args.replan_every, chunk_actions.shape[1]):
                policy_obs = obs["policy"].to(args.device)
                if policy_obs.shape[-1] != obs_mean.shape[0]:
                    raise RuntimeError(
                        f"Obs dim mismatch. Env obs={policy_obs.shape[-1]}, checkpoint obs={obs_mean.shape[0]}. "
                        "Re-record demos and retrain ACT with the current env."
                    )
                normalized_obs = (policy_obs - obs_mean) / obs_std
                normalized_actions = model(normalized_obs)
                chunk_actions = normalized_actions * action_std.view(1, 1, -1) + action_mean.view(1, 1, -1)
                chunk_actions = torch.clamp(chunk_actions, -1.0, 1.0)
                chunk_index = 0
            action = chunk_actions[:, chunk_index, :]
            obs, _, terminated, truncated, _ = env.step(action)
            if torch.any(terminated | truncated):
                obs, _ = env.reset()
                chunk_actions = None
                chunk_index = 0
            else:
                chunk_index += 1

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
