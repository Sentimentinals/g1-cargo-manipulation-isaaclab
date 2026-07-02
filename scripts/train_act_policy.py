"""Train an ACT-style imitation policy from G1 teleoperation HDF5 demos."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "datasets"
DEFAULT_LOG_ROOT = PROJECT_ROOT / "logs" / "act" / "g1_crate_grasp"


class ActChunkPolicy(nn.Module):
    """Small action-chunking Transformer conditioned on one policy observation."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        chunk_size: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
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


class Hdf5ActDataset(Dataset):
    def __init__(self, files: list[Path], chunk_size: int):
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("h5py is required. Install it in the Isaac Sim Python env.") from exc

        self._h5py = h5py
        self.chunk_size = chunk_size
        self.obs_parts: list[torch.Tensor] = []
        self.action_parts: list[torch.Tensor] = []
        self.index: list[tuple[int, int]] = []

        for path in files:
            with h5py.File(path, "r") as demo:
                if "policy_obs" not in demo or "action" not in demo:
                    raise ValueError(
                        f"{path} is missing 'policy_obs' or 'action'. Re-record demos with updated "
                        "scripts/teleop_hand_and_arm.py."
                    )
                obs = torch.as_tensor(demo["policy_obs"][:], dtype=torch.float32)
                actions = torch.as_tensor(demo["action"][:], dtype=torch.float32)
                if obs.ndim != 2 or actions.ndim != 2:
                    raise ValueError(f"{path} has invalid dataset shapes: obs={obs.shape}, action={actions.shape}")
                if obs.shape[0] != actions.shape[0]:
                    raise ValueError(f"{path} frame count mismatch: obs={obs.shape[0]}, action={actions.shape[0]}")
                if obs.shape[0] < chunk_size:
                    print(f"[WARN] Skipping short demo {path} ({obs.shape[0]} frames < chunk {chunk_size})")
                    continue
                part_id = len(self.obs_parts)
                self.obs_parts.append(obs)
                self.action_parts.append(actions)
                self.index.extend((part_id, t) for t in range(obs.shape[0] - chunk_size + 1))

        if not self.index:
            raise ValueError(f"No usable demo windows found. Need at least {chunk_size} frames per demo.")

        self.obs_dim = self.obs_parts[0].shape[1]
        self.action_dim = self.action_parts[0].shape[1]
        for obs, actions in zip(self.obs_parts, self.action_parts):
            if obs.shape[1] != self.obs_dim or actions.shape[1] != self.action_dim:
                raise ValueError("All demos must have the same policy_obs/action dimensions.")

        all_obs = torch.cat(self.obs_parts, dim=0)
        all_actions = torch.cat(self.action_parts, dim=0)
        self.obs_mean = all_obs.mean(dim=0)
        self.obs_std = all_obs.std(dim=0).clamp_min(1.0e-6)
        self.action_mean = all_actions.mean(dim=0)
        self.action_std = all_actions.std(dim=0).clamp_min(1.0e-6)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        part_id, start = self.index[item]
        obs = self.obs_parts[part_id][start]
        actions = self.action_parts[part_id][start : start + self.chunk_size]
        return (obs - self.obs_mean) / self.obs_std, (actions - self.action_mean) / self.action_std


def _find_demo_files(dataset_dir: Path, demo_files: list[Path]) -> list[Path]:
    if demo_files:
        files = [path.resolve() for path in demo_files]
    else:
        files = sorted(dataset_dir.glob("*.hdf5")) + sorted(dataset_dir.glob("*.h5"))
    files = [path for path in files if path.is_file()]
    if not files:
        raise FileNotFoundError(f"No .hdf5/.h5 demos found in {dataset_dir}. Record demos first.")
    return files


def main():
    parser = argparse.ArgumentParser(description="Train ACT imitation policy from teleop HDF5 demos.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--demo-file", type=Path, action="append", default=[])
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    files = _find_demo_files(args.dataset_dir, args.demo_file)
    dataset = Hdf5ActDataset(files, chunk_size=args.chunk_size)
    val_len = max(1, int(len(dataset) * args.val_ratio)) if len(dataset) > 1 else 0
    train_len = len(dataset) - val_len
    train_dataset, val_dataset = random_split(
        dataset,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(args.seed),
    ) if val_len else (dataset, None)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False) if val_dataset else None

    model = ActChunkPolicy(
        obs_dim=dataset.obs_dim,
        action_dim=dataset.action_dim,
        chunk_size=args.chunk_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    run_dir = args.log_root / time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    best_val = math.inf
    best_path = run_dir / "act_best.pt"
    last_path = run_dir / "act_last.pt"

    print(f"[INFO] Demos: {len(files)} files, {len(dataset)} windows")
    print(f"[INFO] Obs dim: {dataset.obs_dim}, action dim: {dataset.action_dim}, chunk: {args.chunk_size}")
    print(f"[INFO] Run dir: {run_dir}")

    def save(path: Path, epoch: int, train_loss: float, val_loss: float):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "obs_mean": dataset.obs_mean,
                "obs_std": dataset.obs_std,
                "action_mean": dataset.action_mean,
                "action_std": dataset.action_std,
                "config": vars(args),
                "obs_dim": dataset.obs_dim,
                "action_dim": dataset.action_dim,
                "chunk_size": args.chunk_size,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "num_heads": args.num_heads,
                "demo_files": [str(path) for path in files],
            },
            path,
        )

    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        for obs, target_actions in train_loader:
            obs = obs.to(args.device)
            target_actions = target_actions.to(args.device)
            pred_actions = model(obs)
            loss = torch.mean((pred_actions - target_actions) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * obs.shape[0]
            total_count += obs.shape[0]
        scheduler.step()
        train_loss = total_loss / max(total_count, 1)

        val_loss = train_loss
        if val_loader:
            model.eval()
            val_total = 0.0
            val_count = 0
            with torch.inference_mode():
                for obs, target_actions in val_loader:
                    obs = obs.to(args.device)
                    target_actions = target_actions.to(args.device)
                    pred_actions = model(obs)
                    loss = torch.mean((pred_actions - target_actions) ** 2)
                    val_total += loss.item() * obs.shape[0]
                    val_count += obs.shape[0]
            val_loss = val_total / max(val_count, 1)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            save(best_path, epoch, train_loss, val_loss)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            print(f"[{epoch:04d}] train={train_loss:.6f} val={val_loss:.6f} best={best_val:.6f}")

    save(last_path, args.epochs - 1, history[-1]["train_loss"], history[-1]["val_loss"])
    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[INFO] Best checkpoint: {best_path}")
    print(f"[INFO] Last checkpoint: {last_path}")


if __name__ == "__main__":
    main()
