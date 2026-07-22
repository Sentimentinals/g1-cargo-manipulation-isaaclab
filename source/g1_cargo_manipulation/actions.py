"""Action terms that match the physical Inspire RH56 hand interface."""

from __future__ import annotations

from dataclasses import MISSING
from typing import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


def _torch(value) -> torch.Tensor:
    return value.torch if hasattr(value, "torch") else value


class InspireHandAction(ActionTerm):
    """Map six normalized motor commands to the coupled RH56 finger joints."""

    cfg: "InspireHandActionCfg"
    _asset: Articulation

    def __init__(self, cfg: "InspireHandActionCfg", env) -> None:
        super().__init__(cfg, env)

        if len(cfg.joint_groups) != 6:
            raise ValueError(f"InspireHandAction requires six motor groups, got {len(cfg.joint_groups)}.")
        if not 0.0 < cfg.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {cfg.alpha}.")
        if cfg.max_delta <= 0.0:
            raise ValueError(f"max_delta must be positive, got {cfg.max_delta}.")

        self._joint_ids: list[int] = []
        self._motor_index: list[int] = []
        resolved_names: list[str] = []
        for motor_index, joint_group in enumerate(cfg.joint_groups):
            for joint_name in joint_group:
                joint_ids, joint_names = self._asset.find_joints([joint_name], preserve_order=True)
                if len(joint_ids) != 1:
                    raise ValueError(f"Expected one joint for '{joint_name}', found {joint_names}.")
                self._joint_ids.append(joint_ids[0])
                self._motor_index.append(motor_index)
                resolved_names.extend(joint_names)

        self._motor_index_tensor = torch.tensor(self._motor_index, dtype=torch.long, device=self.device)
        self._raw_actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._processed_actions = _torch(self._asset.data.joint_pos)[:, self._joint_ids].clone()
        self._previous_targets = self._processed_actions.clone()

        limits = _torch(self._asset.data.soft_joint_pos_limits)[:, self._joint_ids]
        self._lower_limits = limits[..., 0]
        self._upper_limits = limits[..., 1]
        print(f"[INFO] Inspire six-motor action mapped to joints: {resolved_names}")

    @property
    def action_dim(self) -> int:
        return 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions

        # PPO actions are centered on zero.  Keep a small open pre-shape at
        # zero and use the positive half of the policy range to close the
        # fingers.  The previous direct [0, 1] clamp made half of the initial
        # Gaussian exploration identically open, which prevented contact.
        motor_targets = torch.clamp(
            self.cfg.open_target + self.cfg.action_scale * actions,
            min=0.0,
            max=1.0,
        )
        coupled_targets = motor_targets[:, self._motor_index_tensor]
        desired = self._lower_limits + coupled_targets * (self._upper_limits - self._lower_limits)

        filtered = self.cfg.alpha * desired + (1.0 - self.cfg.alpha) * self._previous_targets
        delta = torch.clamp(
            filtered - self._previous_targets,
            min=-self.cfg.max_delta,
            max=self.cfg.max_delta,
        )
        self._processed_actions = torch.clamp(
            self._previous_targets + delta,
            min=self._lower_limits,
            max=self._upper_limits,
        )
        self._previous_targets[:] = self._processed_actions

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(
            target=self._processed_actions,
            joint_ids=self._joint_ids,
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        current = _torch(self._asset.data.joint_pos)[env_ids][:, self._joint_ids]
        self._processed_actions[env_ids] = current
        self._previous_targets[env_ids] = current


@configclass
class InspireHandActionCfg(ActionTermCfg):
    """Configuration for six-motor Inspire hand position control."""

    class_type: type[ActionTerm] = InspireHandAction
    joint_groups: list[list[str]] = MISSING
    alpha: float = 0.45
    max_delta: float = 0.12
    open_target: float = 0.12
    action_scale: float = 0.88
