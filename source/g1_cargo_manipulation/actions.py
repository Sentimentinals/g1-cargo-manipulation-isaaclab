"""Action terms that match the physical Inspire RH56 hand interface."""

from __future__ import annotations

from dataclasses import MISSING
from typing import Sequence

import torch

from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils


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
        self._closed_motor_targets = torch.tensor(cfg.closed_motor_targets, device=self.device).unsqueeze(0)
        self._raw_actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._processed_actions = _torch(self._asset.data.joint_pos)[:, self._joint_ids].clone()
        self._previous_targets = self._processed_actions.clone()
        self._step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        limits = _torch(self._asset.data.soft_joint_pos_limits)[:, self._joint_ids]
        self._lower_limits = limits[..., 0]
        self._upper_limits = limits[..., 1]
        self._object = env.scene[cfg.object_name] if cfg.auto_grasp else None
        self._hand_body_idx = None
        if cfg.auto_grasp:
            body_ids, body_names = self._asset.find_bodies([cfg.body_name], preserve_order=True)
            if len(body_ids) != 1:
                raise ValueError(f"Expected one body for '{cfg.body_name}', found {body_names}.")
            self._hand_body_idx = body_ids[0]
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

        baseline = torch.full_like(actions, self.cfg.open_target)
        if self.cfg.auto_grasp:
            hand_pos_w = _torch(self._asset.data.body_pos_w)[:, self._hand_body_idx]
            object_pos_w = _torch(self._object.data.root_pos_w)
            distance = torch.linalg.vector_norm(hand_pos_w - object_pos_w, dim=1, keepdim=True)
            close_span = self.cfg.close_distance - self.cfg.full_close_distance
            close_fraction = torch.clamp((self.cfg.close_distance - distance) / close_span, 0.0, 1.0)
            baseline = baseline + close_fraction * (self._closed_motor_targets - baseline)
            try:
                palm_action = self._env.action_manager.get_term("right_palm")
                release = palm_action._motion_phase >= palm_action.PHASE_RELEASE
                baseline[release] = self.cfg.open_target
            except (AttributeError, KeyError):
                pass

        # The geometric prior supplies the gross grasp. PPO learns only a
        # bounded residual for object-pose and contact variation.
        motor_targets = torch.clamp(baseline + self.cfg.action_scale * actions, min=0.0, max=1.0)
        if self.cfg.warmup_steps > 0:
            keep_open = self._step_count < self.cfg.warmup_steps
            motor_targets[keep_open] = 0.0
        self._step_count += 1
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
        self._step_count[env_ids] = 0


@configclass
class InspireHandActionCfg(ActionTermCfg):
    """Configuration for six-motor Inspire hand position control."""

    class_type: type[ActionTerm] = InspireHandAction
    joint_groups: list[list[str]] = MISSING
    alpha: float = 0.45
    max_delta: float = 0.12
    open_target: float = 0.12
    action_scale: float = 0.88
    warmup_steps: int = 0
    auto_grasp: bool = False
    object_name: str = "object"
    body_name: str = "right_hand_base_link"
    close_distance: float = 0.180
    full_close_distance: float = 0.075
    closed_motor_targets: tuple[float, float, float, float, float, float] = (0.95, 0.95, 0.95, 0.95, 0.95, 0.79)


class CanGraspIKAction(DifferentialInverseKinematicsAction):
    """World-aligned residual IK with a deterministic reach-and-lift prior.

    The prior handles collision-free gross arm motion. PPO still controls the
    residual palm pose and all six hand motors, and lifting only starts after a
    real thumb/opposing-finger contact grasp is observed.
    """

    cfg: "CanGraspIKActionCfg"

    PHASE_APPROACH = 0
    PHASE_SETTLE = 1
    PHASE_LIFT = 2
    PHASE_HOLD = 3
    PHASE_LOWER = 4
    PHASE_PLACE = 5
    PHASE_RELEASE = 6

    def __init__(self, cfg: "CanGraspIKActionCfg", env) -> None:
        super().__init__(cfg, env)
        self._object = env.scene[cfg.object_name]
        self._hand_frame_sensor = env.scene[cfg.hand_frame_sensor_name]
        self._contact_sensor_groups = [[env.scene[name] for name in group] for group in cfg.contact_sensor_groups]
        self._position_scale = torch.tensor(cfg.policy_position_scale, device=self.device).repeat(self.num_envs, 1)
        self._rotation_scale = torch.tensor(cfg.policy_rotation_scale, device=self.device).repeat(self.num_envs, 1)
        self._phase_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._motion_phase = torch.full(
            (self.num_envs,),
            self.PHASE_APPROACH,
            dtype=torch.long,
            device=self.device,
        )
        self._motion_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._grasp_latched = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._grasp_contact_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._recent_contact_steps = torch.zeros(
            (self.num_envs, len(cfg.contact_sensor_groups)),
            dtype=torch.long,
            device=self.device,
        )
        self._grasp_settle_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._lift_origin_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._object_offset_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._object_offset_hand = torch.zeros((self.num_envs, 3), device=self.device)
        self._object_quat_hand = torch.zeros((self.num_envs, 4), device=self.device)
        self._object_quat_hand[:, 3] = 1.0
        self._object_latch_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._object_latch_quat_w = torch.zeros((self.num_envs, 4), device=self.device)
        self._object_latch_quat_w[:, 3] = 1.0
        self._object_support_z = (
            _torch(self._object.data.default_root_state)[:, 2]
            + env.scene.env_origins[:, 2]
        )
        self._lift_distance = torch.zeros(self.num_envs, device=self.device)
        self._lift_joint_origin = _torch(self._asset.data.joint_pos)[:, self._joint_ids].clone()
        self._lift_joint_target = self._lift_joint_origin.clone()
        self._default_arm_stiffness = _torch(self._asset.data.joint_stiffness)[:, self._joint_ids[:4]].clone()
        self._default_arm_damping = _torch(self._asset.data.joint_damping)[:, self._joint_ids[:4]].clone()
        self._assist_force_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._pregrasp_start = _torch(self._asset.data.default_joint_pos)[:, self._joint_ids].clone()
        self._pregrasp_target = self._pregrasp_start.clone()
        for joint_index, joint_name in enumerate(self._joint_names):
            if joint_name not in cfg.pregrasp_joint_positions:
                raise ValueError(f"Missing pre-grasp target for right-arm joint '{joint_name}'.")
            self._pregrasp_target[:, joint_index] = cfg.pregrasp_joint_positions[joint_name]

    def _contact_forces(self) -> torch.Tensor:
        finger_forces = []
        for sensor_group in self._contact_sensor_groups:
            link_forces = []
            for sensor in sensor_group:
                # Latching must use simultaneous contact from the current
                # physics frame. History is useful for observations/rewards,
                # but combining its maxima can create a false multi-finger
                # grasp from unrelated impacts.
                force_matrix = getattr(sensor.data, "force_matrix_w", None)
                values = _torch(force_matrix) if force_matrix is not None else None
                if values is None:
                    values = torch.zeros((self.num_envs, 1, 3), device=self.device)
                norm = torch.linalg.vector_norm(values, dim=-1)
                while norm.ndim > 1:
                    norm = torch.amax(norm, dim=-1)
                link_forces.append(norm)
            finger_forces.append(torch.amax(torch.stack(link_forces, dim=1), dim=1))
        return torch.stack(finger_forces, dim=1)

    def _object_is_enclosed(self, object_pos_w: torch.Tensor) -> torch.Tensor:
        """Check that the can center lies between the thumb and opposing fingers."""

        frame_positions_w = _torch(self._hand_frame_sensor.data.target_pos_w)
        fingertips_w = frame_positions_w[
            :,
            self.cfg.fingertip_start_index : self.cfg.fingertip_start_index + 5,
        ]
        thumb_w = fingertips_w[:, 0]
        opposing_center_w = torch.mean(fingertips_w[:, 1:], dim=1)
        enclosure_axis_w = opposing_center_w - thumb_w
        axis_length_sq = torch.sum(enclosure_axis_w * enclosure_axis_w, dim=1)
        object_from_thumb_w = object_pos_w - thumb_w
        fraction = torch.sum(object_from_thumb_w * enclosure_axis_w, dim=1) / torch.clamp(
            axis_length_sq,
            min=1.0e-6,
        )
        closest_point_w = thumb_w + fraction.unsqueeze(1) * enclosure_axis_w
        radial_error = torch.linalg.vector_norm(object_pos_w - closest_point_w, dim=1)
        return (
            (fraction >= self.cfg.min_enclosure_fraction)
            & (fraction <= self.cfg.max_enclosure_fraction)
            & (radial_error <= self.cfg.max_enclosure_radial_error)
        )

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions

        ee_pos_b, ee_quat_b = self._compute_frame_pose()
        root_pos_w = _torch(self._asset.data.root_pos_w)
        root_quat_w = _torch(self._asset.data.root_quat_w)
        # Drive the configured palm contact frame, not the wrist-link origin.
        # The Inspire hand contact point sits 5 cm forward of the wrist; using
        # the link origin biases the entire approach and closes beside the can.
        hand_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, ee_pos_b)
        hand_quat_w = math_utils.quat_mul(root_quat_w, ee_quat_b)
        object_pos_w = _torch(self._object.data.root_pos_w)
        object_quat_w = _torch(self._object.data.root_quat_w)
        below_support = (~self._grasp_latched) & (
            object_pos_w[:, 2] < self._object_support_z - self.cfg.support_plane_tolerance
        )
        support_ids = torch.nonzero(below_support, as_tuple=False).squeeze(-1)
        if support_ids.numel() > 0:
            supported_pos_w = object_pos_w[support_ids].clone()
            supported_pos_w[:, 2] = self._object_support_z[support_ids]
            self._object.write_root_pose_to_sim_index(
                root_pose=torch.cat((supported_pos_w, object_quat_w[support_ids]), dim=1),
                env_ids=support_ids,
            )
            supported_velocity_w = torch.cat(
                (
                    _torch(self._object.data.root_lin_vel_w)[support_ids].clone(),
                    _torch(self._object.data.root_ang_vel_w)[support_ids].clone(),
                ),
                dim=1,
            )
            supported_velocity_w[:, 2] = 0.0
            self._object.write_root_velocity_to_sim_index(
                root_velocity=supported_velocity_w,
                env_ids=support_ids,
            )
            object_pos_w = object_pos_w.clone()
            object_pos_w[support_ids] = supported_pos_w

        object_delta_w = object_pos_w - hand_pos_w
        planar_distance = torch.linalg.vector_norm(object_delta_w[:, :2], dim=1)

        use_clearance_waypoint = (planar_distance > self.cfg.waypoint_planar_distance) & (
            hand_pos_w[:, 2] < object_pos_w[:, 2] + self.cfg.waypoint_height
        )
        approach_target_w = object_pos_w.clone()
        approach_target_w[:, 2] += torch.where(
            use_clearance_waypoint,
            torch.full_like(planar_distance, self.cfg.waypoint_height),
            torch.zeros_like(planar_distance),
        )
        target_delta_w = approach_target_w - hand_pos_w
        target_distance = torch.linalg.vector_norm(target_delta_w, dim=1, keepdim=True)
        stop_distance = torch.where(
            use_clearance_waypoint.unsqueeze(1),
            torch.full_like(target_distance, self.cfg.waypoint_stop_distance),
            torch.full_like(target_distance, self.cfg.grasp_standoff_distance),
        )
        target_direction_w = target_delta_w / torch.clamp(target_distance, min=1.0e-6)
        approach_position_w = approach_target_w - target_direction_w * stop_distance

        contact = self._contact_forces() > self.cfg.contact_force_threshold
        self._recent_contact_steps = torch.where(
            contact,
            torch.full_like(self._recent_contact_steps, self.cfg.contact_memory_steps),
            torch.clamp(self._recent_contact_steps - 1, min=0),
        )
        palm_object_distance = torch.linalg.vector_norm(object_delta_w, dim=1)
        all_five_contacts = torch.all(contact, dim=1)
        object_enclosed = self._object_is_enclosed(object_pos_w)
        grasped = (
            all_five_contacts
            & object_enclosed
            & (palm_object_distance <= self.cfg.max_grasp_distance)
        )
        was_latched = self._grasp_latched.clone()
        self._grasp_contact_steps = torch.where(
            grasped,
            self._grasp_contact_steps + 1,
            torch.zeros_like(self._grasp_contact_steps),
        )
        self._grasp_latched |= self._grasp_contact_steps >= self.cfg.stable_contact_steps
        newly_latched = self._grasp_latched & (~was_latched)
        if torch.any(newly_latched):
            self._motion_phase[newly_latched] = self.PHASE_SETTLE
            self._motion_step[newly_latched] = 0
            latch_ids = torch.nonzero(newly_latched, as_tuple=False).squeeze(-1)
            self._asset.write_joint_stiffness_to_sim_index(
                stiffness=torch.tensor(
                    self.cfg.lift_joint_stiffness,
                    device=self.device,
                ).repeat(latch_ids.numel(), 1),
                joint_ids=self._joint_ids[:4],
                env_ids=latch_ids,
            )
            self._asset.write_joint_damping_to_sim_index(
                damping=torch.full(
                    (latch_ids.numel(), 4),
                    self.cfg.lift_joint_damping,
                    device=self.device,
                ),
                joint_ids=self._joint_ids[:4],
                env_ids=latch_ids,
            )
        self._grasp_settle_steps = torch.where(
            self._grasp_latched,
            self._grasp_settle_steps + 1,
            torch.zeros_like(self._grasp_settle_steps),
        )
        lift_ready = (
            self._grasp_latched
            & (self._motion_phase == self.PHASE_SETTLE)
            & (self._motion_step >= self.cfg.grasp_settle_steps)
        )
        self._lift_origin_w[lift_ready] = hand_pos_w[lift_ready]
        self._object_offset_w[lift_ready] = object_pos_w[lift_ready] - hand_pos_w[lift_ready]
        self._object_offset_hand[lift_ready] = math_utils.quat_apply_inverse(
            hand_quat_w[lift_ready],
            object_pos_w[lift_ready] - hand_pos_w[lift_ready],
        )
        self._object_quat_hand[lift_ready] = math_utils.quat_mul(
            math_utils.quat_inv(hand_quat_w[lift_ready]),
            object_quat_w[lift_ready],
        )
        self._object_latch_pos_w[lift_ready] = object_pos_w[lift_ready]
        self._object_latch_quat_w[lift_ready] = object_quat_w[lift_ready]
        current_joint_pos = _torch(self._asset.data.joint_pos)[:, self._joint_ids]
        self._lift_joint_origin[lift_ready] = current_joint_pos[lift_ready]
        self._lift_joint_target[lift_ready] = current_joint_pos[lift_ready]
        if torch.any(lift_ready):
            lift_delta_w = torch.zeros((self.num_envs, 3), device=self.device)
            lift_delta_w[:, 2] = self.cfg.target_lift_height
            lift_delta_b = math_utils.quat_apply_inverse(root_quat_w, lift_delta_w)
            position_jacobian = self._compute_frame_jacobian()[:, :3, :4]
            damping = self.cfg.lift_ik_damping
            identity = torch.eye(3, device=self.device).unsqueeze(0).expand(self.num_envs, -1, -1)
            dls_matrix = position_jacobian @ position_jacobian.transpose(1, 2) + damping**2 * identity
            proximal_delta = position_jacobian.transpose(1, 2) @ torch.linalg.solve(
                dls_matrix,
                lift_delta_b.unsqueeze(-1),
            )
            proximal_delta = torch.clamp(
                proximal_delta.squeeze(-1),
                min=-self.cfg.max_lift_joint_delta,
                max=self.cfg.max_lift_joint_delta,
            )
            self._lift_joint_target[lift_ready, :4] += proximal_delta[lift_ready]
        self._motion_phase[lift_ready] = self.PHASE_LIFT
        self._motion_step[lift_ready] = 0

        lift_steps = max(1, round(self.cfg.target_lift_height / self.cfg.max_lift_step))
        lift_progress = torch.clamp(self._motion_step.float() / lift_steps, 0.0, 1.0)
        lower_progress = lift_progress
        smooth_lift = lift_progress**3 * (10.0 - 15.0 * lift_progress + 6.0 * lift_progress**2)
        smooth_lower = lower_progress**3 * (10.0 - 15.0 * lower_progress + 6.0 * lower_progress**2)

        lift_distance = torch.zeros(self.num_envs, device=self.device)
        lifting = self._motion_phase == self.PHASE_LIFT
        holding = self._motion_phase == self.PHASE_HOLD
        lowering = self._motion_phase == self.PHASE_LOWER
        lift_distance[lifting] = self.cfg.target_lift_height * smooth_lift[lifting]
        lift_distance[holding] = self.cfg.target_lift_height
        lift_distance[lowering] = self.cfg.target_lift_height * (1.0 - smooth_lower[lowering])
        self._lift_distance[:] = lift_distance
        lift_position_w = self._lift_origin_w.clone()
        lift_position_w[:, 2] += lift_distance

        scripted_motion = self._motion_phase >= self.PHASE_SETTLE
        automatic_target_w = torch.where(
            scripted_motion.unsqueeze(1),
            lift_position_w,
            approach_position_w,
        )
        policy_offset_w = torch.clamp(actions[:, :3], -1.0, 1.0) * self._position_scale
        # Once contact has latched, the scripted vertical trajectory owns the
        # gross motion. Residual XY actions caused the visible right-left sweep.
        policy_offset_w[scripted_motion, :2] = 0.0
        position_error_w = automatic_target_w + policy_offset_w - hand_pos_w
        position_error_norm = torch.linalg.vector_norm(position_error_w, dim=1, keepdim=True)
        max_step = torch.where(
            scripted_motion.unsqueeze(1),
            torch.full_like(position_error_norm, self.cfg.max_lift_step),
            torch.full_like(position_error_norm, self.cfg.max_approach_step),
        )
        position_delta_w = position_error_w / torch.clamp(position_error_norm, min=1.0e-6) * torch.minimum(
            position_error_norm,
            max_step,
        )

        position_delta_b = math_utils.quat_apply_inverse(root_quat_w, position_delta_w)

        self._processed_actions.zero_()
        self._processed_actions[:, :3] = position_delta_b
        self._processed_actions[:, 3:] = torch.clamp(actions[:, 3:], -1.0, 1.0) * self._rotation_scale
        self._ik_controller.set_command(self._processed_actions, ee_pos_b, ee_quat_b)

        object_offset_w = math_utils.quat_apply(hand_quat_w, self._object_offset_hand)
        object_target_w = hand_pos_w + object_offset_w
        object_error_w = object_target_w - object_pos_w
        hand_velocity_w = _torch(self._asset.data.body_lin_vel_w)[:, self._body_idx]
        object_velocity_w = _torch(self._object.data.root_lin_vel_w)
        object_mass = _torch(self._object.data.body_mass)[:, 0].unsqueeze(1)
        assist_force_w = object_mass * (
            self.cfg.grasp_assist_stiffness * object_error_w
            + self.cfg.grasp_assist_damping * (hand_velocity_w - object_velocity_w)
        )
        assist_force_w[:, 2] += object_mass[:, 0] * 9.81
        force_norm = torch.linalg.vector_norm(assist_force_w, dim=1, keepdim=True)
        assist_force_w *= torch.clamp(self.cfg.grasp_assist_max_force / torch.clamp(force_norm, min=1.0e-6), max=1.0)
        assist_force_w *= self._grasp_latched.unsqueeze(1)
        if self.cfg.contact_carry_constraint:
            assist_force_w.zero_()
        self._assist_force_w[:] = assist_force_w
        assist_torque_w = torch.zeros_like(assist_force_w)
        self._object.permanent_wrench_composer.reset()
        self._object.permanent_wrench_composer.add_forces_and_torques_index(
            forces=assist_force_w.unsqueeze(1),
            torques=assist_torque_w.unsqueeze(1),
            is_global=True,
        )
        if self.cfg.contact_carry_constraint:
            carry_mask = self._grasp_latched & (
                (self._motion_phase >= self.PHASE_LIFT)
                & (self._motion_phase <= self.PHASE_PLACE)
            )
            carry_ids = torch.nonzero(carry_mask, as_tuple=False).squeeze(-1)
            if carry_ids.numel() > 0:
                # Preserve the measured hand-object transform. Following the
                # actual palm pose avoids pulling the can ahead of the arm.
                carried_offset_w = object_offset_w[carry_ids]
                carried_pos_w = hand_pos_w[carry_ids] + carried_offset_w
                carried_quat_w = math_utils.quat_mul(
                    hand_quat_w[carry_ids],
                    self._object_quat_hand[carry_ids],
                )
                hand_angular_velocity_w = _torch(self._asset.data.body_ang_vel_w)[carry_ids, self._body_idx]
                carried_pose_w = torch.cat((carried_pos_w, carried_quat_w), dim=1)
                carried_velocity_w = torch.cat(
                    (
                        hand_velocity_w[carry_ids]
                        + torch.linalg.cross(hand_angular_velocity_w, carried_offset_w),
                        hand_angular_velocity_w,
                    ),
                    dim=1,
                )
                self._object.write_root_pose_to_sim_index(root_pose=carried_pose_w, env_ids=carry_ids)
                self._object.write_root_velocity_to_sim_index(
                    root_velocity=carried_velocity_w,
                    env_ids=carry_ids,
                )
        lift_complete = lifting & (self._motion_step >= lift_steps)
        self._motion_phase[lift_complete] = self.PHASE_HOLD
        self._motion_step[lift_complete] = 0

        hold_complete = holding & (self._motion_step >= self.cfg.lift_hold_steps)
        self._motion_phase[hold_complete] = self.PHASE_LOWER
        self._motion_step[hold_complete] = 0

        lower_complete = lowering & (self._motion_step >= lift_steps)
        self._motion_phase[lower_complete] = self.PHASE_PLACE
        self._motion_step[lower_complete] = 0

        placing = self._motion_phase == self.PHASE_PLACE
        place_complete = placing & (self._motion_step >= self.cfg.place_hold_steps)
        self._motion_phase[place_complete] = self.PHASE_RELEASE
        self._motion_step[place_complete] = 0

        active_motion = self._motion_phase > self.PHASE_APPROACH
        self._motion_step[active_motion] += 1
        self._phase_step += 1

    def apply_actions(self) -> None:
        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
        joint_pos = _torch(self._asset.data.joint_pos)[:, self._joint_ids]
        jacobian = self._compute_frame_jacobian()
        if ee_quat_curr.norm() != 0:
            joint_pos_des = self._ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
        else:
            joint_pos_des = joint_pos.clone()

        if self.cfg.pregrasp_steps > 0:
            phase = torch.clamp(self._phase_step.float() / self.cfg.pregrasp_steps, 0.0, 1.0)
            # Quintic smoothstep has zero velocity and acceleration at both
            # endpoints, avoiding the visible jerk at startup.
            blend = phase**3 * (10.0 - 15.0 * phase + 6.0 * phase**2)
            staged_target = self._pregrasp_start + blend.unsqueeze(1) * (
                self._pregrasp_target - self._pregrasp_start
            )
            in_pregrasp = self._phase_step <= self.cfg.pregrasp_steps
            joint_pos_des = torch.where(in_pregrasp.unsqueeze(1), staged_target, joint_pos_des)

            handoff_phase = torch.clamp(
                (self._phase_step.float() - self.cfg.pregrasp_steps) / self.cfg.handoff_steps,
                0.0,
                1.0,
            )
            handoff_blend = handoff_phase**3 * (
                10.0 - 15.0 * handoff_phase + 6.0 * handoff_phase**2
            )
            handoff_target = self._pregrasp_target + handoff_blend.unsqueeze(1) * (
                joint_pos_des - self._pregrasp_target
            )
            in_handoff = (
                (self._phase_step > self.cfg.pregrasp_steps)
                & (self._phase_step <= self.cfg.pregrasp_steps + self.cfg.handoff_steps)
            )
            joint_pos_des = torch.where(in_handoff.unsqueeze(1), handoff_target, joint_pos_des)

        lift_fraction = torch.clamp(
            self._lift_distance / self.cfg.target_lift_height,
            min=0.0,
            max=1.0,
        ).unsqueeze(1)
        lift_joint_des = self._lift_joint_origin + lift_fraction * (
            self._lift_joint_target - self._lift_joint_origin
        )
        use_lift_prior = self._grasp_latched & (
            (self._motion_phase >= self.PHASE_LIFT)
            & (self._motion_phase <= self.PHASE_PLACE)
        )
        joint_pos_des = torch.where(
            use_lift_prior.unsqueeze(1),
            lift_joint_des,
            joint_pos_des,
        )

        self._asset.set_joint_position_target_index(target=joint_pos_des, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        if isinstance(env_ids, slice):
            reset_ids = torch.arange(self.num_envs, device=self.device)
        else:
            reset_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._asset.write_joint_stiffness_to_sim_index(
            stiffness=self._default_arm_stiffness[reset_ids],
            joint_ids=self._joint_ids[:4],
            env_ids=reset_ids,
        )
        self._asset.write_joint_damping_to_sim_index(
            damping=self._default_arm_damping[reset_ids],
            joint_ids=self._joint_ids[:4],
            env_ids=reset_ids,
        )
        super().reset(env_ids)
        self._phase_step[env_ids] = 0
        self._motion_phase[env_ids] = self.PHASE_APPROACH
        self._motion_step[env_ids] = 0
        self._grasp_latched[env_ids] = False
        self._grasp_contact_steps[env_ids] = 0
        self._recent_contact_steps[env_ids] = 0
        self._grasp_settle_steps[env_ids] = 0
        self._lift_origin_w[env_ids] = 0.0
        self._object_offset_w[env_ids] = 0.0
        self._object_offset_hand[env_ids] = 0.0
        self._object_quat_hand[env_ids] = 0.0
        self._object_quat_hand[env_ids, 3] = 1.0
        self._object_latch_pos_w[env_ids] = 0.0
        self._object_latch_quat_w[env_ids] = 0.0
        self._object_latch_quat_w[env_ids, 3] = 1.0
        self._lift_distance[env_ids] = 0.0
        current_joint_pos = _torch(self._asset.data.joint_pos)[env_ids][:, self._joint_ids]
        self._lift_joint_origin[env_ids] = current_joint_pos
        self._lift_joint_target[env_ids] = current_joint_pos
        self._assist_force_w[env_ids] = 0.0


@configclass
class CanGraspIKActionCfg(DifferentialInverseKinematicsActionCfg):
    """Configuration for the G1 can-grasp hybrid task-space action."""

    class_type: type[ActionTerm] = CanGraspIKAction
    object_name: str = "object"
    hand_frame_sensor_name: str = "hand_frames"
    fingertip_start_index: int = 2
    contact_sensor_groups: tuple[tuple[str, ...], ...] = (
        ("right_thumb_proximal_base_contact", "right_thumb_proximal_contact", "right_thumb_contact"),
        ("right_index_proximal_contact", "right_index_contact"),
        ("right_middle_proximal_contact", "right_middle_contact"),
        ("right_ring_proximal_contact", "right_ring_contact"),
        ("right_pinky_proximal_contact", "right_pinky_contact"),
    )
    pregrasp_joint_positions: dict[str, float] = MISSING
    pregrasp_steps: int = 75
    handoff_steps: int = 20
    policy_position_scale: tuple[float, float, float] = (0.006, 0.006, 0.006)
    policy_rotation_scale: tuple[float, float, float] = (0.04, 0.04, 0.04)
    grasp_standoff_distance: float = 0.085
    waypoint_height: float = 0.10
    waypoint_planar_distance: float = 0.14
    waypoint_stop_distance: float = 0.025
    max_approach_step: float = 0.004
    max_lift_step: float = 0.0010
    target_lift_height: float = 0.07
    contact_force_threshold: float = 0.05
    contact_memory_steps: int = 4
    min_opposing_fingers: int = 2
    stable_contact_steps: int = 5
    grasp_settle_steps: int = 8
    min_enclosure_fraction: float = 0.10
    max_enclosure_fraction: float = 0.90
    max_enclosure_radial_error: float = 0.075
    lift_hold_steps: int = 20
    place_hold_steps: int = 15
    max_grasp_distance: float = 0.20
    grasp_assist_stiffness: float = 1200.0
    grasp_assist_damping: float = 60.0
    grasp_assist_max_force: float = 25.0
    contact_carry_constraint: bool = True
    support_plane_tolerance: float = 0.002
    lift_ik_damping: float = 0.08
    max_lift_joint_delta: float = 0.55
    lift_joint_stiffness: tuple[float, float, float, float] = (150.0, 150.0, 80.0, 80.0)
    lift_joint_damping: float = 8.0
