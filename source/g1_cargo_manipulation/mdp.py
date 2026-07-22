"""Observations, rewards, and terminations for G1 crate grasp-and-lift."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _torch(value) -> torch.Tensor:
    """Return the Torch view used by Isaac Lab 3.x ProxyArray data."""
    return value.torch if hasattr(value, "torch") else value


def object_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    object_: RigidObject = env.scene[object_cfg.name]
    position, _ = subtract_frame_transforms(
        _torch(robot.data.root_pos_w),
        _torch(robot.data.root_quat_w),
        _torch(object_.data.root_pos_w),
    )
    return position


def hand_positions_in_robot_frame(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    return _torch(sensor.data.target_pos_source).reshape(env.num_envs, -1)


def object_to_hands(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    hand_pos = _torch(sensor.data.target_pos_w)
    return (object_pos.unsqueeze(1) - hand_pos).reshape(env.num_envs, -1)


RIGHT_CONTACT_SENSOR_NAMES = (
    "right_thumb_contact",
    "right_index_contact",
    "right_middle_contact",
    "right_ring_contact",
    "right_pinky_contact",
)
RIGHT_FINGERTIP_START_INDEX = 2
RIGHT_FINGERTIP_COUNT = 5


def _right_hand_position(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    return _torch(sensor.data.target_pos_w)[:, 1]


def _right_fingertip_positions(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    return _torch(sensor.data.target_pos_w)[
        :, RIGHT_FINGERTIP_START_INDEX : RIGHT_FINGERTIP_START_INDEX + RIGHT_FINGERTIP_COUNT
    ]


def _contact_force_norm(env: ManagerBasedRLEnv, sensor_name: str) -> torch.Tensor:
    sensor = env.scene[sensor_name]
    # A short filtered-force history prevents one-frame contact dropouts from
    # turning a valid grasp into zero reward while the hand is carrying the can.
    force_matrix = getattr(sensor.data, "force_matrix_w_history", None)
    if force_matrix is None:
        force_matrix = getattr(sensor.data, "force_matrix_w", None)
    forces = _torch(force_matrix) if force_matrix is not None else None
    if forces is None:
        net_forces = getattr(sensor.data, "net_forces_w", None)
        forces = _torch(net_forces) if net_forces is not None else None
    if forces is None:
        return torch.zeros(env.num_envs, device=env.device)
    force_norm = torch.linalg.vector_norm(forces, dim=-1)
    while force_norm.ndim > 1:
        force_norm = torch.amax(force_norm, dim=-1)
    return force_norm


def right_hand_contact_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.stack([_contact_force_norm(env, name) for name in RIGHT_CONTACT_SENSOR_NAMES], dim=-1)


def right_hand_contact_observation(env: ManagerBasedRLEnv, force_scale: float = 20.0) -> torch.Tensor:
    return torch.clamp(right_hand_contact_forces(env) / force_scale, min=0.0, max=1.0)


def object_axis_observation(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    quat = _torch(object_.data.root_quat_w)
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    local_z_axis_w = torch.stack(
        (
            2.0 * (qx * qz + qw * qy),
            2.0 * (qy * qz - qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ),
        dim=1,
    )
    return local_z_axis_w


def _can_fingertip_wrap_geometry(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_radius: float,
    radius_std: float,
    axial_half_length: float,
    axial_std: float,
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    fingertips = _right_fingertip_positions(env, sensor_cfg)
    axis = object_axis_observation(env, object_cfg)
    axis = axis / torch.clamp(torch.linalg.vector_norm(axis, dim=1, keepdim=True), min=1.0e-6)

    delta = fingertips - object_pos.unsqueeze(1)
    axial_offset = torch.sum(delta * axis.unsqueeze(1), dim=-1)
    radial_vec = delta - axial_offset.unsqueeze(-1) * axis.unsqueeze(1)
    radial_distance = torch.linalg.vector_norm(radial_vec, dim=-1)
    radial_unit = radial_vec / torch.clamp(radial_distance.unsqueeze(-1), min=1.0e-6)

    radial_score = 1.0 - torch.tanh(torch.abs(radial_distance - target_radius) / radius_std)
    axial_overrun = torch.clamp(torch.abs(axial_offset) - axial_half_length, min=0.0)
    axial_score = 1.0 - torch.tanh(axial_overrun / axial_std)
    fingertip_score = radial_score * axial_score

    thumb_unit = radial_unit[:, 0]
    opposing_units = radial_unit[:, 1:]
    opposition = torch.clamp(0.5 * (1.0 - torch.sum(opposing_units * thumb_unit.unsqueeze(1), dim=-1)), 0.0, 1.0)
    opposing_score = torch.mean(fingertip_score[:, 1:] * opposition, dim=1)
    thumb_score = fingertip_score[:, 0]
    return thumb_score * opposing_score


def object_velocity_observation(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    return torch.cat((_torch(object_.data.root_lin_vel_w), _torch(object_.data.root_ang_vel_w)), dim=1)


def right_contact_grasp_gate(
    env: ManagerBasedRLEnv,
    force_threshold: float = 0.25,
    min_fingers: int = 2,
    max_palm_distance: float = 0.18,
    min_wrap_score: float = 0.08,
    target_radius: float = 0.053,
    radius_std: float = 0.070,
    axial_half_length: float = 0.086,
    axial_std: float = 0.060,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    right_hand = _right_hand_position(env, sensor_cfg)
    palm_near = torch.linalg.vector_norm(right_hand - object_pos, dim=1) < max_palm_distance

    contacts = right_hand_contact_forces(env) > force_threshold
    thumb_contact = contacts[:, 0]
    opposing_finger_count = torch.sum(contacts[:, 1:].int(), dim=1)
    wrap_score = _can_fingertip_wrap_geometry(
        env,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        target_radius=target_radius,
        radius_std=radius_std,
        axial_half_length=axial_half_length,
        axial_std=axial_std,
    )
    return thumb_contact & (opposing_finger_count >= min_fingers) & palm_near & (wrap_score > min_wrap_score)


def right_contact_grasp_quality(
    env: ManagerBasedRLEnv,
    force_threshold: float = 0.25,
    force_scale: float = 8.0,
    min_fingers: int = 2,
    target_radius: float = 0.053,
    radius_std: float = 0.070,
    axial_half_length: float = 0.086,
    axial_std: float = 0.060,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    right_hand = _right_hand_position(env, sensor_cfg)
    palm_distance = torch.linalg.vector_norm(right_hand - object_pos, dim=1)
    palm_score = 1.0 - torch.tanh(palm_distance / 0.18)

    forces = right_hand_contact_forces(env)
    contact_scores = 1.0 - torch.exp(-forces / force_scale)
    contacts = (forces > force_threshold).float()
    thumb_score = contact_scores[:, 0]
    finger_count = torch.sum(contacts[:, 1:], dim=1)
    target_fingers = float(max(1, min(min_fingers, 4)))
    finger_force_score = torch.clamp(torch.sum(contact_scores[:, 1:], dim=1) / target_fingers, max=1.0)
    contact_count_score = torch.clamp(finger_count / target_fingers, max=1.0)
    wrap_score = _can_fingertip_wrap_geometry(
        env,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        target_radius=target_radius,
        radius_std=radius_std,
        axial_half_length=axial_half_length,
        axial_std=axial_std,
    )
    opposing_score = 0.5 * finger_force_score + 0.5 * contact_count_score
    return palm_score * thumb_score * opposing_score * (0.25 + 0.75 * wrap_score)


def right_hand_closure_score(
    env: ManagerBasedRLEnv,
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    closure_scale: float = 0.55,
) -> torch.Tensor:
    robot: Articulation = env.scene[hand_joint_cfg.name]
    finger_pos = _torch(robot.data.joint_pos)[:, hand_joint_cfg.joint_ids]
    closure = torch.mean(torch.clamp(finger_pos, min=0.0, max=1.2), dim=1)
    return torch.clamp(closure / closure_scale, min=0.0, max=1.0)


def right_geometric_grasp_quality(
    env: ManagerBasedRLEnv,
    target_radius: float = 0.058,
    radius_std: float = 0.045,
    axial_half_length: float = 0.061,
    axial_std: float = 0.025,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    palm_distance = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - object_pos, dim=1)
    palm_score = 1.0 - torch.tanh(palm_distance / 0.16)
    wrap_score = _can_fingertip_wrap_geometry(
        env,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        target_radius=target_radius,
        radius_std=radius_std,
        axial_half_length=axial_half_length,
        axial_std=axial_std,
    )
    closure_score = right_hand_closure_score(env, hand_joint_cfg=hand_joint_cfg)
    return palm_score * wrap_score * (0.35 + 0.65 * closure_score)


def right_palm_to_object(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    return _torch(object_.data.root_pos_w) - _right_hand_position(env, sensor_cfg)


def right_fingertip_to_object(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    fingertips = _right_fingertip_positions(env, sensor_cfg)
    return (object_pos.unsqueeze(1) - fingertips).reshape(env.num_envs, -1)


def right_hand_reach_reward(
    env: ManagerBasedRLEnv,
    std: float,
    target_distance: float = 0.085,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    distance = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - _torch(object_.data.root_pos_w), dim=1)
    return 1.0 - torch.tanh(torch.abs(distance - target_distance) / std)


def right_palm_centering_reward(
    env: ManagerBasedRLEnv,
    target_radius: float,
    radial_std: float,
    axial_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    delta = _right_hand_position(env, sensor_cfg) - _torch(object_.data.root_pos_w)
    axis = object_axis_observation(env, object_cfg)
    axis = axis / torch.clamp(torch.linalg.vector_norm(axis, dim=1, keepdim=True), min=1.0e-6)
    axial_offset = torch.sum(delta * axis, dim=1)
    radial_vec = delta - axial_offset.unsqueeze(-1) * axis
    radial_distance = torch.linalg.vector_norm(radial_vec, dim=1)
    radial_score = 1.0 - torch.tanh(torch.abs(radial_distance - target_radius) / radial_std)
    axial_score = 1.0 - torch.tanh(torch.abs(axial_offset) / axial_std)
    return radial_score * axial_score


def right_fingertip_reach_reward(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    fingertips = _right_fingertip_positions(env, sensor_cfg)
    distances = torch.linalg.vector_norm(fingertips - object_pos.unsqueeze(1), dim=-1)
    return torch.mean(1.0 - torch.tanh(distances / std), dim=1)


def right_fingertip_wrap_reward(
    env: ManagerBasedRLEnv,
    target_radius: float,
    radius_std: float,
    axial_half_length: float,
    axial_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    return _can_fingertip_wrap_geometry(
        env,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        target_radius=target_radius,
        radius_std=radius_std,
        axial_half_length=axial_half_length,
        axial_std=axial_std,
    )


def close_right_hand_near_object_reward(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    closed_threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[hand_joint_cfg.name]
    object_: RigidObject = env.scene[object_cfg.name]
    distance = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - _torch(object_.data.root_pos_w), dim=1)
    finger_pos = _torch(robot.data.joint_pos)[:, hand_joint_cfg.joint_ids]
    hand_closed = torch.mean(torch.clamp(finger_pos, min=0.0), dim=1) > closed_threshold
    return ((distance < distance_threshold) & hand_closed).float()


def right_pregrasp_close_reward(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[hand_joint_cfg.name]
    object_: RigidObject = env.scene[object_cfg.name]
    distance = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - _torch(object_.data.root_pos_w), dim=1)
    finger_pos = _torch(robot.data.joint_pos)[:, hand_joint_cfg.joint_ids]
    closure = torch.mean(torch.clamp(finger_pos, min=0.0), dim=1)
    near_score = torch.clamp(1.0 - distance / distance_threshold, min=0.0, max=1.0)
    return near_score * torch.clamp(closure, min=0.0, max=1.0)


def dual_hand_reach_reward(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    hand_pos = _torch(sensor.data.target_pos_w)
    distances = torch.linalg.vector_norm(
        hand_pos - object_pos.unsqueeze(1),
        dim=-1,
    )
    return torch.mean(1.0 - torch.tanh(distances / std), dim=1)


def object_between_hands_reward(
    env: ManagerBasedRLEnv,
    midpoint_std: float,
    target_separation: float,
    separation_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    hand_pos = _torch(sensor.data.target_pos_w)
    left_hand = hand_pos[:, 0]
    right_hand = hand_pos[:, 1]
    midpoint = 0.5 * (left_hand + right_hand)
    midpoint_error = torch.linalg.vector_norm(midpoint - object_pos, dim=1)
    separation = torch.linalg.vector_norm(left_hand - right_hand, dim=1)
    separation_error = torch.abs(separation - target_separation)
    return (1.0 - torch.tanh(midpoint_error / midpoint_std)) * (
        1.0 - torch.tanh(separation_error / separation_std)
    )


def close_hands_near_object_reward(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    closed_threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[hand_joint_cfg.name]
    object_: RigidObject = env.scene[object_cfg.name]
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    hand_pos = _torch(sensor.data.target_pos_w)
    distances = torch.linalg.vector_norm(
        hand_pos - object_pos.unsqueeze(1),
        dim=-1,
    )
    both_near = torch.all(distances < distance_threshold, dim=1)
    finger_pos = _torch(robot.data.joint_pos)[:, hand_joint_cfg.joint_ids]
    hands_closed = torch.mean(torch.clamp(finger_pos, min=0.0), dim=1) > closed_threshold
    return (both_near & hands_closed).float()


def grasp_quality(
    env: ManagerBasedRLEnv,
    distance_std: float,
    midpoint_std: float,
    target_separation: float,
    separation_std: float,
    closed_threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[hand_joint_cfg.name]
    object_: RigidObject = env.scene[object_cfg.name]
    sensor: FrameTransformer = env.scene[sensor_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    hand_pos = _torch(sensor.data.target_pos_w)
    left_hand = hand_pos[:, 0]
    right_hand = hand_pos[:, 1]

    distances = torch.linalg.vector_norm(hand_pos - object_pos.unsqueeze(1), dim=-1)
    reach_score = torch.prod(1.0 - torch.tanh(distances / distance_std), dim=1)

    midpoint = 0.5 * (left_hand + right_hand)
    midpoint_error = torch.linalg.vector_norm(midpoint - object_pos, dim=1)
    midpoint_score = 1.0 - torch.tanh(midpoint_error / midpoint_std)

    separation = torch.linalg.vector_norm(left_hand - right_hand, dim=1)
    separation_error = torch.abs(separation - target_separation)
    separation_score = 1.0 - torch.tanh(separation_error / separation_std)

    finger_pos = _torch(robot.data.joint_pos)[:, hand_joint_cfg.joint_ids]
    closed_score = (torch.mean(torch.clamp(finger_pos, min=0.0), dim=1) > closed_threshold).float()
    return reach_score * midpoint_score * separation_score * closed_score


def object_lift_height(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    initial_height = _torch(object_.data.default_root_state)[:, 2] + env.scene.env_origins[:, 2]
    return torch.clamp(_torch(object_.data.root_pos_w)[:, 2] - initial_height, min=0.0)


def object_lift_height_when_grasped(
    env: ManagerBasedRLEnv,
    minimal_grasp_quality: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    quality = grasp_quality(
        env,
        distance_std=0.36,
        midpoint_std=0.18,
        target_separation=0.46,
        separation_std=0.14,
        closed_threshold=0.35,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        hand_joint_cfg=hand_joint_cfg,
    )
    grasp_gate = (quality > minimal_grasp_quality).float()
    return object_lift_height(env, object_cfg) * grasp_gate


def ungrasped_lift_penalty(
    env: ManagerBasedRLEnv,
    minimal_grasp_quality: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    quality = grasp_quality(
        env,
        distance_std=0.36,
        midpoint_std=0.18,
        target_separation=0.46,
        separation_std=0.14,
        closed_threshold=0.35,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        hand_joint_cfg=hand_joint_cfg,
    )
    return object_lift_height(env, object_cfg) * (quality <= minimal_grasp_quality).float()


def object_lift_height_observation(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    return object_lift_height(env, object_cfg).unsqueeze(-1)


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    return (object_lift_height(env, object_cfg) > minimal_height).float()


def object_is_lifted_when_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    minimal_grasp_quality: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    quality = grasp_quality(
        env,
        distance_std=0.36,
        midpoint_std=0.18,
        target_separation=0.46,
        separation_std=0.14,
        closed_threshold=0.35,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        hand_joint_cfg=hand_joint_cfg,
    )
    return ((object_lift_height(env, object_cfg) > minimal_height) & (quality > minimal_grasp_quality)).float()


def can_arm_lift_reward(
    env: ManagerBasedRLEnv,
    target_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    force_threshold: float = 0.03,
    force_scale: float = 2.0,
    min_fingers: int = 2,
    max_palm_distance: float = 0.18,
    min_lift_quality: float = 0.04,
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_initial_z = _torch(object_.data.default_root_state)[:, 2] + env.scene.env_origins[:, 2]
    object_z = _torch(object_.data.root_pos_w)[:, 2]
    right_hand = _right_hand_position(env, sensor_cfg)
    palm_z = right_hand[:, 2]
    contact_quality = right_contact_grasp_quality(
        env,
        force_threshold=force_threshold,
        force_scale=force_scale,
        min_fingers=min_fingers,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    contact_gate = right_contact_grasp_gate(
        env,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    grasp_score = contact_gate.float() * torch.clamp(contact_quality / min_lift_quality, min=0.0, max=1.0)
    object_lift = torch.clamp((object_z - object_initial_z) / target_height, min=0.0, max=1.0)
    palm_lift = torch.clamp((palm_z - object_initial_z) / (target_height + 0.03), min=0.0, max=1.0)
    palm_object_distance = torch.linalg.vector_norm(right_hand - _torch(object_.data.root_pos_w), dim=1)
    carry_sync = 1.0 - torch.tanh(palm_object_distance / max_palm_distance)
    return grasp_score * carry_sync * (0.35 * palm_lift + object_lift)


def can_uprightness_after_arm_lift(
    env: ManagerBasedRLEnv,
    min_lift_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    force_threshold: float = 0.03,
    min_fingers: int = 4,
    max_palm_distance: float = 0.18,
) -> torch.Tensor:
    was_arm_lifted = _can_was_five_finger_lifted(
        env,
        min_lift_height=min_lift_height,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    ).float()
    return object_uprightness(env, object_cfg) * was_arm_lifted


def can_ungrasped_lift_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    force_threshold: float = 0.03,
    min_fingers: int = 2,
    max_palm_distance: float = 0.18,
    min_lift_quality: float = 0.04,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    grasp_gate = right_contact_grasp_gate(
        env,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    return object_lift_height(env, object_cfg) * (~grasp_gate).float()


def can_is_lifted_when_contact_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    force_threshold: float = 0.03,
    min_fingers: int = 2,
    max_palm_distance: float = 0.18,
    min_lift_quality: float = 0.04,
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_initial_z = _torch(object_.data.default_root_state)[:, 2] + env.scene.env_origins[:, 2]
    palm_z = _right_hand_position(env, sensor_cfg)[:, 2]
    arm_lifted = (palm_z - object_initial_z) > (0.6 * minimal_height)
    contact_quality = right_contact_grasp_quality(
        env,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    grasp_gate = right_contact_grasp_gate(
        env,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    return (
        (object_lift_height(env, object_cfg) > minimal_height)
        & arm_lifted
        & grasp_gate
        & (contact_quality > min_lift_quality)
    ).float()


def can_contact_lift_success(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    force_threshold: float = 0.03,
    min_fingers: int = 2,
    max_palm_distance: float = 0.18,
    min_lift_quality: float = 0.04,
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return can_is_lifted_when_contact_grasped(
        env,
        minimal_height=minimal_height,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        min_lift_quality=min_lift_quality,
        hand_joint_cfg=hand_joint_cfg,
    ).bool()


def can_arm_lower_place_reward(
    env: ManagerBasedRLEnv,
    max_place_height: float,
    linear_speed_std: float,
    angular_speed_std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_lift_height: float = 0.055,
    force_threshold: float = 0.03,
    min_fingers: int = 4,
    max_palm_distance: float = 0.18,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    lin_vel = _torch(object_.data.root_lin_vel_w)
    ang_vel = _torch(object_.data.root_ang_vel_w)
    height = object_lift_height(env, object_cfg)
    placed_low = (height < max_place_height).float()
    palm_distance = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - object_pos, dim=1)
    palm_near = (palm_distance < max_palm_distance).float()
    was_lifted = _can_was_five_finger_lifted(
        env,
        min_lift_height=min_lift_height,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    ).float()
    linear_score = 1.0 - torch.tanh(torch.linalg.vector_norm(lin_vel, dim=1) / linear_speed_std)
    angular_score = 1.0 - torch.tanh(torch.linalg.vector_norm(ang_vel, dim=1) / angular_speed_std)
    return object_uprightness(env, object_cfg) * placed_low * palm_near * was_lifted * linear_score * angular_score


def _can_was_five_finger_lifted(
    env: ManagerBasedRLEnv,
    min_lift_height: float,
    force_threshold: float,
    min_fingers: int,
    max_palm_distance: float,
    object_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    buffer_name = "_g1_can_was_five_finger_lifted"
    was_lifted = getattr(env, buffer_name, None)
    if was_lifted is None or was_lifted.shape[0] != env.num_envs:
        was_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        setattr(env, buffer_name, was_lifted)

    episode_length = getattr(env, "episode_length_buf", None)
    if episode_length is not None:
        reset_mask = _torch(episode_length) <= 1
        was_lifted[reset_mask] = False

    object_: RigidObject = env.scene[object_cfg.name]
    object_initial_z = _torch(object_.data.default_root_state)[:, 2] + env.scene.env_origins[:, 2]
    palm_z = _right_hand_position(env, sensor_cfg)[:, 2]
    arm_lifted = (palm_z - object_initial_z) > (0.6 * min_lift_height)
    five_finger_lift = (
        (object_lift_height(env, object_cfg) > min_lift_height)
        & arm_lifted
        & right_contact_grasp_gate(
            env,
            force_threshold=force_threshold,
            min_fingers=min_fingers,
            max_palm_distance=max_palm_distance,
            object_cfg=object_cfg,
            sensor_cfg=sensor_cfg,
        )
    )
    was_lifted |= five_finger_lift
    return was_lifted


def can_upright_place_after_grasp_success(
    env: ManagerBasedRLEnv,
    min_uprightness: float,
    max_place_height: float,
    max_linear_speed: float,
    max_angular_speed: float,
    min_lift_height: float,
    force_threshold: float = 0.03,
    min_fingers: int = 4,
    max_palm_distance: float = 0.18,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    object_pos = _torch(object_.data.root_pos_w)
    height = object_lift_height(env, object_cfg)
    upright = object_uprightness(env, object_cfg) > min_uprightness
    placed_low = height < max_place_height
    palm_near = torch.linalg.vector_norm(_right_hand_position(env, sensor_cfg) - object_pos, dim=1) < max_palm_distance
    was_lifted = _can_was_five_finger_lifted(
        env,
        min_lift_height=min_lift_height,
        force_threshold=force_threshold,
        min_fingers=min_fingers,
        max_palm_distance=max_palm_distance,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
    )
    stable_linear = torch.linalg.vector_norm(_torch(object_.data.root_lin_vel_w), dim=1) < max_linear_speed
    stable_angular = torch.linalg.vector_norm(_torch(object_.data.root_ang_vel_w), dim=1) < max_angular_speed
    return upright & placed_low & palm_near & was_lifted & stable_linear & stable_angular


def lift_success(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    return object_lift_height(env, object_cfg) > minimal_height


def controlled_lift_success(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    minimal_grasp_quality: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_frames"),
    hand_joint_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    quality = grasp_quality(
        env,
        distance_std=0.36,
        midpoint_std=0.18,
        target_separation=0.46,
        separation_std=0.14,
        closed_threshold=0.35,
        object_cfg=object_cfg,
        sensor_cfg=sensor_cfg,
        hand_joint_cfg=hand_joint_cfg,
    )
    return (object_lift_height(env, object_cfg) > minimal_height) & (quality > minimal_grasp_quality)


def task_time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return torch.ones(env.num_envs, device=env.device)


def object_uprightness(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    quat = _torch(object_.data.root_quat_w)
    up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    return torch.clamp(up_z, min=0.0, max=1.0)


def object_tilt_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    return 1.0 - object_uprightness(env, object_cfg)


def object_motion_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    lin_vel = _torch(object_.data.root_lin_vel_w)
    ang_vel = _torch(object_.data.root_ang_vel_w)
    horizontal_speed = torch.linalg.vector_norm(lin_vel[:, :2], dim=1)
    angular_speed = torch.linalg.vector_norm(ang_vel, dim=1)
    return horizontal_speed + 0.25 * angular_speed


def can_object_motion_penalty(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    free_planar_radius: float = 0.12,
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    initial_pos = _torch(object_.data.default_root_state)[:, :3] + env.scene.env_origins
    object_pos = _torch(object_.data.root_pos_w)
    lin_vel = _torch(object_.data.root_lin_vel_w)
    ang_vel = _torch(object_.data.root_ang_vel_w)

    planar_error = torch.linalg.vector_norm(object_pos[:, :2] - initial_pos[:, :2], dim=1)
    runaway_error = torch.clamp(planar_error - free_planar_radius, min=0.0)
    horizontal_speed = torch.linalg.vector_norm(lin_vel[:, :2], dim=1)
    angular_speed = torch.linalg.vector_norm(ang_vel, dim=1)
    return 4.0 * runaway_error + 0.15 * horizontal_speed + 0.02 * angular_speed


def object_dropped(
    env: ManagerBasedRLEnv,
    drop_distance: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    initial_height = _torch(object_.data.default_root_state)[:, 2] + env.scene.env_origins[:, 2]
    return _torch(object_.data.root_pos_w)[:, 2] < initial_height - drop_distance


def object_pushed_away(
    env: ManagerBasedRLEnv,
    max_planar_distance: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    object_: RigidObject = env.scene[object_cfg.name]
    initial_pos = _torch(object_.data.default_root_state)[:, :3] + env.scene.env_origins
    planar_distance = torch.linalg.vector_norm(_torch(object_.data.root_pos_w)[:, :2] - initial_pos[:, :2], dim=1)
    return planar_distance > max_planar_distance
