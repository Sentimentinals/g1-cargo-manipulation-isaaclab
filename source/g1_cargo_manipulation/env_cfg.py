"""Manager-based RL environment for detecting, grasping, and lifting a crate."""

from __future__ import annotations

import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as base_mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxCollisionPropertiesCfg

from robots.unitree import G129_CFG_WITH_INSPIRE_WHOLEBODY

from . import mdp
from .actions import CanGraspIKActionCfg, InspireHandActionCfg


ARM_JOINTS = [
    "left_shoulder_.*_joint",
    "left_elbow_joint",
    "left_wrist_.*_joint",
    "right_shoulder_.*_joint",
    "right_elbow_joint",
    "right_wrist_.*_joint",
]
HAND_JOINTS = [
    "[LR]_index_.*_joint",
    "[LR]_middle_.*_joint",
    "[LR]_ring_.*_joint",
    "[LR]_pinky_.*_joint",
    "[LR]_thumb_.*_joint",
]
UPPER_BODY_JOINTS = ARM_JOINTS + HAND_JOINTS

RIGHT_ARM_JOINTS = [
    "right_shoulder_.*_joint",
    "right_elbow_joint",
    "right_wrist_.*_joint",
]
RIGHT_HAND_JOINTS = [
    "R_index_.*_joint",
    "R_middle_.*_joint",
    "R_ring_.*_joint",
    "R_pinky_.*_joint",
    "R_thumb_.*_joint",
]
RIGHT_HAND_MOTOR_GROUPS = [
    ["R_pinky_proximal_joint", "R_pinky_intermediate_joint"],
    ["R_ring_proximal_joint", "R_ring_intermediate_joint"],
    ["R_middle_proximal_joint", "R_middle_intermediate_joint"],
    ["R_index_proximal_joint", "R_index_intermediate_joint"],
    ["R_thumb_proximal_pitch_joint", "R_thumb_intermediate_joint", "R_thumb_distal_joint"],
    ["R_thumb_proximal_yaw_joint"],
]
RIGHT_UPPER_BODY_JOINTS = RIGHT_ARM_JOINTS + RIGHT_HAND_JOINTS

ROBOT_ROOT_POS = (0.0, 0.0, 0.74)
TABLE_SIZE = (0.90, 0.80, 0.08)
CRATE_SIZE = (0.42, 0.28, 0.12)

# The robot is the reference frame. The table is placed in front of the robot
# along -X, and the crate is staged at the near edge of the table.
ROBOT_TO_TABLE_FRONT = 0.35
CRATE_FRONT_INSET = 0.10
TABLE_FRONT_X = ROBOT_ROOT_POS[0] - ROBOT_TO_TABLE_FRONT
TABLE_CENTER_POS = (
    TABLE_FRONT_X - TABLE_SIZE[0] / 2.0,
    ROBOT_ROOT_POS[1],
    0.70,
)
TABLE_TOP_Z = TABLE_CENTER_POS[2] + TABLE_SIZE[2] / 2.0
CRATE_SPAWN_CLEARANCE = 0.001
CRATE_CENTER_POS = (
    TABLE_FRONT_X - CRATE_FRONT_INSET - CRATE_SIZE[0] / 2.0,
    TABLE_CENTER_POS[1],
    TABLE_TOP_Z + CRATE_SIZE[2] / 2.0 + CRATE_SPAWN_CLEARANCE,
)

CAN_RADIUS = 0.033
CAN_HEIGHT = 0.122
CAN_TRAY_SIZE = (0.26, 0.18, 0.018)
CAN_TABLE_CENTER_POS = (
    TABLE_CENTER_POS[0],
    TABLE_CENTER_POS[1],
    TABLE_CENTER_POS[2] - CAN_TRAY_SIZE[2] - CRATE_SPAWN_CLEARANCE,
)
CAN_TABLE_TOP_Z = CAN_TABLE_CENTER_POS[2] + TABLE_SIZE[2] / 2.0
CAN_CURRICULUM_STAGES = {
    "easy": {
        "mass": 0.10,
        "static_friction": 3.0,
        "dynamic_friction": 2.5,
        "pose_range": {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "pitch": (1.5708, 1.5708),
            "yaw": (0.0, 0.0),
        },
    },
    "medium": {
        "mass": 0.20,
        "static_friction": 2.4,
        "dynamic_friction": 2.0,
        "pose_range": {
            "x": (-0.004, 0.004),
            "y": (-0.004, 0.004),
            "pitch": (1.54, 1.60),
            "yaw": (-0.04, 0.04),
        },
    },
    "full": {
        "mass": 0.35,
        "static_friction": 1.8,
        "dynamic_friction": 1.5,
        "pose_range": {
            "x": (-0.008, 0.008),
            "y": (-0.008, 0.008),
            "pitch": (1.50, 1.64),
            "yaw": (-0.08, 0.08),
        },
    },
}
CAN_TRAY_CENTER_POS = (
    TABLE_FRONT_X - 0.06,
    TABLE_CENTER_POS[1] - 0.06,
    CAN_TABLE_TOP_Z + CAN_TRAY_SIZE[2] / 2.0 + CRATE_SPAWN_CLEARANCE,
)
CAN_CENTER_POS = (
    CAN_TRAY_CENTER_POS[0],
    CAN_TRAY_CENTER_POS[1],
    CAN_TRAY_CENTER_POS[2] + CAN_TRAY_SIZE[2] / 2.0 + CAN_RADIUS + CRATE_SPAWN_CLEARANCE,
)

RIGHT_HAND_READY_JOINT_POS = {
    **{
        joint_name: value
        for joint_name, value in G129_CFG_WITH_INSPIRE_WHOLEBODY.init_state.joint_pos.items()
        if joint_name != ".*_elbow_joint"
    },
    "left_elbow_joint": 0.87,
    # Keep the right hand staged at the crate-facing edge of the table.
    "right_shoulder_pitch_joint": -0.85,
    "right_shoulder_roll_joint": 0.15,
    "right_shoulder_yaw_joint": 0.75,
    "right_elbow_joint": 1.20,
    "right_wrist_pitch_joint": 0.25,
    "right_wrist_yaw_joint": -0.30,
}

CAN_RIGHT_HAND_START_JOINT_POS = {
    **RIGHT_HAND_READY_JOINT_POS,
    # Can task starts from a neutral arm-down pose. The policy must raise the
    # arm, reach the can, close the fingers, then lift.
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.08,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.20,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
    "R_index_proximal_joint": 0.0,
    "R_index_intermediate_joint": 0.0,
    "R_middle_proximal_joint": 0.0,
    "R_middle_intermediate_joint": 0.0,
    "R_ring_proximal_joint": 0.0,
    "R_ring_intermediate_joint": 0.0,
    "R_pinky_proximal_joint": 0.0,
    "R_pinky_intermediate_joint": 0.0,
    "R_thumb_proximal_yaw_joint": 0.0,
    "R_thumb_proximal_pitch_joint": 0.0,
    "R_thumb_intermediate_joint": 0.0,
    "R_thumb_distal_joint": 0.0,
}

CAN_ASSISTED_PREGRASP_JOINT_POS = {
    "right_shoulder_pitch_joint": -0.70,
    "right_shoulder_roll_joint": 0.15,
    "right_shoulder_yaw_joint": 0.75,
    "right_elbow_joint": 1.20,
    "right_wrist_roll_joint": 0.0,
    # Establish the palm-down grasp orientation before contact. These wrist
    # values are then held constant throughout the shoulder/elbow lift.
    "right_wrist_pitch_joint": 0.25,
    "right_wrist_yaw_joint": -0.30,
}

# The source Unitree asset uses very stiff finger drives (1000 Nm/rad), which
# makes contact-rich PPO exploration chatter against the can.  Keep the same
# robot and joint limits, but use a damped grasping drive for this task only.
CAN_ROBOT_CFG = G129_CFG_WITH_INSPIRE_WHOLEBODY.replace(
    actuators={
        **G129_CFG_WITH_INSPIRE_WHOLEBODY.actuators,
        "hands": G129_CFG_WITH_INSPIRE_WHOLEBODY.actuators["hands"].replace(
            stiffness=500.0,
            damping=25.0,
            armature=0.005,
        ),
    },
)


@configclass
class G1CrateSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = G129_CFG_WITH_INSPIRE_WHOLEBODY.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=G129_CFG_WITH_INSPIRE_WHOLEBODY.spawn.replace(
            articulation_props=G129_CFG_WITH_INSPIRE_WHOLEBODY.spawn.articulation_props.replace(
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_ROOT_POS,
            # This USD asset has a different root convention than Isaac Lab's
            # default G1 asset. Keep this correction isolated: adding yaw here
            # makes the robot lie sideways again.
            rot=(0.0, 0.0, 1.0, 0.0),
            joint_pos=RIGHT_HAND_READY_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_CENTER_POS),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.44, 0.46)),
        ),
    )

    # First training stage uses a physics-stable yellow proxy with the same
    # approximate size and mass as the industrial crate in Demo.usd.
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=CRATE_CENTER_POS, rot=(1.0, 0.0, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(
            size=CRATE_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=2.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=2.0),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.72, 0.05)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.2,
                dynamic_friction=1.0,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="min",
            ),
        ),
    )

    hand_frames = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/left_hand_base_link",
                name="left_hand",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/right_hand_base_link",
                name="right_hand",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/R_thumb_distal",
                name="right_thumb_tip",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/R_index_intermediate",
                name="right_index_tip",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/R_middle_intermediate",
                name="right_middle_tip",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/R_ring_intermediate",
                name="right_ring_tip",
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/R_pinky_intermediate",
                name="right_pinky_tip",
            ),
        ],
    )

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        spawn=sim_utils.CuboidCfg(
            size=(20.0, 20.0, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.20, 0.22)),
        ),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0),
    )


@configclass
class ActionsCfg:
    arms = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        scale=0.35,
        use_default_offset=True,
    )
    hands = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=HAND_JOINTS,
        scale=0.85,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINTS)},
        )
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINTS)},
            scale=0.1,
        )
        object_position = ObsTerm(func=mdp.object_position_in_robot_frame)
        hand_positions = ObsTerm(func=mdp.hand_positions_in_robot_frame)
        object_to_hands = ObsTerm(func=mdp.object_to_hands)
        object_height = ObsTerm(func=mdp.object_lift_height_observation)
        last_action = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    randomize_object = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.08, 0.08),
                "y": (-0.08, 0.08),
                "yaw": (-0.20, 0.20),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    reach = RewTerm(func=mdp.dual_hand_reach_reward, weight=2.0, params={"std": 0.25})
    center_between_hands = RewTerm(
        func=mdp.object_between_hands_reward,
        weight=4.0,
        params={
            "midpoint_std": 0.16,
            "target_separation": 0.46,
            "separation_std": 0.12,
        },
    )
    close_near_object = RewTerm(
        func=mdp.close_hands_near_object_reward,
        weight=10.0,
        params={
            "distance_threshold": 0.36,
            "closed_threshold": 0.35,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    grasp_quality = RewTerm(
        func=mdp.grasp_quality,
        weight=8.0,
        params={
            "distance_std": 0.36,
            "midpoint_std": 0.18,
            "target_separation": 0.46,
            "separation_std": 0.14,
            "closed_threshold": 0.35,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    lift_progress = RewTerm(
        func=mdp.object_lift_height_when_grasped,
        weight=35.0,
        params={
            "minimal_grasp_quality": 0.10,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    lift_success = RewTerm(
        func=mdp.object_is_lifted_when_grasped,
        weight=70.0,
        params={
            "minimal_height": 0.10,
            "minimal_grasp_quality": 0.10,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    ungrasped_lift = RewTerm(
        func=mdp.ungrasped_lift_penalty,
        weight=-35.0,
        params={
            "minimal_grasp_quality": 0.10,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    object_tilt = RewTerm(func=mdp.object_tilt_penalty, weight=-6.0)
    object_motion = RewTerm(func=mdp.object_motion_penalty, weight=-0.25)
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-2.0e-3)
    joint_velocity = RewTerm(
        func=base_mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_BODY_JOINTS)},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    success = DoneTerm(
        func=mdp.controlled_lift_success,
        params={
            "minimal_height": 0.15,
            "minimal_grasp_quality": 0.10,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=HAND_JOINTS),
        },
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"drop_distance": 0.12})


@configclass
class G1CrateGraspLiftEnvCfg(ManagerBasedRLEnvCfg):
    scene: G1CrateSceneCfg = G1CrateSceneCfg(num_envs=512, env_spacing=2.5, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 8.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.05,
            friction_correlation_distance=0.00625,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=64 * 1024,
        )
        self.viewer.eye = (2.5, -2.5, 1.8)
        self.viewer.lookat = (0.0, 0.5, 0.8)


@configclass
class G1CanSceneCfg(G1CrateSceneCfg):
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=CAN_TABLE_CENTER_POS),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.44, 0.46)),
        ),
    )

    robot: ArticulationCfg = CAN_ROBOT_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=CAN_ROBOT_CFG.spawn.replace(
            articulation_props=CAN_ROBOT_CFG.spawn.articulation_props.replace(
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=ROBOT_ROOT_POS,
            rot=(0.0, 0.0, 1.0, 0.0),
            joint_pos=CAN_RIGHT_HAND_START_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
    )

    tray = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/CanTray",
        init_state=AssetBaseCfg.InitialStateCfg(pos=CAN_TRAY_CENTER_POS, rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.CuboidCfg(
            size=CAN_TRAY_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.001,
                rest_offset=0.0,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.18, 0.24, 0.30),
                metallic=0.15,
                roughness=0.45,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.4,
                dynamic_friction=1.2,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="min",
            ),
        ),
    )

    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        # Isaac Lab 3 uses XYZW quaternion order. Start from identity; the
        # reset event then applies the 90-degree pitch used for a horizontal
        # can without composing it with an unintended 180-degree rotation.
        init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_CENTER_POS, rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.CylinderCfg(
            radius=CAN_RADIUS,
            height=CAN_HEIGHT,
            axis="Z",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                solver_position_iteration_count=24,
                solver_velocity_iteration_count=4,
                max_depenetration_velocity=1.0,
                linear_damping=0.15,
                angular_damping=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.35),
            collision_props=PhysxCollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.001,
                rest_offset=0.0,
                torsional_patch_radius=0.010,
                min_torsional_patch_radius=0.005,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.82, 0.18), metallic=0.2),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.8,
                dynamic_friction=1.5,
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="min",
            ),
        ),
    )

    right_thumb_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_thumb_distal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_index_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_index_intermediate",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_middle_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_middle_intermediate",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_ring_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_ring_intermediate",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_pinky_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_pinky_intermediate",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_thumb_proximal_base_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_thumb_proximal_base",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_thumb_proximal_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_thumb_proximal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_index_proximal_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_index_proximal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_middle_proximal_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_middle_proximal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_ring_proximal_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_ring_proximal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )
    right_pinky_proximal_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/R_pinky_proximal",
        update_period=0.0,
        history_length=64,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
    )


@configclass
class CanActionsCfg:
    right_arm = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINTS,
        scale=0.25,
        use_default_offset=True,
    )
    right_hand = base_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=RIGHT_HAND_JOINTS,
        scale=0.45,
        use_default_offset=True,
    )


@configclass
class CanIkActionsCfg:
    right_palm = CanGraspIKActionCfg(
        asset_name="robot",
        joint_names=RIGHT_ARM_JOINTS,
        body_name="right_hand_base_link",
        body_offset=CanGraspIKActionCfg.OffsetCfg(pos=(0.05, 0.0, 0.0)),
        pregrasp_joint_positions=CAN_ASSISTED_PREGRASP_JOINT_POS,
        pregrasp_steps=50,
        handoff_steps=24,
        grasp_standoff_distance=0.045,
        max_approach_step=0.010,
        max_lift_step=0.0025,
        contact_force_threshold=0.01,
        # Latch requires simultaneous contact from all five fingers and the can
        # center geometrically enclosed between thumb and opposing fingers.
        contact_memory_steps=75,
        min_opposing_fingers=4,
        stable_contact_steps=2,
        grasp_settle_steps=10,
        max_grasp_distance=0.20,
        policy_rotation_scale=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": 0.08},
        ),
    )
    right_hand = InspireHandActionCfg(
        asset_name="robot",
        joint_groups=RIGHT_HAND_MOTOR_GROUPS,
        alpha=0.35,
        max_delta=0.08,
        open_target=0.0,
        action_scale=0.10,
        warmup_steps=50,
        auto_grasp=True,
        close_distance=0.180,
        full_close_distance=0.085,
        closed_motor_targets=(0.98, 0.98, 0.98, 0.98, 0.98, 0.88),
    )


@configclass
class CanObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=base_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_UPPER_BODY_JOINTS)},
        )
        joint_vel = ObsTerm(
            func=base_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_UPPER_BODY_JOINTS)},
            scale=0.1,
        )
        object_position = ObsTerm(func=mdp.object_position_in_robot_frame)
        right_palm_to_object = ObsTerm(func=mdp.right_palm_to_object)
        right_fingertip_to_object = ObsTerm(func=mdp.right_fingertip_to_object)
        object_axis = ObsTerm(func=mdp.object_axis_observation)
        object_velocity = ObsTerm(func=mdp.object_velocity_observation, scale=0.1)
        can_lift_height = ObsTerm(func=mdp.object_lift_height_observation)
        right_contact_state = ObsTerm(func=mdp.right_hand_contact_observation)
        last_action = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class CanEventsCfg:
    reset_all = EventTerm(func=base_mdp.reset_scene_to_default, mode="reset")
    randomize_object = EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.008, 0.008),
                "y": (-0.008, 0.008),
                "pitch": (1.50, 1.64),
                "yaw": (-0.08, 0.08),
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class CanRewardsCfg:
    right_reach = RewTerm(
        func=mdp.right_hand_reach_reward,
        weight=1.0,
        params={"std": 0.10, "target_distance": 0.10},
    )
    fingertip_wrap = RewTerm(
        func=mdp.right_fingertip_wrap_reward,
        weight=8.0,
        params={
            "target_radius": CAN_RADIUS + 0.020,
            "radius_std": 0.070,
            "axial_half_length": CAN_HEIGHT / 2.0 + 0.025,
            "axial_std": 0.060,
        },
    )
    pregrasp_close = RewTerm(
        func=mdp.right_pregrasp_close_reward,
        weight=4.0,
        params={
            "distance_threshold": 0.18,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=RIGHT_HAND_JOINTS),
        },
    )
    contact_grasp = RewTerm(
        func=mdp.right_contact_grasp_quality,
        weight=30.0,
        params={
            "force_threshold": 0.02,
            "force_scale": 0.5,
            "min_fingers": 4,
            "target_radius": CAN_RADIUS + 0.020,
            "radius_std": 0.070,
            "axial_half_length": CAN_HEIGHT / 2.0 + 0.025,
            "axial_std": 0.060,
        },
    )
    arm_lift_progress = RewTerm(
        func=mdp.can_arm_lift_reward,
        weight=60.0,
        params={
            "target_height": 0.07,
            "force_threshold": 0.02,
            "force_scale": 0.5,
            "min_fingers": 4,
            "max_palm_distance": 0.18,
            "min_lift_quality": 0.03,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=RIGHT_HAND_JOINTS),
        },
    )
    lift_success = RewTerm(
        func=mdp.can_is_lifted_when_contact_grasped,
        weight=100.0,
        params={
            "minimal_height": 0.04,
            "force_threshold": 0.02,
            "min_fingers": 4,
            "max_palm_distance": 0.18,
            "min_lift_quality": 0.04,
            "hand_joint_cfg": SceneEntityCfg("robot", joint_names=RIGHT_HAND_JOINTS),
        },
    )
    arm_lower_place = RewTerm(
        func=mdp.can_arm_lower_place_reward,
        weight=80.0,
        params={
            "max_place_height": 0.018,
            "linear_speed_std": 0.10,
            "angular_speed_std": 0.50,
            "min_lift_height": 0.050,
            "force_threshold": 0.02,
            "min_fingers": 4,
            "max_palm_distance": 0.18,
        },
    )
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-5.0e-3)
    joint_velocity = RewTerm(
        func=base_mdp.joint_vel_l2,
        weight=-5.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=RIGHT_UPPER_BODY_JOINTS)},
    )


@configclass
class CanTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    success = DoneTerm(
        func=mdp.can_lift_lower_success,
        params={
            "max_place_height": 0.018,
            "max_linear_speed": 0.12,
            "max_angular_speed": 0.60,
        },
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"drop_distance": 0.08})
    pushed_away = DoneTerm(func=mdp.object_pushed_away, params={"max_planar_distance": 0.45})


@configclass
class G1CanGraspEnvCfg(ManagerBasedRLEnvCfg):
    scene: G1CanSceneCfg = G1CanSceneCfg(num_envs=512, env_spacing=2.5, replicate_physics=True)
    actions: CanActionsCfg = CanActionsCfg()
    observations: CanObservationsCfg = CanObservationsCfg()
    events: CanEventsCfg = CanEventsCfg()
    rewards: CanRewardsCfg = CanRewardsCfg()
    terminations: CanTerminationsCfg = CanTerminationsCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(
            bounce_threshold_velocity=0.05,
            friction_correlation_distance=0.00625,
            gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
            gpu_total_aggregate_pairs_capacity=64 * 1024,
        )
        self.viewer.eye = (1.8, -1.8, 1.4)
        self.viewer.lookat = (-0.45, -0.12, 0.82)


@configclass
class G1CanGraspIkEnvCfg(G1CanGraspEnvCfg):
    actions: CanIkActionsCfg = CanIkActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Allow the complete approach, lift, short hold, and controlled return.
        self.episode_length_s = 12.0


def apply_can_curriculum_stage(env_cfg: G1CanGraspEnvCfg, stage: str) -> None:
    """Apply a physics curriculum without changing observations or rewards."""

    if stage not in CAN_CURRICULUM_STAGES:
        raise ValueError(f"Unknown can curriculum stage '{stage}'. Expected one of {tuple(CAN_CURRICULUM_STAGES)}.")
    stage_cfg = CAN_CURRICULUM_STAGES[stage]
    env_cfg.scene.object.spawn.mass_props.mass = stage_cfg["mass"]
    env_cfg.scene.object.spawn.physics_material.static_friction = stage_cfg["static_friction"]
    env_cfg.scene.object.spawn.physics_material.dynamic_friction = stage_cfg["dynamic_friction"]
    env_cfg.events.randomize_object.params["pose_range"].update(stage_cfg["pose_range"])


def apply_can_lift_target(env_cfg: G1CanGraspIkEnvCfg, target_height: float) -> None:
    """Set one consistent arm/object lift target without changing policy dimensions."""

    if target_height <= 0.0:
        raise ValueError(f"Lift target must be positive, got {target_height}.")

    env_cfg.actions.right_palm.target_lift_height = target_height
    env_cfg.rewards.arm_lift_progress.params["target_height"] = target_height
    env_cfg.rewards.lift_success.params["minimal_height"] = 0.88 * target_height
