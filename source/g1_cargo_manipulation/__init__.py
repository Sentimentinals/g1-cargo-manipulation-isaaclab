"""Gym registration for local G1 Inspire manipulation tasks."""

import gymnasium as gym

TASK_ID = "Isaac-G1-Inspire-Crate-Grasp-Lift-v0"
CAN_TASK_ID = "Isaac-G1-Inspire-Can-Grasp-v0"
CAN_IK_TASK_ID = "Isaac-G1-Inspire-Can-Grasp-IK-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "g1_cargo_manipulation.env_cfg:G1CrateGraspLiftEnvCfg",
        "rsl_rl_cfg_entry_point": "g1_cargo_manipulation.ppo_cfg:G1CrateLiftPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id=CAN_TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "g1_cargo_manipulation.env_cfg:G1CanGraspEnvCfg",
        "rsl_rl_cfg_entry_point": "g1_cargo_manipulation.ppo_cfg:G1CanGraspPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id=CAN_IK_TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "g1_cargo_manipulation.env_cfg:G1CanGraspIkEnvCfg",
        "rsl_rl_cfg_entry_point": "g1_cargo_manipulation.ppo_cfg:G1CanGraspIkPPORunnerCfg",
    },
    disable_env_checker=True,
)
