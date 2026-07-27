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
parser.add_argument(
    "--lift-target-height",
    type=float,
    default=None,
    help="Override the IK can lift distance in meters (for example 0.25 for chest height).",
)
parser.add_argument("--zero-policy", action="store_true", help="Evaluate the deterministic grasp prior without PPO residuals.")
parser.add_argument("--sweep-middle", action="store_true", help="Sweep the middle-finger residual across environments.")
parser.add_argument(
    "--sweep-hand-motor",
    type=int,
    choices=range(6),
    default=None,
    metavar="INDEX",
    help="Sweep one RH56 motor residual (0=pinky, 1=ring, 2=middle, 3=index, 4=thumb pitch, 5=thumb yaw).",
)
parser.add_argument(
    "--sweep-finger-flex",
    action="store_true",
    help="Sweep the four opposing-finger motor residuals together.",
)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--num-envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=3000, help="Number of policy steps to play. Use 0 to run until Ctrl+C.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--real-time", action="store_true", help="Slow playback to simulation step time.")
parser.add_argument(
    "--fixed-object",
    action="store_true",
    help="Use the nominal horizontal object pose without position or angle noise.",
)
parser.add_argument(
    "--report-evaluation",
    action="store_true",
    help="Report first-success rate and timing for the current vectorized rollout.",
)
parser.add_argument(
    "--curriculum-stage",
    choices=("easy", "medium", "full"),
    default="full",
    help="Can mass, friction, and reset-pose curriculum used for evaluation.",
)

_sanitize_windows_dll_search_path()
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
    from g1_cargo_manipulation import mdp as task_mdp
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
    if args.lift_target_height is not None:
        if task_id != CAN_IK_TASK_ID:
            raise ValueError("--lift-target-height is only supported by the IK can task.")
        apply_can_lift_target(env_cfg, args.lift_target_height)
    if task_id in (CAN_TASK_ID, CAN_IK_TASK_ID):
        agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_{args.curriculum_stage}"
        if args.lift_target_height is not None:
            target_cm = round(100.0 * args.lift_target_height)
            agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_lift_{target_cm}cm"
        agent_cfg.experiment_name = f"{agent_cfg.experiment_name}_tray"

    default_log_root = PROJECT_ROOT / "logs" / "rsl_rl" / agent_cfg.experiment_name
    checkpoint = None if (
        args.zero_policy
        or args.sweep_middle
        or args.sweep_finger_flex
        or args.sweep_hand_motor is not None
    ) else (
        args.checkpoint.resolve() if args.checkpoint else _latest_checkpoint(default_log_root)
    )

    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.sim.device = args.device
    if args.fixed_object and getattr(env_cfg.events, "randomize_object", None) is not None:
        pose_range = env_cfg.events.randomize_object.params["pose_range"]
        pose_range.update({"x": (0.0, 0.0), "y": (0.0, 0.0), "pitch": (1.5708, 1.5708), "yaw": (0.0, 0.0)})

    agent_cfg.device = args.device
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, metadata.version("rsl-rl-lib"))

    print(f"[INFO] Task: {task_id}")
    print(f"[INFO] Checkpoint: {checkpoint or 'none (zero residual policy)'}")
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}")
    print(f"[INFO] Fixed object pose: {args.fixed_object}")
    print(f"[INFO] Visualizer: {args.visualizer}")
    if task_id in (CAN_TASK_ID, CAN_IK_TASK_ID):
        print(f"[INFO] Curriculum stage: {args.curriculum_stage}")
    if args.lift_target_height is not None:
        print(f"[INFO] Lift target: {args.lift_target_height:.3f} m")

    env = gym.make(task_id, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if (
        args.zero_policy
        or args.sweep_middle
        or args.sweep_finger_flex
        or args.sweep_hand_motor is not None
    ):
        action_dim = env.action_space.shape[-1]
        sweep_values = torch.linspace(-1.0, 1.0, env.unwrapped.num_envs, device=env.unwrapped.device)

        def policy(observations):
            actions = torch.zeros((env.unwrapped.num_envs, action_dim), device=env.unwrapped.device)
            if args.sweep_middle:
                actions[:, 8] = sweep_values
            if args.sweep_finger_flex:
                actions[:, 6:10] = sweep_values.unsqueeze(1)
            if args.sweep_hand_motor is not None:
                actions[:, 6 + args.sweep_hand_motor] = sweep_values
            return actions
    else:
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)

    obs = env.get_observations()
    dt = env.unwrapped.step_dt
    step_count = 0
    first_success_step = torch.full(
        (env.unwrapped.num_envs,), -1, dtype=torch.long, device=env.unwrapped.device
    )
    episode_finished = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    min_palm_distance = torch.full((env.unwrapped.num_envs,), torch.inf, device=env.unwrapped.device)
    max_contact_count = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    contact_seen = torch.zeros((env.unwrapped.num_envs, 5), dtype=torch.bool, device=env.unwrapped.device)
    min_fingertip_distance = torch.full((env.unwrapped.num_envs, 5), torch.inf, device=env.unwrapped.device)
    thumb_contact_seen = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    grasp_latched_seen = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    first_contact_step = torch.full(
        (env.unwrapped.num_envs,), -1, dtype=torch.long, device=env.unwrapped.device
    )
    first_latch_step = torch.full(
        (env.unwrapped.num_envs,), -1, dtype=torch.long, device=env.unwrapped.device
    )
    max_lift_height = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    initial_palm_z = task_mdp._right_hand_position(env.unwrapped)[:, 2].clone()
    max_palm_lift = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    max_latched_steps = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    max_assist_force = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    max_phase_step = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    max_arm_lift_from_latch = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    palm_xy_at_latch = torch.zeros((env.unwrapped.num_envs, 2), device=env.unwrapped.device)
    lift_origin_captured = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    max_palm_lateral_drift = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
    termination_seen = {
        name: torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        for name in ("success", "dropped", "pushed_away")
    }
    latch_geometry = torch.zeros((env.unwrapped.num_envs, 5, 3), device=env.unwrapped.device)
    latch_geometry_captured = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
    while args.steps == 0 or step_count < args.steps:
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
            if args.report_evaluation:
                success = env.unwrapped.termination_manager.get_term("success")
                first_success_step[(~episode_finished) & success] = step_count
                active = ~episode_finished
                palm_distance = torch.linalg.vector_norm(task_mdp.right_palm_to_object(env.unwrapped), dim=1)
                contact_forces = task_mdp.right_hand_contact_forces(env.unwrapped)
                contact_state = contact_forces > 0.02
                fingertip_distance = torch.linalg.vector_norm(
                    task_mdp.right_fingertip_to_object(env.unwrapped).reshape(env.unwrapped.num_envs, 5, 3), dim=2
                )
                lift_height = task_mdp.object_lift_height(env.unwrapped)
                palm_action = env.unwrapped.action_manager.get_term("right_palm")
                for name, seen in termination_seen.items():
                    seen[active] |= env.unwrapped.termination_manager.get_term(name)[active]
                palm_lift = task_mdp._right_hand_position(env.unwrapped)[:, 2] - initial_palm_z
                min_palm_distance[active] = torch.minimum(min_palm_distance[active], palm_distance[active])
                max_contact_count[active] = torch.maximum(
                    max_contact_count[active], torch.sum(contact_state[active].float(), dim=1)
                )
                first_contact = active & (first_contact_step < 0) & torch.any(contact_state, dim=1)
                first_contact_step[first_contact] = step_count
                thumb_contact_seen[active] |= contact_state[active, 0]
                contact_seen[active] |= contact_state[active]
                min_fingertip_distance[active] = torch.minimum(
                    min_fingertip_distance[active], fingertip_distance[active]
                )
                max_lift_height[active] = torch.maximum(max_lift_height[active], lift_height[active])
                max_palm_lift[active] = torch.maximum(max_palm_lift[active], palm_lift[active])
                max_latched_steps[active] = torch.maximum(
                    max_latched_steps[active], palm_action._grasp_settle_steps[active].float()
                )
                max_phase_step[active] = torch.maximum(max_phase_step[active], palm_action._phase_step[active].float())
                latched_active = active & palm_action._grasp_latched
                max_arm_lift_from_latch[latched_active] = torch.maximum(
                    max_arm_lift_from_latch[latched_active],
                    (
                        task_mdp._right_hand_position(env.unwrapped)[latched_active, 2]
                        - palm_action._lift_origin_w[latched_active, 2]
                    ),
                )
                max_assist_force[active] = torch.maximum(
                    max_assist_force[active],
                    torch.linalg.vector_norm(palm_action._assist_force_w[active], dim=1),
                )
                newly_latched = active & palm_action._grasp_latched & (~latch_geometry_captured)
                if torch.any(newly_latched):
                    first_latch_step[newly_latched] = step_count
                    latch_geometry[newly_latched] = -task_mdp.right_fingertip_to_object(env.unwrapped).reshape(
                        env.unwrapped.num_envs, 5, 3
                    )[newly_latched]
                    latch_geometry_captured[newly_latched] = True
                lift_ready = (
                    active
                    & palm_action._grasp_latched
                    & (palm_action._grasp_settle_steps >= palm_action.cfg.grasp_settle_steps)
                    & (~lift_origin_captured)
                )
                if torch.any(lift_ready):
                    palm_xy_at_latch[lift_ready] = task_mdp._right_hand_position(env.unwrapped)[lift_ready, :2]
                    lift_origin_captured[lift_ready] = True
                lateral_drift = torch.linalg.vector_norm(
                    task_mdp._right_hand_position(env.unwrapped)[:, :2] - palm_xy_at_latch,
                    dim=1,
                )
                lift_active = latched_active & lift_origin_captured
                max_palm_lateral_drift[lift_active] = torch.maximum(
                    max_palm_lateral_drift[lift_active],
                    lateral_drift[lift_active],
                )
                grasp_latched_seen[active] |= palm_action._grasp_latched[active]
                episode_finished |= dones.bool()
            if hasattr(policy, "reset"):
                policy.reset(dones)
        step_count += 1
        if args.real_time:
            sleep_time = dt - (time.time() - start_time)
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    if args.report_evaluation:
        success_mask = first_success_step >= 0
        success_times = (first_success_step[success_mask].float() + 1.0) * dt
        in_target_window = success_times[(success_times >= 3.0) & (success_times <= 7.0)]
        success_count = int(success_mask.sum().item())
        target_count = int(in_target_window.numel())
        total = env.unwrapped.num_envs
        print(f"[EVAL] successes={success_count}/{total} ({success_count / total:.1%})")
        print(f"[EVAL] successes_3_to_7s={target_count}/{total} ({target_count / total:.1%})")
        if success_count:
            print(
                "[EVAL] first_success_s="
                f"min={success_times.min().item():.2f}, "
                f"median={success_times.median().item():.2f}, "
                f"max={success_times.max().item():.2f}"
            )
        latched_mask = first_latch_step >= 0
        if torch.any(latched_mask):
            latch_times = (first_latch_step[latched_mask].float() + 1.0) * dt
            contact_to_latch = (
                first_latch_step[latched_mask] - first_contact_step[latched_mask]
            ).float() * dt
            print(
                "[EVAL] latch_timing_s="
                f"first_contact_to_latch_mean={contact_to_latch.mean().item():.2f}, "
                f"episode_start_to_latch_mean={latch_times.mean().item():.2f}"
            )
        print(
            "[EVAL] diagnostics="
            f"min_palm_distance_mean={min_palm_distance.mean().item():.4f}, "
            f"thumb_contact_seen={thumb_contact_seen.float().mean().item():.1%}, "
            f"three_finger_contact_seen={(max_contact_count >= 3).float().mean().item():.1%}, "
            f"five_finger_contact_seen={(max_contact_count >= 5).float().mean().item():.1%}, "
            f"grasp_latched_seen={grasp_latched_seen.float().mean().item():.1%}, "
            f"max_lift_height_mean={max_lift_height.mean().item():.4f}, "
            f"max_palm_lift_mean={max_palm_lift.mean().item():.4f}, "
            f"max_latched_steps_mean={max_latched_steps.mean().item():.1f}, "
            f"max_phase_step_mean={max_phase_step.mean().item():.1f}, "
            f"max_arm_lift_from_latch_mean={max_arm_lift_from_latch.mean().item():.4f}, "
            f"max_palm_lateral_drift_mean={max_palm_lateral_drift.mean().item():.4f}, "
            f"max_assist_force_mean={max_assist_force.mean().item():.2f}"
        )
        print(
            "[EVAL] terminations_seen="
            + ", ".join(f"{name}={seen.float().mean().item():.1%}" for name, seen in termination_seen.items())
        )
        palm_action = env.unwrapped.action_manager.get_term("right_palm")
        object_z = task_mdp._torch(env.unwrapped.scene["object"].data.root_pos_w)[:, 2]
        final_arm_lift = (
            task_mdp._right_hand_position(env.unwrapped)[:, 2]
            - palm_action._lift_origin_w[:, 2]
        )
        success_params = env_cfg.terminations.success.params
        if "minimal_height" in success_params:
            direct_success = task_mdp.can_contact_lift_success(
                env.unwrapped,
                minimal_height=success_params["minimal_height"],
                force_threshold=0.02,
                min_fingers=3,
                max_palm_distance=0.18,
                min_lift_quality=0.04,
            )
        else:
            direct_success = task_mdp.can_lift_lower_success(
                env.unwrapped,
                max_place_height=success_params["max_place_height"],
                max_linear_speed=success_params["max_linear_speed"],
                max_angular_speed=success_params["max_angular_speed"],
            )
        print(
            "[EVAL] carry_state="
            f"support_z_mean={palm_action._object_support_z.mean().item():.4f}, "
            f"latch_z_mean={palm_action._object_latch_pos_w[:, 2].mean().item():.4f}, "
            f"lift_distance_mean={palm_action._lift_distance.mean().item():.4f}, "
            f"motion_phase_mean={palm_action._motion_phase.float().mean().item():.1f}, "
            f"object_z_mean={object_z.mean().item():.4f}, "
            f"final_arm_lift_mean={final_arm_lift.mean().item():.4f}, "
            f"direct_success={direct_success.float().mean().item():.1%}"
        )
        print(f"[EVAL] contact_seen_per_finger={contact_seen.float().mean(dim=0).tolist()}")
        print(f"[EVAL] min_fingertip_distance_mean={min_fingertip_distance.mean(dim=0).tolist()}")
        if torch.any(latch_geometry_captured):
            first_latched = int(torch.nonzero(latch_geometry_captured, as_tuple=False)[0].item())
            print(f"[EVAL] fingertip_delta_at_latch={latch_geometry[first_latched].tolist()}")
        if args.sweep_middle or args.sweep_finger_flex or args.sweep_hand_motor is not None:
            motor_index = "0:4" if args.sweep_finger_flex else (2 if args.sweep_middle else args.sweep_hand_motor)
            print(f"[EVAL] hand_motor_index={motor_index}")
            print(f"[EVAL] hand_motor_sweep_values={sweep_values.tolist()}")
            print(f"[EVAL] success_by_sweep={success_mask.tolist()}")
            print(f"[EVAL] max_lift_height_by_sweep={max_lift_height.tolist()}")

    env.close()
except BaseException:
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
