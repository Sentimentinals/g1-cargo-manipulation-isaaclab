# G1 Beer Crate Manipulation

Unitree G1 fixed-base upper-body manipulation in Isaac Lab.

Goal:

- fixed-base / standing Unitree G1
- upper-body and hand manipulation only
- pick a beer crate from an industrial packing table
- place the crate on a straight conveyor
- avoid the upstream `pick_place` Pink/Pinocchio dependency path until it is stable in the local Isaac Sim setup

## Current Scene

Use the scene configured in Isaac Sim 6:

```text
E:\Heneiken\Demo.usd
```

This is the only project scene. It contains the G1 with Inspire hands, the
World-to-pelvis fixed joint, packing table, dynamic crate, conveyor, and ground
plane.

## Current Training Target

The first RL milestone is intentionally limited to:

```text
detect crate pose -> approach with both hands -> close hands -> lift 15 cm
```

During simulation, detection uses the crate pose from the physics state. This
lets PPO learn manipulation without adding camera noise before grasping works.
The camera/FoundationPose stage comes later for sim-to-real deployment.

The training scene uses a yellow physics-stable crate proxy with the same
approximate size and mass as the crate in `Demo.usd`. `Demo.usd` remains the
presentation scene and is not duplicated into the repository.

## Right-Hand Can Grasp Milestone

A smaller contact-driven task is available for stabilizing the Inspire hand
before returning to the crate:

```text
Isaac-G1-Inspire-Can-Grasp-v0
```

It uses a physics cylinder proxy for a drink can, controls only the right arm
and right Inspire hand, and gates lift success on real contact from the thumb
plus opposing fingers.

Smoke train it headless:

```powershell
E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat `
  scripts\train_grasp_lift.py `
  --task Isaac-G1-Inspire-Can-Grasp-v0 `
  --headless `
  --device cuda:0 `
  --num-envs 128 `
  --max-iterations 1500
```

Open it in Kit after a checkpoint exists:

```powershell
E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat `
  scripts\play_grasp_lift.py `
  --task Isaac-G1-Inspire-Can-Grasp-v0 `
  --viz kit `
  --device cuda:0 `
  --num-envs 1 `
  --real-time
```

## Recommended Learning Pipeline

The main path is imitation-first:

```text
teleoperate demos -> ACT imitation policy -> corrective demos -> RL fine-tune
```

PPO is still available, but it is no longer the first method to rely on for
grasping. PPO can exploit lift reward by pushing the crate upward. ACT learns
the intended finger/arm timing directly from teleoperation.

Record demonstrations with the Kit viewport:

```powershell
cd E:\Heneiken\g1-cargo-manipulation-isaaclab

E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat `
  scripts\teleop_hand_and_arm.py `
  --viz kit `
  --device cuda:0 `
  --record-file datasets\hand_demo_001.hdf5
```

Train the ACT imitation policy:

```powershell
E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat `
  scripts\train_act_policy.py `
  --dataset-dir datasets `
  --device cuda `
  --epochs 200 `
  --chunk-size 16
```

Play the latest ACT checkpoint:

```powershell
E:\Heneiken\IsaacLab-3.0-beta2\_isaac_sim\python.bat `
  scripts\play_act_policy.py `
  --viz kit `
  --device cuda:0 `
  --num-envs 1 `
  --real-time
```

Datasets must be recorded with the current teleop script because ACT training
expects the `policy_obs` and `action` datasets inside the HDF5 file.

## Headless Training

The project now targets the separate Isaac Lab 3.0 beta2 checkout:

```text
E:\Heneiken\IsaacLab-3.0-beta2
```

It is paired with the existing Isaac Sim 6 standalone installation. Run with
Isaac Sim's bundled Python:

```powershell
cd E:\Heneiken\g1-cargo-manipulation-isaaclab

E:\isaac-sim-standalone-6.0.0-windows-x86_64\python.bat `
  scripts\train_grasp_lift.py `
  --headless `
  --device cuda:0 `
  --isaaclab-root E:\Heneiken\IsaacLab-3.0-beta2 `
  --unitree-root E:\Heneiken\unitree_sim_isaaclab `
  --num-envs 512 `
  --max-iterations 2000
```

Start with `512` environments. Increase to `1024` only after GPU memory and
simulation stability are confirmed. Checkpoints are written under:

```text
logs/rsl_rl/g1_crate_grasp_lift/
```

## Current Runtime Target

This project assumes the working cloud setup uses Isaac Sim standalone:

```bash
~/isaacsim/python.sh
```

Do not use the system Python or a random Conda Python for Isaac Lab tasks unless that Python can import Isaac Sim native modules:

```bash
~/isaacsim/python.sh - <<'PY'
import carb
from isaacsim import SimulationApp
print("Isaac Sim Python OK")
PY
```

## Why Not Use The Upstream G1 PickPlace Env Directly?

The upstream Isaac Lab `main` branch includes these environment IDs:

```text
Isaac-PickPlace-FixedBaseUpperBodyIK-G1-Abs-v0
Isaac-PickPlace-Locomanipulation-G1-Abs-v0
```

However, in the current local setup those envs are not imported by default because the package blacklists `pick_place`. When imported manually, the env currently fails inside the Pink IK / Pinocchio stack:

```text
pinocchio -> hpp-fcl -> libhpp-fcl.so undefined symbol
```

For this project, the safer path is to build a local fixed-base G1 cargo manipulation env using Isaac Lab's standard controllers and assets, then add task reward and reset logic incrementally.

## Bring Up Checklist

From the Isaac Lab checkout on RunPod:

```bash
cd ~/Developer/IsaacLab
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_ALLOW_ROOT=1
```

Install Isaac Lab packages into Isaac Sim's Python:

```bash
~/isaacsim/python.sh -m pip install -e source/isaaclab
~/isaacsim/python.sh -m pip install -e source/isaaclab_assets
~/isaacsim/python.sh -m pip install -e source/isaaclab_tasks
~/isaacsim/python.sh -m pip install -e source/isaaclab_rl
~/isaacsim/python.sh -m pip install h5py
```

Run the doctor from this repo:

```bash
~/isaacsim/python.sh /workspace/g1-cargo-manipulation-isaaclab/scripts/doctor_isaac_env.py \
  --isaaclab-root ~/Developer/IsaacLab
```

Run a known-good upstream G1 env first:

```bash
cd ~/Developer/IsaacLab
~/isaacsim/python.sh scripts/environments/random_agent.py \
  --task Isaac-Velocity-Flat-G1-v0 \
  --num_envs 1 \
  --headless
```

## Project Plan

1. Validate Isaac Sim standalone + Isaac Lab import path.
2. Keep a local task separate from upstream `pick_place`.
3. Spawn G1, a cargo box, a table, and a target pose.
4. Start with scripted wrist targets and box pose validation.
5. Replace scripted targets with an upper-body IK action.
6. Add reward/success/reset for training.
