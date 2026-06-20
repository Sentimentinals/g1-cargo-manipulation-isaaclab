# G1 Cargo Manipulation Isaac Lab

Private project scaffold for Unitree G1 upper-body manipulation in Isaac Lab.

Goal:

- fixed-base / standing Unitree G1
- upper-body and hand manipulation only
- pick, lift, move, and place a cargo box within arm reach
- avoid the upstream `pick_place` Pink/Pinocchio dependency path until it is stable in the local Isaac Sim setup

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

