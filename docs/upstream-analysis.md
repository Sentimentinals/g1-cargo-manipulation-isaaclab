# Upstream G1 PickPlace Analysis

Upstream file of interest:

- `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/fixed_base_upper_body_ik_g1_env_cfg.py`
- `source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/locomanipulation_g1_env_cfg.py`

The fixed-base env is closest to this project because the robot base is fixed and the task focuses on upper-body IK.

The locomanipulation env is broader than this project because it combines lower-body balancing / locomotion and upper-body manipulation.

## Current Blocker

The official `pick_place` package imports:

```python
from isaaclab_tasks.manager_based.locomanipulation.pick_place.configs.pink_controller_cfg import ...
```

That path imports Isaac Lab Pink IK / Pinocchio dependencies. In the current RunPod + Isaac Sim 4.5 standalone setup, manually importing the task fails with a native library conflict:

```text
ImportError: ... libhpp-fcl.so: undefined symbol ...
```

The official package root also blacklists `pick_place` from auto-import. This is why `scripts/environments/list_envs.py` lists G1 velocity envs but not the G1 PickPlace envs.

## Local Design Decision

Do not patch upstream Pinocchio / HPP-FCL in-place.

Instead:

- keep a private project repo
- build a local G1 cargo manipulation task
- use stable Isaac Lab primitives first
- avoid Pink IK until the dependency stack is known-good

This reduces the risk of breaking the already-working Isaac Sim standalone install.

