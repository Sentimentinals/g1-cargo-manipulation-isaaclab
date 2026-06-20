#!/usr/bin/env bash
set -euo pipefail

ISAACSIM_PYTHON="${ISAACSIM_PYTHON:-$HOME/isaacsim/python.sh}"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-$HOME/Developer/IsaacLab}"

export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"

cd "$ISAACLAB_ROOT"
"$ISAACSIM_PYTHON" scripts/environments/random_agent.py \
  --task Isaac-Velocity-Flat-G1-v0 \
  --num_envs 1 \
  --headless

