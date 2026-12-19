#!/usr/bin/env bash
# Offline checks after installing sim_mujoco/requirements.txt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

echo "== Hardware headline-number verification =="
(cd "$ROOT/hardware/servo_characterization" && "$PYTHON" analysis/verify_hardware_numbers.py)

echo "== Simulation unit tests =="
(cd "$ROOT/sim_mujoco" && "$PYTHON" experiments/test_core.py)
