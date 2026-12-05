#!/usr/bin/env bash
# ONE environment and ONE set-up for every method and experiment (user request, 2026-12-05).
#   conda env `bcsi`, Python 3.10, torch 2.6.0+cu124, flash-attn 2.7.4.post1, pins in env/requirements.txt.
# Same simulator for all methods: Q-Barrier's vendored safety-gymnasium (622d9b9) + MuJoCo 2.3.3.
# third_party/ and the FCSRL root are READ-ONLY: upstream code runs from writable copies in work/, nothing is
# pip-installed in editable mode from them, and PYTHONDONTWRITEBYTECODE=1 is set in the env (no __pycache__ writes).
# SCARED and Q-Barrier each ship a MODIFIED `amago`; neither is installed - each process gets its own on PYTHONPATH
# (bcsi.envs.standard.upstream / upstream_launch). Re-running is safe: existing work/ copies are not overwritten.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"; WORK="$ROOT/work"; ENV=bcsi
CONDA="${CONDA_EXE:-$HOME/miniconda3/bin/conda}"

mkdir -p "$WORK"
for r in q-barrier SCARED constrained-meta-rl-locomotion; do
  [ -e "$WORK/$r" ] || cp -a "$TP/$r" "$WORK/$r"
done

if ! "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV"; then
  "$CONDA" create -y -n "$ENV" python=3.10 pip
fi
PY="$("$CONDA" run -n "$ENV" python -c 'import sys; print(sys.executable)')"
"$CONDA" env config vars set -n "$ENV" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl TORCHDYNAMO_DISABLE=1 >/dev/null

"$PY" -m pip install -U pip
"$PY" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$PY" -m pip install -r "$ROOT/env/requirements.txt"
# FlashAttention 2 (SCARED/AMAGO default attention): official PREBUILT wheel for torch 2.6 / cu12 / cp310 / no cxx11 ABI
# (installing by version name triggers a source build that needs a CUDA toolkit; only the driver is required here)
"$PY" -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
# simulator: NON-editable install from the work copy (no files written into third_party/)
"$PY" -m pip install --no-deps "$WORK/q-barrier/vendor/safety-gymnasium"
echo "done: $PY"
