#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?usage: $0 MODEL_PATH {CUDA_REFERENCE_JSON | --nvidia-model-card README.md} [REVISION]}"
shift
if [[ "${1:-}" == --nvidia-model-card ]]; then
  REFERENCE_FLAG="$1"
  shift
else
  REFERENCE_FLAG=--compare-to
fi
REFERENCE_PATH="${1:?pass the CUDA reference JSON or NVIDIA model card path}"
shift

if [[ -d "$MODEL_PATH" ]]; then
  if [[ ! -r "$MODEL_PATH/config.json" ]]; then
    printf 'Model directory is missing a readable config.json: %s\n' "$MODEL_PATH" >&2
    exit 2
  fi
elif [[ "$MODEL_PATH" == /* || "$MODEL_PATH" == ./* || "$MODEL_PATH" == ../* ]]; then
  printf 'Model directory not found: %s\n' "$MODEL_PATH" >&2
  exit 2
fi
if [[ ! -f "$REFERENCE_PATH" || ! -r "$REFERENCE_PATH" ]]; then
  printf 'Reference file not found or unreadable: %s\n' "$REFERENCE_PATH" >&2
  exit 2
fi

COMPARE_ARGS=("$REFERENCE_FLAG" "$REFERENCE_PATH")
if [[ -n "${1:-}" ]]; then
  COMPARE_ARGS+=(--revision "$1")
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SGLANG_REPO:-$SCRIPT_DIR/../..}" && pwd)"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

npu-smi info | tee "$SCRIPT_DIR/npu-smi.txt"
git -C "$ROOT" rev-parse HEAD | tee "$SCRIPT_DIR/sglang-revision.txt"
git -C "$ROOT" diff HEAD > "$SCRIPT_DIR/sglang.patch"
SGLANG_REPO="$ROOT" bash "$SCRIPT_DIR/../test_nemotron3_npu.sh" \
  2>&1 | tee "$SCRIPT_DIR/nemotron3_npu_tests.log"

status=0
for fia in 0 1; do
  echo "=== ASCEND_USE_FIA=$fia ==="
  ASCEND_USE_FA=0 ASCEND_USE_FIA="$fia" \
    python3 "$SCRIPT_DIR/check_nemotron3_npu_accuracy.py" "$MODEL_PATH" \
    "${COMPARE_ARGS[@]}" \
    --output "$SCRIPT_DIR/nemotron3_npu_accuracy_fia${fia}.json" || status=1
done
exit "$status"
