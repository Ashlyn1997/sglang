#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:?usage: $0 MODEL_PATH CUDA_REFERENCE_JSON [REVISION]}"
CUDA_REFERENCE="${2:?pass the JSON generated on CUDA with --cuda-reference}"

if [[ -d "$MODEL_PATH" ]]; then
  if [[ ! -r "$MODEL_PATH/config.json" ]]; then
    printf 'Model directory is missing a readable config.json: %s\n' "$MODEL_PATH" >&2
    exit 2
  fi
elif [[ "$MODEL_PATH" == /* || "$MODEL_PATH" == ./* || "$MODEL_PATH" == ../* ]]; then
  printf 'Model directory not found: %s\n' "$MODEL_PATH" >&2
  exit 2
fi
if [[ ! -f "$CUDA_REFERENCE" || ! -r "$CUDA_REFERENCE" ]]; then
  printf 'CUDA reference JSON not found or unreadable: %s\n' "$CUDA_REFERENCE" >&2
  exit 2
fi

COMPARE_ARGS=(--compare-to "$CUDA_REFERENCE")
if [[ -n "${3:-}" ]]; then
  COMPARE_ARGS+=(--revision "$3")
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
