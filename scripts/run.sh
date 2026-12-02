#!/usr/bin/env bash
set -euo pipefail

if [[ $# -eq 1 && "$1" == "--help" ]]; then
  printf '%s\n' 'Usage: ISTAD_DATA_ROOT=/path/to/datasets bash scripts/run.sh DATASET GPU_OR_CPU SEED train|eval'
  exit 0
fi
if [[ $# -ne 4 ]]; then
  printf '%s\n' 'Expected DATASET GPU_OR_CPU SEED train|eval. See --help.' >&2
  exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$1" in
  PSM) files=(train.csv test.csv test_label.csv) ;;
  SMD) files=(SMD_train.npy SMD_test.npy SMD_test_label.npy) ;;
  SWAT) files=(swat_train2.csv swat2.csv) ;;
  EXATHLON) files=(Exathlon_train.npy Exathlon_test.npy Exathlon_test_label.npy) ;;
  *) printf 'Unknown dataset: %s\n' "$1" >&2; exit 2 ;;
esac
if [[ ! "$2" =~ ^([0-9]+|cpu)$ || ! "$3" =~ ^[0-9]+$ || ! "$4" =~ ^(train|eval)$ ]]; then
  printf '%s\n' 'Use a GPU index or cpu, an integer seed, and train or eval.' >&2
  exit 2
fi
data_root="${ISTAD_DATA_ROOT:?Set ISTAD_DATA_ROOT to the parent of the dataset folders}"
data_root="$(cd "$data_root" && pwd)"
for file in "${files[@]}"; do
  if [[ ! -r "$data_root/$1/$file" ]]; then
    printf 'Missing dataset input: %s\n' "$data_root/$1/$file" >&2
    exit 2
  fi
done

checkpoint_root="${ISTAD_CHECKPOINT_ROOT:-$root/runs/checkpoints}"
score_root="${ISTAD_RESULT_ROOT:-$root/runs/scores}"
mkdir -p "$checkpoint_root" "$score_root"
export ISTAD_DATA_ROOT="$data_root"
export ISTAD_CHECKPOINT_ROOT="$(cd "$checkpoint_root" && pwd)"
export ISTAD_RESULT_ROOT="$(cd "$score_root" && pwd)"
exec bash "$root/code/ISTAD/scripts/anomaly_detection/ISTAD_v4_hgat_integrated.sh" "$@"
