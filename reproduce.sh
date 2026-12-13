#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash reproduce.sh <task-data-directory> <work-directory>" >&2
  exit 2
fi

source_dir="$(cd "$1" && pwd)"
mkdir -p "$2"
work_dir="$(cd "$2" && pwd)"
code_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python="${PYTHON:-python}"
device="${AVITO_DEVICE:-cpu}"
threads="${AVITO_THREADS:-4}"

for file in train.csv.gz test.csv.gz sample_submission.csv pack_submission.py; do
  if [[ ! -f "$source_dir/$file" ]]; then
    echo "Missing task file $source_dir/$file" >&2
    exit 2
  fi
done

"$python" "$code_dir/prepare_features.py" --train "$source_dir/train.csv.gz" \
  --test "$source_dir/test.csv.gz" --output "$work_dir/features" --include-inactive

components="$work_dir/first_level"
"$python" "$code_dir/train_first_level.py" --features "$work_dir/features" \
  --output "$components" --template "$source_dir/sample_submission.csv" \
  --device "$device" --threads "$threads"

"$python" "$code_dir/fit_pairwise.py" --train-features "$work_dir/features/train_features.parquet" \
  --oof-anchor "$components/teacher_oof.csv" --test-features "$work_dir/features/test_features.parquet" \
  --test-anchor "$components/v3.csv" --output "$work_dir/pair_delta.npy" --threads "$threads"

"$python" "$code_dir/assemble_temporal.py" --tabular "$components/base.csv" \
  --neural "$components/nn_a.npy" "$components/nn_b.npy" --plr "$components/plr.npy" \
  --market "$components/market.npy" --pctr-pretrain "$components/pctr_pretrain.npy" \
  --output "$work_dir/v6.csv"

"$python" "$code_dir/assemble_anchor.py" --base "$work_dir/v6.csv" \
  --snapshots "$components"/market_{71,191,231,433}.npy --pair-delta "$work_dir/pair_delta.npy" \
  --output "$work_dir/v8.csv"

"$python" "$code_dir/rank.py" --test "$source_dir/test.csv.gz" --anchor "$work_dir/v8.csv" \
  --output "$work_dir/submission.csv" --cache-dir "$work_dir/relevance_cache" --device "$device"

"$python" "$source_dir/pack_submission.py" "$work_dir/submission.csv" \
  --candidates "$source_dir/test.csv.gz" --output "$work_dir/submission-top10.txt"
"$python" "$code_dir/verify.py" --scores "$work_dir/submission.csv" \
  --packed "$work_dir/submission-top10.txt" --template "$source_dir/sample_submission.csv"

"$python" "$code_dir/rerank_supply.py" --anchor "$work_dir/submission.csv" --test "$source_dir/test.csv.gz" --output "$work_dir/v10/submission.csv"
"$python" "$source_dir/pack_submission.py" "$work_dir/v10/submission.csv" --candidates "$source_dir/test.csv.gz" --output "$work_dir/v10/submission-top10.txt"
"$python" "$code_dir/verify.py" --scores "$work_dir/v10/submission.csv" --packed "$work_dir/v10/submission-top10.txt" --template "$source_dir/sample_submission.csv"
