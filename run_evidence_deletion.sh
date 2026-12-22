#!/usr/bin/env bash
#SBATCH --job-name=fg-delete
#SBATCH --account=def-lsigal
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_3g.40gb:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=fg-delete-%j.out
set -euo pipefail
# Invoke from the directory containing this script and the notebook.
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export SCRATCH="${SCRATCH:-/scratch/$USER}"
export QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-$SCRATCH/models/Qwen3-VL-8B-Instruct}"
export FG_OUTPUT_DIR="${FG_OUTPUT_DIR:-$SCRATCH/results/evidence_deletion_v4}"
export FG_NUM_SAMPLES="${1:-3}"
export FG_BACKEND="${FG_BACKEND:-qwen}"
export FG_RUN="${FG_RUN:-1}"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ ! -f 02_evidence_deletion_ready.ipynb ]]; then
  echo 'Run from the directory containing 02_evidence_deletion_ready.ipynb.' >&2; exit 1
fi
PYTHON="${QWEN_PYTHON:-$HOME/qwen_env/bin/python}"
if [[ ! -x "$PYTHON" ]]; then echo "Python environment not found: $PYTHON" >&2; exit 1; fi
if [[ "$FG_BACKEND" == qwen && "$FG_RUN" == 1 ]]; then
  nvidia-smi
fi
if [[ -z "${CUB_DIR:-}" ]]; then
  for p in "$SCRATCH/CUB_200_2011" "$SCRATCH/datasets/CUB_200_2011/CUB_200_2011" "$SCRATCH/datasets/CUB_200_2011" "$PWD/datasets/CUB_200_2011/CUB_200_2011" "$PWD/datasets/CUB_200_2011" "$PWD/CUB_200_2011"; do
    if [[ -f "$p/images.txt" && -d "$p/images" ]]; then export CUB_DIR="$p"; break; fi
  done
fi
if [[ -z "${CUB_DIR:-}" || ! -f "$CUB_DIR/images.txt" ]]; then
  echo 'CUB dataset not found. Set CUB_DIR to extracted directory containing images.txt and images/ before submitting.' >&2; exit 1
fi
printf 'Python: %s\nCUB: %s\nOutput: %s\nSamples: %s\n' "$PYTHON" "$CUB_DIR" "$FG_OUTPUT_DIR" "$FG_NUM_SAMPLES"
"$PYTHON" -u -c 'import json;n=json.load(open("02_evidence_deletion_ready.ipynb"));g={"__name__":"__main__"};[(print(f"Executing cell {i}",flush=True),exec(compile("".join(c["source"]),f"cell-{i}","exec"),g)) for i,c in enumerate(n["cells"]) if c["cell_type"]=="code"]'
