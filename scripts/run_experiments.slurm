#!/bin/bash
#SBATCH --job-name=comp664_tomato
#SBATCH --partition=gpu
#SBATCH --qos=gpu_access
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -e

module purge
module load python/3.12.4

WORK_DIR=/work/users/e/b/ebonsall/comp664
source $WORK_DIR/venv/bin/activate
export TORCH_HOME=$WORK_DIR/torch_cache

cd ~/comp664-plant-disease-cnn

python src/train.py \
  --mode baseline \
  --data-root $WORK_DIR/data \
  --checkpoint-dir $WORK_DIR/checkpoints \
  --results-dir results

python src/train.py \
  --mode augmented \
  --data-root $WORK_DIR/data \
  --checkpoint-dir $WORK_DIR/checkpoints \
  --results-dir results
