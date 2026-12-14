#!/bin/bash
#SBATCH -J lcz_train
#SBATCH -p amd_a100nv_8
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH --comment="field=ees;appl=misc"
#SBATCH -o /scratch/e1954a04/GGS50060/logs/train_%x_%j.out
# 사용 예:
#   sbatch -J base train_gpu.sh --tag base              (논문 재현: MF depth17 dim16, CE)
#   sbatch -J wce  train_gpu.sh --tag wce  --loss wce           (논문 표 V 클래스 가중치)
# 파티션을 바꾸려면: sbatch -p cas_v100_4 ... (V100) 
source ~/ggs-venv/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
cd /scratch/e1954a04/GGS50060/code
python -u train_lcz.py --prep /scratch/e1954a04/GGS50060/prep --out /scratch/e1954a04/GGS50060/models "$@"
