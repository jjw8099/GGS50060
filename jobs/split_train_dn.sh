#!/bin/bash
#SBATCH -J lcz_splitdn
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --mem=24G
#SBATCH -t 02:00:00
#SBATCH --comment="field=ees;appl=misc"
#SBATCH -o /scratch/e1954a04/GGS50060/logs/splitdn_%j.out
# 학습, 검증, 시험 자료를 uint16 DN 조각(20000장)으로 (구글 드라이브용)
R=/scratch/e1954a04/GGS50060
source ~/ggs-venv/env.sh
cd $R/code
python -u split_train_dn.py $R $R/drive_dn
