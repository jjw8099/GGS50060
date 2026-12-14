#!/bin/bash
#SBATCH -J lcz_prep
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH --comment="field=ees;appl=misc"
#SBATCH -o /scratch/e1954a04/GGS50060/logs/prep_%j.out
# h5 -> Sentinel-2 float32 npy. 사용: sbatch prep_s2.sh [split ...]  (기본: testing validation training)
source ~/ggs-venv/env.sh
cd /scratch/e1954a04/GGS50060/code
python -u prep_s2.py --data /scratch/e1954a04/GGS50060/data --out /scratch/e1954a04/GGS50060/prep --splits ${@:-testing validation training}
ls -l /scratch/e1954a04/GGS50060/prep
