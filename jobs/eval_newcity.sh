#!/bin/bash
#SBATCH -J newcity
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH --comment="field=ees;appl=misc"
#SBATCH -o /scratch/e1954a04/GGS50060/logs/newcity_%j.out
# 사용 예: sbatch eval_newcity.sh base
source ~/ggs-venv/env.sh
cd /scratch/e1954a04/GGS50060/code
python -u eval_newcity.py --model /scratch/e1954a04/GGS50060/models/${1:-base} --new /scratch/e1954a04/GGS50060/new_cities
