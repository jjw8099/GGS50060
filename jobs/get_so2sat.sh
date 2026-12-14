#!/bin/bash
#SBATCH -J so2sat_dl
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -n 2
#SBATCH --mem=8G
#SBATCH -t 06:00:00
#SBATCH --comment="field=ees;appl=misc"
#SBATCH -o /scratch/e1954a04/GGS50060/logs/so2sat_dl_%j.out
# So2Sat LCZ42 (TUM mediaTUM 1483140) 내려받기: 작은 파일 먼저, 큰 학습 파일은 마지막
set -u
cd /scratch/e1954a04/GGS50060/data
BASE="https://dataserv.ub.tum.de/s/m1483140/download?path=%2F&files="
for f in testing.h5 validation.h5 training.h5; do
  echo "[$(date '+%F %T')] start $f"
  # -C - : 끊기면 이어 받기
  curl -sS -L --retry 5 --retry-delay 30 -C - -o "$f" "${BASE}${f}"
  echo "[$(date '+%F %T')] done  $f  exit=$?  $(ls -l "$f" | awk '{print $5}') bytes"
done
ls -l
