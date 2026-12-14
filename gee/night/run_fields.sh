#!/bin/bash
# 목록이 생긴 도시부터 8개씩 밤 온도 편차 지도 만들기. 실행 중 여부는 프로세스로 확인.
# 끝난 도시 = fields/<city>.npz. 목록 ALLDONE 이고 모두 끝나면 FIELDSDONE.
cd /home/woo/GGS50060
while true; do
  running=$(ps -eo args | awk '$2=="gee/night/eco_city_field.py"{print $3}')
  n=$(echo "$running" | grep -c .)
  todo=""
  for f in gee/night/tiles_all/*.csv; do c=$(basename $f .csv)
    [ -e gee/night/fields/$c.npz ] || echo "$running" | grep -qx $c || todo="$todo $c"; done
  for c in $todo; do
    [ $n -ge 8 ] && break
    nohup /home/woo/miniforge3/envs/atm/bin/python gee/night/eco_city_field.py $c > gee/night/fields/$c.log 2>&1 &
    echo "$(date +%H:%M) start $c" >> gee/night/fields/progress.log; n=$((n+1))
  done
  for f in gee/night/fields/*.npz; do c=$(basename $f .npz); grep -q "done $c\$" gee/night/fields/progress.log 2>/dev/null || echo "$(date +%H:%M) $(tail -1 gee/night/fields/$c.log) | done $c" >> gee/night/fields/progress.log; done
  grep -q ALLDONE gee/night/eco_all_cities2.log && [ -z "$todo" ] && [ $n -eq 0 ] && { echo FIELDSDONE >> gee/night/fields/progress.log; exit 0; }
  sleep 60
done
