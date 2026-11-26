#!/bin/bash
# exact-posterior passes until no job is pending: report (decides K) -> exact pass (8 CPU workers)
cd /home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner
PY="/home/coder/project/lid-repo/.venv/bin/python -B"
export PYTHONDONTWRITEBYTECODE=1
while pgrep -f "loss_at_selected.py --stage exact" > /dev/null; do sleep 20; done
for i in 2 3 4 5 6 7; do
  $PY loss_at_selected.py --stage report > at_selected/logs/report_pass$i.log 2>&1
  n=$($PY -c "import loss_at_selected as L; print(sum(not L.epath(*j).exists() for j in L.job_list()))")
  echo "pass $i pending $n"
  [ "$n" = "0" ] && break
  $PY loss_at_selected.py --stage exact --workers 8 > at_selected/logs/exact_pass$i.log 2>&1
done
$PY loss_at_selected.py --stage report > at_selected/logs/report_final.log 2>&1
echo "driver finished"
