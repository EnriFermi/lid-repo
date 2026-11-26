#!/bin/bash
# after drive.sh (K <= 16): allow K up to 64 for combinations whose se_Z(U) is still > 10%:
# report --kmax 64 -> draws_hi (GPU, draws 16..63) -> exact pass (8 CPU workers), until nothing is pending
cd /home/coder/project/lid-repo/paper/notes/prior_pointiness_20261119/gent_grid_winner
PY="/home/coder/project/lid-repo/.venv/bin/python -B"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
while pgrep -f "at_selected/drive\.sh" > /dev/null || pgrep -f "loss_at_selected.py --stage exact" > /dev/null; do sleep 20; done
for i in 1 2 3 4; do
  $PY loss_at_selected.py --stage report --kmax 64 --kmax-task spiral:16,spaghetti:16 > at_selected/logs/report64_pass$i.log 2>&1
  $PY loss_at_selected.py --stage draws_hi > at_selected/logs/draws_hi_pass$i.log 2>&1 || { echo "draws_hi failed"; break; }
  n=$($PY -c "import loss_at_selected as L; print(sum(not L.epath(*j).exists() for j in L.job_list()))")
  echo "pass64 $i pending $n"
  [ "$n" = "0" ] && break
  $PY loss_at_selected.py --stage exact --workers 8 > at_selected/logs/exact64_pass$i.log 2>&1
done
$PY loss_at_selected.py --stage report --kmax 64 --kmax-task spiral:16,spaghetti:16 > at_selected/logs/report64_final.log 2>&1
echo "driver64 finished"
