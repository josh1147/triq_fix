#!/usr/bin/env bash
cd /mnt/workspace/shujunxi/manger_fix1

set +u
source /usr/local/PPU_SDK/envsetup.sh
set -u

export SC2PATH=/mnt/workspace/StarCraftII
export PYTHONUNBUFFERED=1

PY=/mnt/data/RLCourse-CPFS/envs/triq312/bin/python
mkdir -p Log
STAMP=$(date +%Y%m%d_%H%M%S)
MASTER="Log/baselines_MMM2_seed1_${STAMP}.pids"

launch () {
  local gpu="$1"
  local config="$2"
  local tag="$3"
  shift 3
  local run="${tag}_MMM2_seed1_${STAMP}"
  local log="Log/${run}.log"

  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PY" MANGER/src/main.py \
    --config="$config" \
    --env-config=sc2 \
    with \
    env_args.map_name=MMM2 \
    seed=1 \
    name="$run" \
    t_max=5050000 \
    test_interval=20000 \
    log_interval=20000 \
    learner_log_interval=20000 \
    save_model=True \
    save_model_interval=500000 \
    "$@" \
    > "$log" 2>&1 &

  echo $! > "Log/${run}.pid"
  echo "$! GPU=${gpu} ${tag} ${log}" | tee -a "$MASTER"
}

launch 0 qmix  qmix  agent=n_rnn
launch 1 vdn   vdn
launch 2 qtran qtran
launch 3 iql   iql
