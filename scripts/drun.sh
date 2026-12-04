#!/usr/bin/env bash
# drun.sh <cpus> <python args...>: one ephemeral container (label swarm.plan=1, nice 19, GPU) for the baselines
cd "$(dirname "$0")/.."
C=$1; shift
exec docker run --rm --label swarm.plan=1 --gpus all --cpus "$C" --shm-size 4g -u "$(id -u):$(id -g)" \
  -v "$(pwd)":/work -v "$(pwd)/swarm_sim/maps":/maps:ro -w /work \
  -e SWARM_MAPS=/maps -e SWARM_CACHE=/work/.cache -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  -e HOME=/work/.cache/home -e SWARM_SLOTS=auction grp-swarm/swarmvla:latest nice -n 19 /opt/lerobot/bin/python "$@"
