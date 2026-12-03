#!/bin/zsh
# Trajectory 2 (days 31-60, C_in 95) decomposition: MPC-based state bounds, healing backward pass at 5k live points, rollouts at each alpha
cd /Users/cja119/Documents/mu.F
export PYTHONPATH=$PWD/src/mu_F/samplers/algorithms/deus/src:$PWD/src XLA_FLAGS=--xla_force_host_platform_device_count=11
OUT=$PWD/paper_results/serial_deterministic/waste_water/trajectory_2/decomposition
/opt/miniconda3/envs/mu_F/bin/python -m mu_F.heal $OUT/heal \
  case_study=waste_water model=waste_water samplers=waste_water surrogate=waste_water solvers=waste_water reconstruction=waste_water init=waste_water \
  case_study.num_nodes=30 model.day_offset=30 model.c_in=95.0 max_devices=11 \
  samplers.ns.n_live=5000 samplers.ns.final_sample_live=10000 samplers.ns.n_replacements=500 samplers.pmap_batch=500 \
  > $OUT/heal.out 2>&1
echo "EXIT $? $(date '+%F %T')" >> $OUT/heal.out
