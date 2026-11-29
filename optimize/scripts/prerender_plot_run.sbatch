#!/bin/bash
#SBATCH --job-name=prerender_plot_run
#SBATCH --output=/orcd/scratch/orcd/013/adewinmb/ZoMBI-Hop/logs/%x_%A_%a.out
#SBATCH --error=/orcd/scratch/orcd/013/adewinmb/ZoMBI-Hop/logs/%x_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=sched_mit_sloan_gpu_r8
#SBATCH --array=0-5

# Prerender visualization/plot_run.py's full view (CoNet + convergence) of every run of
# a showdown sweep / MOBO run into a step cache, so the local app opens each run
# instantly. One array task per shard (every 6th run); a 20k-point 10-D CoNet takes
# ~5 min and peaks at ~13-21+ GB (20G OOMed 5/30 tasks), hence one run at a time per task. CPU only.
#
#     sbatch --export=ALL,NAMES=hparam_showdown optimize/scripts/prerender_plot_run.sbatch
#
# Then copy the cache into the local app's cache dir (Windows: %LOCALAPPDATA%\zombi-hop\
# plot_run_cache). Signatures are machine-independent for showdown / MOBO runs, as long
# as the local copy of each run's points.csv is byte-identical:
#
#     scp -r adewinmb@orcd-login.mit.edu:/orcd/scratch/orcd/013/adewinmb/ZoMBI-Hop/plot_run_cache/* "$LOCALAPPDATA/zombi-hop/plot_run_cache/"
#
# Re-submitting skips runs already in the cache.

cd /orcd/scratch/orcd/013/adewinmb/ZoMBI-Hop
mkdir -p logs
NAMES="${NAMES:-hparam_showdown}"
N_SHARDS="${N_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-6}}"   # set N_SHARDS to rerun a subset of shards

export CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
uv run python visualization/plot_run.py \
    --prerender ${NAMES} \
    --cache-dir /orcd/scratch/orcd/013/adewinmb/ZoMBI-Hop/plot_run_cache \
    --shard "${SLURM_ARRAY_TASK_ID}/${N_SHARDS}" < /dev/null
