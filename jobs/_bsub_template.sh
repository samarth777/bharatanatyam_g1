#!/bin/bash
# Reusable LSF job template for 1x NVIDIA H100 80GB HBM3 on IBM CCC
# Usage: copy and customize -J, -n, -R rusage[mem=...], -W, -oo, -eo
# Note: LSF_UNIT_FOR_LIMITS=GB on this cluster (rusage[mem=64] = 64 GB)

#BSUB -J JOB_NAME
#BSUB -q normal
#BSUB -n 8
#BSUB -R "span[hosts=1] select[hname!='cccxc712' && hname!='cccxc709']"
#BSUB -R "rusage[mem=64]"
#BSUB -gpu "num=1:mode=exclusive_process:j_exclusive=yes:gmodel=NVIDIAH10080GBHBM3"
#BSUB -W 0:45
#BSUB -oo /u/samarth0710/bharatanatyam_g1/logs/JOB_NAME.%J.out
#BSUB -eo /u/samarth0710/bharatanatyam_g1/logs/JOB_NAME.%J.err

set -euo pipefail
source /u/samarth0710/bharatanatyam_g1/env/cluster_env.sh
cd "$WORK_DIR"

echo "[$(date -u +%FT%TZ)] Running on $(hostname), GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
