#!/bin/bash
# Runs DIP, then diffusion (which needs the finished DIP results for its comparison cell).
# Usage, inside tmux with the conda env active:
#     conda activate avai
#     bash run_overnight.sh
# Progress:   tail -f overnight.log
#             tail -f results/diffusion/train_*.log      (while diffusion trains)

cd "$(dirname "$0")"
LOG=overnight.log

if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "No GPU visible: did you run 'conda activate avai' first?" | tee -a "$LOG"
    exit 1
fi

run_nb () {
    echo "=== $1 started  $(date)" >> "$LOG"
    if jupyter nbconvert --to notebook --execute "$1" --output "${1%.ipynb}_run.ipynb" \
            --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 >> "$LOG" 2>&1; then
        echo "=== $1 finished $(date)" >> "$LOG"
    else
        echo "=== $1 FAILED   $(date)  (see the error above; re-running resumes)" >> "$LOG"
    fi
}

echo "##### overnight run on $(hostname), $(date)" >> "$LOG"
run_nb dip_super_resolution.ipynb
run_nb diffusion_super_resolution.ipynb       # runs even if DIP failed: its training doesn't need DIP
echo "##### ALL DONE $(date)" >> "$LOG"
date > ALL_DONE.txt
