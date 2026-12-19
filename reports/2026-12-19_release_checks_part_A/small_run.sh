#!/bin/bash
cd /tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/a8/small/models/purple_alien
rm -f /tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/a8/small.done
start=$(date +%s)
WANDB_MODE=offline WANDB_SILENT=true PYTHONPATH=/tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/wt_a8 conda run --no-capture-output -n views-hydranet-env python main.py -r forecasting --train --forecast --saved > /tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/a8/small.log 2>&1
echo "exit=$? seconds=$(( $(date +%s) - start ))" > /tmp/claude-1000/-home-simon-Documents-scripts-views-platform-views-hydranet/1aa67234-87c0-4cb7-8a95-e7bdf2827ad4/scratchpad/a8/small.done
