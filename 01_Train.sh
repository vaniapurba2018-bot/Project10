#!/usr/bin/env bash
# Start LoRA training. Pass --out to choose the directory for the adapter and metrics.
# Forward command-line arguments and return the training command's exit status.
cd -- "$(dirname -- "$0")" || exit
exec ./runtime/python.exe -X utf8 -B -u rlvr_lab.py train "$@"
