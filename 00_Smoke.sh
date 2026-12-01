#!/usr/bin/env bash
# Run one GPU rollout group and print its samples, rewards, and decoding speed.
# Forward command-line arguments and return the smoke check's exit status.
cd -- "$(dirname -- "$0")" || exit
exec ./runtime/python.exe -X utf8 -B -u rlvr_lab.py smoke "$@"
