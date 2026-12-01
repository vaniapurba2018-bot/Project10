#!/usr/bin/env bash
# Evaluate both policies on the test split. Use --out to select an existing run.
# Write evaluation.csv in that run directory and return the evaluator's exit status.
cd -- "$(dirname -- "$0")" || exit
exec ./runtime/python.exe -X utf8 -B -u rlvr_lab.py eval "$@"
