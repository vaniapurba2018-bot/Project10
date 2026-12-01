#!/usr/bin/env bash
# Serve the local comparison page and print its URL. Use --out to select a run.
# Forward command-line arguments and return the comparison server's exit status.
cd -- "$(dirname -- "$0")" || exit
exec ./runtime/python.exe -X utf8 -B -u compare.py "$@"
