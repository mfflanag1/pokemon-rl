#!/usr/bin/env bash
# Run only on the separately approved, disposable F47 CPU instance.
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: bootstrap ROOT AUTHORIZATION OUTPUT' >&2; exit 2; }
root=$1
authorization=$2
output=$3
[[ $root == /* && $authorization == /* && $output == "$root"/* ]] || exit 2
[[ ! -e $output ]] || { echo 'Output already exists' >&2; exit 2; }
mkdir -p "$output"
cd "$root"
# This is an execution timeout, not a provider billing or termination mechanism.
timeout --signal=TERM --kill-after=30s 2500s python3 scripts/bootstrap-prime-cpu-probe.py "$root" "$authorization" "$output" >"$output/bootstrap.log" 2>&1
