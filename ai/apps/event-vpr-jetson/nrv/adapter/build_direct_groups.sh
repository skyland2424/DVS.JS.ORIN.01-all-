#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
flags=()
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  flags+=("-I$CONDA_PREFIX/include" "-L$CONDA_PREFIX/lib" "-Wl,-rpath,$CONDA_PREFIX/lib")
fi
tmp=$(mktemp --tmpdir=. '.libdirect_groups.XXXXXXXXXX.so')
trap 'rm -f -- "$tmp"' EXIT
g++ -std=c++20 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wpedantic \
    -fPIC -shared direct_groups.cpp "${flags[@]}" \
    -lcrypto -o "$tmp"
chmod 755 "$tmp"
mv -f -- "$tmp" libdirect_groups.so
