#!/usr/bin/env bash
# Build the standalone glibc allocation probe. Production inference does not load this library.
set -eu
dir=$(cd -- "$(dirname -- "$0")" && pwd)
gcc -O2 -Wall -Wextra -fno-builtin -shared -fPIC -pthread \
  -o "$dir/alloc_counter.so" "$dir/alloc_counter.c"
