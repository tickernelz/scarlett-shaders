#!/bin/bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
x86_64-w64-mingw32-g++ -std=c++17 -O2 -Wall -static -static-libgcc -static-libstdc++ \
  -Wl,--no-insert-timestamp -o parity_gpu.exe parity_gpu.cpp -ld3d12 -ldxgi
sha256sum parity_gpu.exe
