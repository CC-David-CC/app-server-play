#!/bin/bash
# Build on the target machine. Never copy a native-architecture library to another CPU.
set -eu
umask 077
cd "$(dirname "$0")"
for flag in avx2 f16c; do
  grep -qw "$flag" /proc/cpuinfo || { echo "Missing CPU feature $flag" >&2; exit 1; }
done
temp=$(mktemp ./q81.XXXXXXXX.so)
trap 'rm -f "$temp"' EXIT
g++ -std=c++20 -O3 -Wall -fPIC -shared -fopenmp -march=native q81.cpp -o "$temp"
mv "$temp" q81.so
