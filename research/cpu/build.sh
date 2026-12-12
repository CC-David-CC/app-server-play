#!/bin/bash
set -eu
: "${M:?}" "${H:?}"
engine="$M/engine"
out=$(mktemp ./pcc_cpu.XXXXXXXX)
trap 'rm -f "$out"' EXIT
g++ -std=c++20 -O3 -Wall -fPIC -shared -fopenmp -DSTRATA_WITH_LOOP -I"$engine/include" -I"$H/source/ggml/include" \
    native.cpp "$engine/src/core/conversation_file.cpp" -L"$H/build/bin" -Wl,-rpath,"$H/build/bin" \
    -lggml-cpu -lggml-base -o "$out"
mv -T "$out" pcc_cpu.so
