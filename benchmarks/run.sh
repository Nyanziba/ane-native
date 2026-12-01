#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
build="$here/../build/benchmark"
if [ "${1:-}" = --setup ]; then
    exec uv run --script "$here/workload.py" "$@"
fi
mkdir -p "$build"
{ cmake -S "$here/.." -B "$build" -DCMAKE_BUILD_TYPE=Release -DANE_BUILD_BENCHMARKS=ON &&
  cmake --build "$build" --config Release --target ane_benchmark; } >"$build/build.log" 2>&1 || {
    cat "$build/build.log" >&2; exit 1;
}
exec uv run --offline --script "$here/workload.py" "$build/ane_benchmark" "$@"
