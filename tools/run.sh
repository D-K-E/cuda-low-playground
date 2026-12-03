#!/usr/bin/env bash
# run.sh DIR NN [run|sass|ptx]: build and run drill NN found in DIR (.cu with nvcc, .py with python).
# Exit codes: 0 passed/skipped, 1 checks failed, 2 CUDA error, 3 did not compile.
set -uo pipefail
cd "$(dirname "$0")/.."
dir=$1; n=$(printf '%02d' "$((10#$2))"); mode=${3:-run}
f=$(ls "$dir"/"$n"_* 2>/dev/null | head -n1)
[ -z "$f" ] && { echo "no drill $n in $dir"; exit 3; }
case $f in *.py) PYTHONPATH="$PWD/drills/pylib${PYTHONPATH:+:$PYTHONPATH}" exec "${PY:-python3}" "$f" ;; esac

arch=${ARCH:-}
if [ -z "$arch" ]; then
  cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. \r')
  arch=sm_${cc:-75}
fi
mkdir -p build
tag=$( [ "$(basename "$dir")" = solutions ] && echo s || echo d )$n
flags=(-O3 -std=c++17 -lineinfo -arch="$arch" -Idrills -Xcompiler -Wall)
case $mode in
  sass) nvcc "${flags[@]}" -cubin -o "build/$tag.cubin" "$f" || exit 3
        cuobjdump -sass "build/$tag.cubin"; exit 0 ;;
  ptx)  nvcc "${flags[@]}" -ptx -o "build/$tag.ptx" "$f" || exit 3
        cat "build/$tag.ptx"; exit 0 ;;
esac
nvcc "${flags[@]}" -o "build/$tag" "$f" -lcublas || exit 3
"build/$tag"
