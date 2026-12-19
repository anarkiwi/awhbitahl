#!/bin/sh
# stack.sh CMD...: CMD in the stack image ($IMAGE) on the Docker daemon $STACK_DOCKER_HOST
# (default ssh://fogbank), this worktree first on PYTHONPATH, on $STACK_CPUS CPUs (default 8).
set -e
W=$(cd "$(dirname "$0")/.." && pwd)
G=${GI:-/scratch/claude/anarkiwi/re/gravity-inversion}
R=${ROMCACHE:-$G/.claude/worktrees/gi-aw080/out/romcache}
export DOCKER_HOST="${STACK_DOCKER_HOST:-ssh://fogbank}"
exec docker run --rm --cpus "${STACK_CPUS:-8}" -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
  -e VAGRANT_MOSES_ROMCACHE="$R" -e C64_ROMS="$R" -e PYTHONPATH="$W:$G/tools" -e GI="$G" \
  -v "$(dirname "$(dirname "$(dirname "$W")")"):$(dirname "$(dirname "$(dirname "$W")")"):ro" -v "$W:$W" -v "$G:$G:ro" -w "$W" "${IMAGE:-gi-reg:aw080b-lev011}" "$@"
