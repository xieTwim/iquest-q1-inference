#!/usr/bin/env bash
# Build libiq1_engine.so (sm_90a) into an external cache directory and start the HTTP server.
# Usage:
#   ./start.sh --model /path/to/IQuest-Q1 [--tp 4|8] [--host 0.0.0.0] [--port 8000] [...]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
umask 077
cache_name=iq1_engine
CACHE=
for cand in "${IQ1_CACHE:-}" "${TMPDIR:-/tmp}/$cache_name" "/tmp/$cache_name" \
            "${HOME:-/var/tmp}/.cache/$cache_name" "/var/tmp/$cache_name" "/dev/shm/$cache_name"; do
  [[ -n "$cand" && ! -L "$cand" ]] || continue
  dir="$(cd "$cand" 2>/dev/null && pwd -P || true)"
  if [[ -z "$dir" ]]; then
    mkdir -p "$cand" 2>/dev/null || continue
    dir="$(cd "$cand" && pwd -P)" || continue
  fi
  [[ -O "$dir" && "$dir/" != "$ROOT/"* && "$dir" != *[[:space:]]* ]] || continue
  probe="$(mktemp "$dir/.probe.XXXXXXXX" 2>/dev/null)" || continue
  if printf '#!/bin/sh\nexit 0\n' > "$probe" && chmod 700 "$probe" && "$probe" 2>/dev/null; then
    CACHE="$dir"
  fi
  rm -f "$probe"
  [[ -z "$CACHE" ]] || break
done
if [[ -z "$CACHE" ]]; then
  echo 'No writable, executable cache directory outside the repo. Set IQ1_CACHE.' >&2
  exit 1
fi

export IQ1_CACHE="$CACHE"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${PATH:-/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin}:${CUDA_HOME}/bin"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$CACHE"/{pycache,cuda,tmp}
export TMPDIR="$CACHE/tmp"
export CUDA_CACHE_PATH="$CACHE/cuda"
export MAX_JOBS="${IQ1_BUILD_JOBS:-16}"

PY=
while IFS= read -r cand; do
  [[ -n "$cand" && -x "$cand" ]] || continue
  if "$cand" -B -c 'import tokenizers, numpy' >/dev/null 2>&1; then
    PY="$cand"
    break
  fi
done < <(printf '%s\n' "${IQ1_PYTHON:-}"
         type -aP python3 2>/dev/null || true
         printf '%s\n' /usr/bin/python3 /usr/local/bin/python3 /opt/conda/bin/python3)
if [[ -z "$PY" ]]; then
  echo 'Python 3 with `tokenizers` and `numpy` not found. Set IQ1_PYTHON.' >&2
  exit 1
fi

if [[ -f "$ROOT/Makefile" && "${IQ1_SKIP_BUILD:-0}" != "1" ]]; then
  make -C "$ROOT" -j"$MAX_JOBS" CACHE="$CACHE" >&2
fi

export IQ1_ENGINE_LIB="${IQ1_ENGINE_LIB:-$CACHE/libiq1_engine.so}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPYCACHEPREFIX="$CACHE/pycache"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONSAFEPATH=1
export CUDA_MODULE_LOADING=LAZY
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OPENBLAS_NUM_THREADS="${IQ1_BLAS_THREADS:-4}"

exec "$PY" -c '
import signal
ignored = signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
from iq1_engine.server import main
if ignored:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
raise SystemExit(main())
' "$@"
