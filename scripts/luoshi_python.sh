#!/usr/bin/env bash
# Process-local Python/vendor libraries; this script never opens hardware.
set -euo pipefail

luoshi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
luoshi_runtime="${LUOSHI_RUNTIME_ENV:-$luoshi_root/configs/local/ar5-runtime.env}"
if [[ -r "$luoshi_runtime" ]]; then
    # A trusted local deployment file; ordinary assignments are exported too.
    set -a
    source "$luoshi_runtime"
    set +a
elif [[ -n "${LUOSHI_RUNTIME_ENV:-}" ]]; then
    echo 'LUOSHI_RUNTIME_ENV must name a readable local environment file.' >&2
    exit 2
fi

if [[ -n "${LUOSHI_PYTHON:-}" ]]; then
    luoshi_python="$LUOSHI_PYTHON"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    luoshi_python="$CONDA_PREFIX/bin/python"
else
    luoshi_python="$(command -v python || command -v python3 || true)"
fi
if [[ -z "$luoshi_python" ]]; then
    echo 'Activate hilserl or set LUOSHI_PYTHON to its CPython 3.10 interpreter.' >&2
    exit 2
fi

luoshi_pythonpath="$luoshi_root/serl_robot_infra:$luoshi_root/serl_launcher:$luoshi_root/examples"
if [[ -n "${LUOSHI_VENDOR_DIR:-}" ]]; then
    if [[ ! -d "$LUOSHI_VENDOR_DIR" ]]; then
        printf 'LUOSHI_VENDOR_DIR is not a directory: %s\n' "$LUOSHI_VENDOR_DIR" >&2
        printf 'Restore the SDK packages or update LUOSHI_VENDOR_DIR in %s.\n' "$luoshi_runtime" >&2
        exit 2
    fi
    luoshi_pythonpath="$luoshi_pythonpath:$LUOSHI_VENDOR_DIR"
fi
export PYTHONPATH="$luoshi_pythonpath${PYTHONPATH:+:$PYTHONPATH}"

luoshi_libraries="${LUOSHI_LIBRARY_PATH:-}"
if [[ -n "${ZED_DIR:-}" ]]; then
    if [[ ! -d "$ZED_DIR/lib" ]]; then
        echo 'ZED_DIR must contain the matching ZED SDK lib directory.' >&2
        exit 2
    fi
    luoshi_libraries="$ZED_DIR/lib${luoshi_libraries:+:$luoshi_libraries}"
fi
if [[ -n "$luoshi_libraries" ]]; then
    if [[ "$luoshi_libraries" == :* || "$luoshi_libraries" == *: || "$luoshi_libraries" == *::* ]]; then
        echo 'LUOSHI_LIBRARY_PATH must not contain empty directory entries.' >&2
        exit 2
    fi
    IFS=: read -r -a luoshi_library_dirs <<< "$luoshi_libraries"
    for luoshi_directory in "${luoshi_library_dirs[@]}"; do
        if [[ -z "$luoshi_directory" || ! -d "$luoshi_directory" ]]; then
            printf 'LUOSHI_LIBRARY_PATH contains a missing directory: %s\n' "$luoshi_directory" >&2
            printf 'Update the dependency paths in %s.\n' "$luoshi_runtime" >&2
            exit 2
        fi
    done
    export LD_LIBRARY_PATH="$luoshi_libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

"$luoshi_python" -c 'import sys
if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 10):
    raise SystemExit("Use hilserl CPython 3.10; activate it or configure LUOSHI_PYTHON.")
from luoshi_env.runtime import check_runtime_paths
check_runtime_paths()'
exec "$luoshi_python" "$@"
