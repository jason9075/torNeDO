# Show available commands.
help:
    @just --list

# Launch with the selected cloth backend (nedo or xpbd).
run backend=(env_var_or_default("TORNEDO_BACKEND", "nedo")):
    TORNEDO_BACKEND={{quote(backend)}} cargo run --release --locked

# Render a headless MP4 from a fresh simulation.
record backend output seconds="12" wind_off_at="":
    TORNEDO_BACKEND={{quote(backend)}} cargo run --release --locked -- --record {{quote(output)}} {{quote(seconds)}} {{if wind_off_at == "" { "" } else { "--wind-off-at " + quote(wind_off_at) } }}

# Check Rust formatting and lint the release build.
check:
    cargo fmt --check
    cargo clippy --release --locked -- -D warnings

# Run the selected backend smoke test, or use switch for a two-way live handoff.
test backend="nedo":
    #!/usr/bin/env bash
    set -euo pipefail
    nedo_root="${NEDO_ROOT:-}"
    if [[ -z "$nedo_root" ]]; then
        if [[ -d nedo ]]; then
            nedo_root=nedo
        else
            nedo_root=../nedo-physics/nedo
        fi
    fi
    nedo_root="$(realpath -m -- "$nedo_root")"
    "${NEDO_PYTHON:-$nedo_root/.venv/bin/python}" sim/smoke_test.py --backend {{quote(backend)}}
