#!/usr/bin/env bash
set -u

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
trap 'exit 130' INT
trap 'exit 143' TERM

command=(uv run train Mjlab-BallInterception-Flat-Booster-K1 --env.scene.num-envs 2048)
resume=()

while true; do
    "${command[@]}" "${resume[@]}"
    status=$?
    case "$status" in
        0|130|143) exit "$status" ;;
    esac

    # The default loader can pick an empty run folder left by a failed startup.
    latest_run=$(
        find logs/rsl_rl/k1_ball_interception -mindepth 2 -maxdepth 2 \
            -type f -name 'model_*.pt' -printf '%h\n' 2>/dev/null \
            | LC_ALL=C sort -u | tail -n 1
    )
    if [[ -z "$latest_run" ]]; then
        printf 'Training failed (exit %s), but no checkpoint exists to resume. Stopping.\n' "$status" >&2
        exit "$status"
    fi

    resume=(--agent.resume True --agent.load-run "^${latest_run##*/}$")
    printf 'Training failed (exit %s). Resuming from %s in 10 seconds; Ctrl+C to stop.\n' \
        "$status" "$latest_run" >&2
    sleep 10
done
