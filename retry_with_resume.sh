#!/usr/bin/env bash
set -u

if (( $# == 0 )); then
    printf 'Usage: bash %s command [args...]\n' "$0" >&2
    exit 2
fi

trap 'exit 130' INT
trap 'exit 143' TERM
command=("$@")

while true; do
    "${command[@]}"
    status=$?
    case "$status" in
        0|126|127|130|143) exit "$status" ;;
    esac

    has_resume=false
    for ((i = 1; i < ${#command[@]}; i++)); do
        case "${command[i]}" in
            --agent.resume)
                command[i + 1]=True
                has_resume=true
                ((i++))
                ;;
            --agent.resume=*)
                command[i]=--agent.resume=True
                has_resume=true
                ;;
        esac
    done
    if ! "$has_resume"; then
        command+=(--agent.resume True)
    fi

    printf 'Command failed (exit %s). Retrying with --agent.resume True in 10 seconds; Ctrl+C to stop.\n' "$status" >&2
    sleep 10
done
