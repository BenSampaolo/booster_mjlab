#!/usr/bin/env bash
set -u

usage() {
    printf 'Usage: bash %s [--checkpoint-dir EXPERIMENT_DIR --] command [args...]\n' "$0" >&2
    printf 'Checkpoint mode selects the latest run containing model_<iteration>.pt ZIP checkpoints before every attempt.\n' >&2
    printf 'EXPERIMENT_DIR must match the training command\047s log root and experiment name.\n' >&2
}

checkpoint_dir=
if [[ ${1-} == --checkpoint-dir ]]; then
    if (( $# < 4 )) || [[ -z $2 || $3 != -- ]]; then
        usage
        exit 2
    fi
    checkpoint_dir=$2
    shift 3
fi
if (( $# == 0 )); then
    usage
    exit 2
fi

trap 'exit 130' INT
trap 'exit 143' TERM
command=("$@")

select_checkpoint() {
    local selected status i
    local -a selection updated
    selected=$(python3 - "$checkpoint_dir" <<'PY'
from pathlib import Path
import re
import sys
import zipfile

root = Path(sys.argv[1])
if not root.is_dir():
    sys.exit(f"Checkpoint directory does not exist: {root}")
for run in sorted(root.iterdir(), reverse=True):
    if not run.is_dir() or run.name == "wandb_checkpoints":
        continue
    if any(ord(c) < 32 or ord(c) == 127 for c in run.name):
        continue
    checkpoints = []
    for path in run.iterdir():
        match = re.fullmatch(r"model_([0-9]+)\.pt", path.name)
        if match and path.is_file():
            checkpoints.append((int(match[1]), path))
    for _, path in sorted(checkpoints, reverse=True):
        # Interrupted torch.save writes can leave a named but incomplete archive.
        if zipfile.is_zipfile(path):
            print("^" + re.escape(run.name) + "$")
            print("^" + re.escape(path.name) + "$")
            sys.exit(0)
sys.exit(f"No complete model_<iteration>.pt ZIP checkpoints found in {root}")
PY
    )
    status=$?
    if (( status != 0 )); then
        exit "$status"
    fi
    mapfile -t selection <<< "$selected"
    updated=("${command[0]}")
    for ((i = 1; i < ${#command[@]}; i++)); do
        case "${command[i]}" in
            --agent.resume|--agent.load-run|--agent.load-checkpoint)
                if (( i + 1 >= ${#command[@]} )); then
                    printf 'Missing value for %s\n' "${command[i]}" >&2
                    exit 2
                fi
                ((i++))
                ;;
            --agent.resume=*|--agent.load-run=*|--agent.load-checkpoint=*) ;;
            *) updated+=("${command[i]}") ;;
        esac
    done
    command=("${updated[@]}" --agent.resume True --agent.load-run "${selection[0]}" --agent.load-checkpoint "${selection[1]}")
    printf 'Checkpoint selection: %s / %s / %s\n' "$checkpoint_dir" "${selection[0]}" "${selection[1]}"
}

while true; do
    if [[ -n $checkpoint_dir ]]; then
        select_checkpoint
    fi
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
