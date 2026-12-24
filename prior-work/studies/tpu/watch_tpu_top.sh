#!/usr/bin/env bash
# Run inline, in a separate local terminal, or in the persistent TPU tmux session.
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
export PATH="$HOME/google-cloud-sdk/bin:$PATH"
[[ ! -f "$dir/config.env" ]] || source "$dir/config.env"
project=${PROJECT:-example-gcp-project}
zone=${ZONE:-us-central1-a}
host=${VM_NAME:-tpu-v6e-4-host}
session=${SESSION:-j-lens}
action=top
local_mode=0
dry=0
window=0
while (($#)); do
    case $1 in
        --name) host=$2; shift 2 ;;
        --zone) zone=$2; shift 2 ;;
        --project) project=$2; shift 2 ;;
        --session) session=$2; shift 2 ;;
        --tpu-info) action=info; shift ;;
        --setup) action=setup; shift ;;
        --tmux) action=tmux; shift ;;
        --window) window=1; shift ;;
        --local) local_mode=1; shift ;;
        --dry-run) dry=1; shift ;;
        --help|-h) echo "Usage: $0 [--setup|--tmux|--tpu-info] [--session NAME] [--window] [--local] [--dry-run] [--project ID] [--zone ZONE] [--name VM]"; exit 0 ;;
        *) echo "Unknown option" >&2; exit 2 ;;
    esac
done
[[ "$session" =~ ^[[:alnum:]_-]+$ ]] || { echo 'Invalid tmux session name' >&2; exit 2; }

monitor() {
    set -eu
    export PATH="$HOME/.local/bin:/mnt/data/bin:$PATH" TERM=xterm-256color
    unset TPU_TOP_MOCK
    action=$1
    session=$2
    if [[ $action == setup ]]; then
        command -v tmux >/dev/null || { echo "Install tmux on the VM first" >&2; exit 1; }
        # Never install JAX into the TorchTPU virtual environment.
        if ! command -v tpu-top >/dev/null; then
            uv tool install --python 3.12 'tpu-top==0.2.0'
        fi
        if ! command -v tpu-info >/dev/null; then
            uv tool install --python 3.12 --with 'libtpu==0.0.54' 'tpu-info==0.14.2'
        fi
        tpu-top --version
        tpu-info
    fi
    if [[ $action == info ]]; then exec tpu-info --streaming; fi
    if [[ $action == top ]]; then
        if command -v tpu-top >/dev/null; then exec tpu-top; fi
        exec tpu-info --streaming
    fi
    work="$HOME/j-lens-tpu/research"
    [[ -d "$work" ]] || work="$HOME"
    if ! tmux has-session -t "=$session" 2>/dev/null; then
        tmux new-session -d -x 164 -y 60 -s "$session" -n monitor -c "$work" \
            'unset TPU_TOP_MOCK; export PATH="$HOME/.local/bin:/mnt/data/bin:$PATH" TERM=xterm-256color; if command -v tpu-top >/dev/null; then exec tpu-top; else exec tpu-info --streaming; fi'
        tmux split-window -v -p 32 -t "$session:monitor.0" -c "$work"
        tmux select-pane -t "$session:monitor.1"
    fi
    if [[ $action == tmux ]]; then exec tmux attach-session -t "=$session"; fi
    tmux list-panes -t "$session:monitor" -F '#{pane_index} #{pane_current_command}'
}
# Pass only the monitor function and validated options over SSH. No application environment.
printf -v body '%s\nmonitor %q %q' "$(declare -f monitor)" "$action" "$session"
if ((local_mode)); then
    cmd=(bash -c "$body")
else
    printf -v quoted '%q' "$body"
    cmd=(gcloud compute ssh "$host" --project="$project" --zone="$zone" --command="bash -c $quoted")
    if [[ $action != setup ]]; then cmd+=(-- -t); fi
fi
if ((window)); then
    if command -v kitty >/dev/null; then cmd=(kitty --title "TPU $host" "${cmd[@]}")
    elif command -v alacritty >/dev/null; then cmd=(alacritty -e "${cmd[@]}")
    elif command -v wezterm >/dev/null; then cmd=(wezterm start -- "${cmd[@]}")
    elif command -v gnome-terminal >/dev/null; then cmd=(gnome-terminal --title="TPU $host" -- "${cmd[@]}")
    elif command -v konsole >/dev/null; then cmd=(konsole -e "${cmd[@]}")
    elif command -v x-terminal-emulator >/dev/null; then cmd=(x-terminal-emulator -e "${cmd[@]}")
    else echo 'Use make tpu-top in this terminal' >&2; exit 1; fi
fi
if ((dry)); then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
if ((window)); then nohup "${cmd[@]}" >/dev/null 2>&1 & exit 0; fi
exec "${cmd[@]}"
