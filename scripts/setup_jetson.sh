#!/usr/bin/env bash
# Kept for older notes: the SAC environment is now managed by uv on every machine.
exec bash "$(dirname "${BASH_SOURCE[0]}")/setup_sac.sh" "$@"
