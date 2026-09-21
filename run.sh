#!/usr/bin/env bash
# Nova is started through the supervisor: this is the same as `ai start`.
exec "$HOME/AI/bin/ai" start "$@"
