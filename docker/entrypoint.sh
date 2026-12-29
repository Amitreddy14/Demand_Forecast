#!/bin/sh
# One image, several roles. The role is the container's first argument:
#   api     serve the forecast API           (docker compose service "api")
#   batch   run the weekly forecast job once (docker compose run --rm batch)
#   pull    download artefacts from the registry, verify them, exit
#   space   pull, then serve: the Hugging Face Space runs this
set -eu
role="${1:-space}"
[ $# -gt 0 ] && shift

serve() {
    exec uvicorn northfield.api.main:app --host 0.0.0.0 --port "${PORT:-7860}" \
        --proxy-headers --forwarded-allow-ips='*' --no-access-log "$@"
}

case "$role" in
    api)   serve "$@" ;;
    batch) exec python /app/scripts/forecast_batch.py "$@" ;;
    pull)  exec python -m northfield.ops.registry pull "$@" ;;
    space) python -m northfield.ops.registry pull && serve "$@" ;;
    *)     echo "unknown role '$role' (api | batch | pull | space)" >&2; exit 2 ;;
esac
