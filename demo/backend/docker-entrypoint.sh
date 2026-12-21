#!/bin/sh
# Start the API. With DEMO_SEED_FAKE=1 and no database yet, build the deterministic fake one first
# (CI, or a laptop before the real precompute has been copied in).
set -e
if [ ! -f "$DEMO_DB" ] && [ "$DEMO_SEED_FAKE" = "1" ]; then
    python seed_fake.py --out "$DEMO_DB"
fi
exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers
