#!/usr/bin/env bash
set -e

for env_dir in final .venv entorno pfinal; do
  if [ -x "$env_dir/bin/python3" ] && "$env_dir/bin/python3" -c "import uvicorn, torch, cv2, fastapi" 2>/dev/null; then
    exec "$env_dir/bin/python3" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
  fi
done

exec python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
# se corre en el puerto http://127.0.0.1:8000
