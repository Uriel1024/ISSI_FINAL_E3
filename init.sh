#!/usr/bin/env bash
# para correr e instalar todo desde 0
set -e

python3 -m venv entorno
source entorno/bin/activate
pip install -r requirements.txt
chmod +x run.sh

echo "Ejecuta ./run.sh para correr la app."
