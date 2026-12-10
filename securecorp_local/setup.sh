#!/usr/bin/env bash
# SecureCorp setup for Linux / macOS (Windows users: run SETUP.bat)
set -e
cd "$(dirname "$0")"
command -v python3 >/dev/null || { echo "Install Python 3.10-3.13 first"; exit 1; }
if ! command -v ollama >/dev/null; then
  if [[ "$(uname)" == "Darwin" ]]; then echo "Install Ollama from https://ollama.com/download then re-run"; exit 1; fi
  curl -fsSL https://ollama.com/install.sh | sh
fi
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_KEEP_ALIVE=60m
curl -s http://127.0.0.1:11434/api/version >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3)
python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
command -v nvidia-smi >/dev/null && .venv/bin/python -m pip install -q -r requirements-gpu.txt || true
.venv/bin/python scripts/setup_models.py
.venv/bin/python scripts/create_users.py
.venv/bin/python scripts/load_sample_data.py
.venv/bin/python scripts/doctor.py || true
echo "Done. Start with ./start.sh"
