#!/usr/bin/env bash
cd "$(dirname "$0")"
export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_KEEP_ALIVE=60m
curl -s http://127.0.0.1:11434/api/version >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 & sleep 3)
export HOST=${HOST:-127.0.0.1} PORT=${PORT:-8000} OPEN_BROWSER=1 HF_HUB_OFFLINE=1
exec .venv/bin/python app/server.py
