# SecureCorp Local — private company AI on one GPU PC (no cloud, no Colab)

EECE 490/690 · Topic 11 · Johnny Alhelou · Liliane Hanna · Leah Saliba · Nadim Matta

## Run it (Windows 10/11)

> Testing this for grading? The step-by-step guide with expected answers is in the [main README](../README.md#for-the-ta-run-it-in-about-30-minutes) and in [`HOW_TO_TEST.txt`](HOW_TO_TEST.txt).

1. Extract this folder somewhere simple, e.g. `C:\SecureCorp` (avoid OneDrive-synced folders: the models and the encrypted database are large and change often).
2. Double-click **`SETUP.bat`** once, with internet. It installs everything by itself:
   - **Python 3.12** (via winget, or python.org if winget is missing)
   - **Ollama** — the program that runs the Qwen model on your GPU
   - the Python packages (in a private `.venv` folder)
   - CUDA libraries for speech recognition (NVIDIA only)
   - the **Qwen models that fit your GPU** (chosen automatically from your VRAM)
   - the **Whisper** speech model for meeting minutes
   - two accounts and the encryption keys
   - the 476-page sample company knowledge base
   It takes 10–30 minutes (mostly downloads: 4–12 GB). Re-running it is safe; finished steps are skipped.
3. Double-click **`START.bat`** (or the *SecureCorp* desktop shortcut). The browser opens at http://127.0.0.1:8000. Keep the black window open while you use the app.
4. Sign in:

| Account | Password | Clearance | Can |
|---|---|---|---|
| `admin` | `123456789012` | restricted · Executive | everything, upload/delete documents |
| `employee` | `123456789021` | internal · Engineering | ask, summarise, minutes — only internal/public documents |

From now on the internet can be switched off.

| File | Use it when |
|---|---|
| `DOCTOR.bat` | something does not work — it checks every component and prints the exact fix |
| `BENCHMARK.bat` | to choose the best model for this PC with evidence (Qwen3 vs Qwen3.5 on 49 company questions) |
| `BUILD_INDEX.bat` | rebuild the search index and read new images (uses the GPU), then start the app |
| `REHEARSE.bat` | run the demo questions once and pre-build all document summaries (run the night before a demo) |
| `START_LAN.bat` | other computers on the office network should use this PC's GPU through their browser |

Linux/macOS: `./setup.sh` then `./start.sh`.

## What it does

- **Chat like ChatGPT/Claude, offline**: company questions answered from documents with citations `[1]`, plus general help (emails, code, maths, explanations, English/French/Arabic). Answers stream word by word.
- **Huge document sets**: Word, PDF, Excel, PowerPoint, CSV, TXT, HTML, images. 470+ pages are searched in milliseconds (keyword + semantic hybrid search).
- **Exact Excel maths**: totals, averages, counts, "which department spent most" are computed by Python on the real rows, not guessed by the model.
- **OCR and handwriting**: photos, scans, scanned PDFs and pictures inside Word/PowerPoint are read by the Qwen vision model. You can also paste or attach a photo in the chat.
- **Summaries** of any document (even 120 pages) with "Export to Word".
- **Meeting minutes**: record in the browser or upload audio → voice-activity detection → Whisper transcript → minutes with decisions and an action-item table → Word report.
- **Instant upload**: an admin drops files in *Manage documents*; they are searchable seconds later.
- **Security**: clearance + department checked by the server *before* search, AES-256-GCM encryption of the stored documents, no conversation memory on the server, prompt-injection blocking and document quarantine, signed tamper-evident audit log, loopback-only by default.

## How it is built

```
Browser ──http://127.0.0.1:8000──► FastAPI (app/server.py)
                                   │ login → role/clearance from config/users.json
                                   │ injection screen
                                   │ hybrid search over ONLY permitted passages (securecorp/knowledge.py)
                                   │ exact spreadsheet maths (securecorp/tables.py)
                                   ▼
                                 Ollama 127.0.0.1:11434  ──► Qwen on the GPU (llama.cpp, GGUF Q4_K_M)
                                   ├─ chat + vision   qwen3.5:4b (answers, translation, OCR, handwriting)
                                   │                  100% GPU with 4 GB+; GPU+CPU split on a 2 GB GPU
                                   └─ embeddings      qwen3-embedding:0.6b
                                 faster-whisper (CUDA or CPU) for speech
storage/  encrypted documents, tables, summaries, embeddings      logs/  signed audit log
```

| Folder | Content |
|---|---|
| `app/` | web server and the single-file web UI (no CDN, works offline) |
| `securecorp/` | hardware detection, Ollama client, extraction, retrieval, tables, speech, security, encryption |
| `scripts/` | setup, start, doctor, benchmark, accounts, data loader |
| `sample_data/` | 15 synthetic company files (476 pages) + `test_questions.json` (49 graded questions) |
| `tools/` | data generator, mock Ollama for CPU-only development tests |
| `../docs/` | final report and presentation (repository root) |
| `tests/` | unit tests: `.venv\Scripts\python -m pip install -r requirements-dev.txt` then `.venv\Scripts\python -m pytest -q tests` |

Add more accounts: `.venv\Scripts\python scripts\create_users.py add jdoe --role employee --clearance confidential --department Finance`

Load a whole folder of real documents: `.venv\Scripts\python scripts\load_sample_data.py --folder D:\Docs --clearance internal --department All`
