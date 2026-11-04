# SecureCorp-LLM — On-Premise Edge LLM for Secure Corporate Intelligence

**EECE 490/690 Introduction to Machine Learning — Fall 2026-27 — Project Topic 11**
American University of Beirut · Dr. Yasser Mohanna
**Team:** Johnny Alhelou · Liliane Hanna · Leah Saliba · Nadim Matta

A private assistant that answers questions about company documents (with citations), writes code,
translates EN↔FR/AR, summarizes and extracts data, **without any data leaving the machine**.
Every model is open-weight and runs on a single laptop GPU (development and evaluation on a free Colab T4).

<!-- RESULTS_TABLE -->

## What makes it more than a local chatbot

| Layer | Technique | Why |
|---|---|---|
| Prompt-injection detector | **Transfer learning**: fine-tuned multilingual DistilBERT + **data augmentation** (synonyms, obfuscation, FR/AR) | keyword filters miss reworded / misspelled / translated attacks |
| Access control | RBAC filter applied **before** retrieval | restricted chunks can never enter the prompt |
| Retrieval | BM25 + bge-small dense, Reciprocal Rank Fusion, MiniLM cross-encoder re-ranking | exact IDs *and* reworded questions |
| PII protection | regex + Luhn + employee-name redaction on context and output | interns never see salaries, IBANs, phones |
| Edge LLM | **Transfer learning**: LoRA fine-tuning of Qwen2.5-0.5B-Instruct with **RAFT-style augmentation** | small model learns to cite, to refuse when evidence is missing, and to ignore injected text |
| Low cost | FP16 vs INT8 vs 4-bit NF4 benchmark, merged model, Ollama export | fits in under 1 GB of GPU memory |
| Accountability | SHA-256 hash-chained audit log | any edited/deleted log line is detected |

## Repository layout

```
notebooks/SecureCorp_LLM_Colab.ipynb   <- run this on Colab (Runtime > T4 GPU > Run all, ~45 min)
notebooks/SecureCorp_LLM_Colab_executed.ipynb  <- the same notebook with all outputs from our run
src/securecorp/        package (corpus, retrieval, security, injection, finetune, llm, tasks, benchmark, pipeline, plots)
app/server.py          on-premise FastAPI gateway + web UI (app/static/index.html)
deploy/                Dockerfile, docker-compose (model container has no internet), Ollama Modelfile
data/                  generated dataset: corpus.jsonl, qa.jsonl, documents/*.txt, injection_dataset.json
results/               results.json + figures from the Colab run
docs/                  report (.docx) and presentation (.pptx)
tests/                 unit tests (CPU only):  python -m pytest -q tests
scripts/               build_notebook.py (regenerates the notebook from src/), make_figures.py
```

## Run it

**Colab (graders):** upload `notebooks/SecureCorp_LLM_Colab.ipynb` to Colab, choose *Runtime → Change runtime type → T4 GPU*,
then *Runtime → Run all*. The notebook installs its dependencies, writes the package, builds the dataset,
trains both models, runs every experiment and saves `results.json`, figures and the LoRA adapter.

**Laptop with a GPU (on-premise deployment):**
```bash
pip install -r requirements.txt
# copy models/securecorp-0.5b-merged and models/injection-detector from the Colab run (Drive or zip)
ollama create securecorp-0.5b -f deploy/Modelfile --quantize q4_K_M
BACKEND=ollama python app/server.py            # http://127.0.0.1:8000
# or, without Ollama:
BACKEND=hf HF_MODEL=models/securecorp-0.5b-merged HF_PRECISION=nf4 python app/server.py
```
After the first download, set `HF_HUB_OFFLINE=1`; nothing else needs the network.
`deploy/docker-compose.yml` puts the model server on an `internal: true` network (no internet route) and publishes the
gateway on `127.0.0.1` only.

## Dataset

Real corporate data cannot be published and public text is already in LLM pre-training data, so we generate a fictional
company (**Cedrus Analytics SAL**) with 75 documents (policies, project reports, incident reviews, contracts, HR records with
synthetic PII, product sheets, quarterly results, meeting minutes, noise documents) and 499 questions with exact answers,
aliases, source document and clearance level. All values are random, so the model can only answer by reading. Documents are
split 60/40 **by document**; fine-tuning never sees test documents. The injection dataset has 177 hand-written seed prompts
plus French/Arabic versions, split before augmentation (no leakage), and is also tested on the public
`deepset/prompt-injections` test set.

## Limitations

The corpus is synthetic and small; the PII challenge set was used during development (regression test, not held-out);
the injection detector still has a false-positive rate around 20% on obfuscated benign text, so production use should
route flagged questions to a human rather than silently drop them; all speed numbers are from a Colab T4.
