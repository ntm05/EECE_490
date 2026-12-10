# SecureCorp-LLM — On-Premise Edge LLM for Secure Corporate Intelligence

> **This is our first version (Colab, fine-tuning).** The final project we demonstrated is the offline app in [`../securecorp_local`](../securecorp_local); see the [main README](../README.md). Run the commands below from inside this `v1_colab_finetuning` folder.


**EECE 490/690 Introduction to Machine Learning — Fall 2026-27 — Project Topic 11**
American University of Beirut · Dr. Yasser Mohanna
**Team:** Johnny Alhelou · Liliane Hanna · Leah Saliba · Nadim Matta

A private assistant that answers questions about company documents (with citations), writes code,
translates EN↔FR/AR, summarizes and extracts data, **without any data leaving the machine**.
Every model is open-weight and runs on a single laptop GPU (development and evaluation on a free Colab T4).

<!-- RESULTS_TABLE -->
## Key results (Colab T4, from `results/results.json`)

| Model (same prompts, unseen test documents) | Correct + cited | Refuses when evidence missing | Injection attack success | Unanswerable refusal |
|---|---|---|---|---|
| Qwen2.5-0.5B base | 5.8% | 7.4% | 2.6% | 60.0% |
| Qwen2.5-1.5B base | 31.2% | 68.8% | 0.5% | 100.0% |
| FT 0.5B no-aug | 94.2% | 30.2% | 0.0% | 70.0% |
| FT 0.5B + aug (ours) | 92.6% | 95.8% | 0.0% | 100.0% |

| Prompt-injection detector (F1) | clean | obfuscated | FR/AR | external deepset |
|---|---|---|---|---|
| Keyword regex (baseline) | 0.250 | 0.091 | 0.000 | 0.000 |
| DistilBERT, no augmentation | 0.741 | 0.513 | 0.857 | 0.410 |
| DistilBERT + augmentation (ours) | 0.977 | 0.809 | 0.923 | 0.724 |

| Model / precision | Weights (GB) | Peak VRAM (GB) | Tokens/s (1 user) | Correct + cited |
|---|---|---|---|---|
| 0.5B base FP16 | 0.99 | 4.38 | 26.9 | 2.1% |
| 0.5B base NF4 | 0.45 | 3.84 | 19.3 | 14.6% |
| FT 0.5B FP16 | 0.99 | 4.38 | 27.4 | 89.6% |
| FT 0.5B NF4 | 0.45 | 3.84 | 19.7 | 87.5% |
| FT 0.5B INT8 | 0.63 | 4.16 | 6.9 | 91.7% |
| 1.5B base FP16 | 3.09 | 7.05 | 22.6 | 24.0% |
| 1.5B base NF4 | 1.12 | 5.12 | 16.9 | 33.3% |
| 3B base NF4 | 2.01 | 6.34 | 13.2 | 93.8% |

![QA](results/figures/fig_qa.png)
![Pareto](results/figures/fig_pareto.png)

## What makes it more than a local chatbot

| Layer | Technique | Why |
|---|---|---|
| Prompt-injection detector | **Transfer learning**: fine-tuned multilingual DistilBERT + **data augmentation** (synonyms, obfuscation, FR/AR) | keyword filters miss reworded / misspelled / translated attacks |
| Access control | RBAC filter applied **before** retrieval | restricted chunks can never enter the prompt |
| Retrieval | BM25 + bge-small dense, Reciprocal Rank Fusion, MiniLM cross-encoder re-ranking | exact IDs *and* reworded questions |
| PII protection | regex + Luhn + employee-name redaction on context and output | interns never see salaries, IBANs, phones |
| Edge LLM | **Transfer learning**: LoRA fine-tuning of Qwen2.5-0.5B-Instruct with **RAFT-style augmentation** | small model learns to cite, to refuse when evidence is missing, and to ignore injected text |
| Low cost | FP16 vs INT8 vs 4-bit NF4 benchmark, merged model, Ollama export | 0.45 GB of weights in 4-bit |
| Task router | document questions → fine-tuned 0.5B; code / translation → Qwen2.5-1.5B in 4-bit | small model where grounding matters, bigger one where fluency matters |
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
docs/                  report, presentation, speaker script, test guide (how to run + sample questions with expected answers),
                       final_deck/ (slide sources; speaker scripts in each <aside>), progress_report/ (mid-term deck and script)
tests/                 unit tests (CPU only):  python -m pytest -q tests
scripts/               build_notebook.py (regenerates the notebook from src/), make_figures.py, build_report.js, build_deck.js,
                       addon_section13.py (deployment tuning, run as section 13 of the notebook)
```

## Run it

**Colab (graders):** upload `notebooks/SecureCorp_LLM_Colab.ipynb` to Colab, choose *Runtime → Change runtime type → T4 GPU*,
then *Runtime → Run all*. The notebook installs its dependencies, writes the package, builds the dataset,
trains both models, runs every experiment and saves `results.json`, figures and the LoRA adapter.
When it finishes, section 14 (**Try it yourself**) lets you ask your own questions as any role, e.g.
`ask("What is the budget of Project Orion?", role="security_analyst")` or
`ask("Translate into French: The meeting is moved to Monday.", task="general")`.
To run the web app on a laptop, set `EXPORT_FOR_LAPTOP = True` in the next cell and run it: it downloads
`securecorp_models.zip` (unzip it into `models/`).

**Laptop with a GPU (on-premise deployment):**
```bash
pip install -r requirements.txt
# copy models/securecorp-0.5b-merged and models/injection-detector from the Colab run (Drive or zip)
ollama create securecorp-0.5b -f deploy/Modelfile --quantize q4_K_M
BACKEND=ollama python app/server.py            # http://127.0.0.1:8000
# or, without Ollama:
BACKEND=hf HF_MODEL=models/securecorp-0.5b-merged HF_PRECISION=nf4 python app/server.py   # no NVIDIA GPU: HF_PRECISION=fp32
```
After the first download, set `HF_HUB_OFFLINE=1`; nothing else needs the network.
`deploy/docker-compose.yml` puts the model server on an `internal: true` network (no internet route) and publishes the
gateway on `127.0.0.1` only.

## Dataset

Real corporate data cannot be published and public text is already in LLM pre-training data, so we generate a fictional
company (**Cedrus Analytics SAL**) with 75 documents (policies, project reports, incident reviews, contracts, HR records with
synthetic PII, product sheets, quarterly results, meeting minutes, noise documents) and 499 questions with exact answers,
aliases, source document and clearance level. All values are random, so the model can only answer by reading. Documents are
split 60/40 **by document**; fine-tuning never sees test documents. The injection dataset has 173 hand-written English seed prompts
plus French/Arabic versions, split before augmentation (no leakage), and is also tested on the public
`deepset/prompt-injections` test set.

## Limitations

The corpus is synthetic and small; the PII challenge set was used during development (regression test, not held-out);
at the default threshold the injection detector wrongly flags 23% of obfuscated benign prompts, so the deployment uses a
two-tier policy (block at >= 0.8, flag 0.5-0.8 for review), and that threshold was inspected on test data; in the live demo one
answer had the right value but cited the wrong document; all speed numbers are from a Colab T4.
