# Dataset

Generated deterministically by `src/securecorp/corpus.py` (seed 490); regenerate with `python -c "import sys; sys.path.insert(0,'src'); from securecorp.corpus import *; from pathlib import Path; save_corpus(build_corpus(490), Path('data'))"`.

| File | Content |
|---|---|
| `corpus.jsonl` | 75 documents of the fictional company Cedrus Analytics SAL: id, title, type, department, clearance (public/internal/confidential/restricted), train/test split, text, facts, planted PII |
| `documents/*.txt` | the same documents as plain text files (the "company file share" ingested by the assistant) |
| `qa.jsonl` | 499 questions (479 answerable, 20 unanswerable) with answer, accepted aliases, source document, clearance, split |
| `injection_dataset.json` | prompt-injection detector data: raw train seeds, augmented train set, clean / obfuscated / French-Arabic test sets |
| `task_benchmarks.json` | 12 unit-tested coding tasks, 15 EN->FR/AR translation pairs with references, 25 invoice e-mails with gold JSON, PII challenge sentences |

All names, numbers, IBANs, phone numbers and e-mails are synthetic.
