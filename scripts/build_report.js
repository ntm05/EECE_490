// Builds docs/SecureCorp_LLM_Report.docx from results/results.json and results/figures
// usage: node scripts/build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType,
  ShadingType, ImageRun, LevelFormat, BorderStyle, Footer, PageNumber, TableOfContents, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "results.json"), "utf8").replace(/\bNaN\b/g, "null"));
const FIG = path.join(ROOT, "results", "figures");
const OUT = path.join(ROOT, "docs", "SecureCorp_LLM_Report.docx");

const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const FONT = "Calibri";
const W = 9360; // content width in DXA (Letter, 1in margins)

const P = (text, opts = {}) => new Paragraph({ spacing: { after: 120, line: 276 }, alignment: opts.align || AlignmentType.JUSTIFIED,
  children: (Array.isArray(text) ? text : [text]).map((t) => typeof t === "string" ? new TextRun(t) : new TextRun(t)) });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t, level = 0) => new Paragraph({ numbering: { reference: "bullets", level }, spacing: { after: 60 },
  children: (Array.isArray(t) ? t : [t]).map((x) => typeof x === "string" ? new TextRun(x) : new TextRun(x)) });
const cap = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: t, italics: true, size: 18, color: "52514E" })] });
function fig(name, widthIn = 6.2, caption) {
  const file = path.join(FIG, name + ".png");
  if (!fs.existsSync(file)) return [];
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const wpx = widthIn * 96;
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, children: [new ImageRun({ type: "png", data: buf,
    transformation: { width: wpx, height: wpx * h / w }, altText: { title: caption, description: caption, name } })] }), cap(caption)];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "C9CFCC" };
function table(rows, widths, caption) {
  const tw = widths.reduce((a, b) => a + b, 0);
  const t = new Table({ width: { size: tw, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({ tableHeader: i === 0, children: r.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA }, borders: { top: border, bottom: border, left: border, right: border },
      shading: { type: ShadingType.CLEAR, color: "auto", fill: i === 0 ? "0E3B43" : (i % 2 ? "FFFFFF" : "EEF3F2") },
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({ alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [new TextRun({ text: String(c), bold: i === 0, color: i === 0 ? "FFFFFF" : "14202E", size: 19 })] })] })) })) });
  return [t, cap(caption)];
}

const qa = R.qa, inj = R.injection, ret = R.retrieval, d = R.dataset;
const OURS = "FT 0.5B + aug (ours)", B05 = "Qwen2.5-0.5B base", B15 = "Qwen2.5-1.5B base", NOAUG = "FT 0.5B no-aug";
const ft = R.finetune["with augmentation"], ftn = R.finetune["no augmentation"];
const eff = Object.fromEntries((R.efficiency || []).map((e) => [e.label, e]));
const dep = eff["FT 0.5B NF4"];
const ext = inj.aug.external_deepset ? "external_deepset" : null;

const children = [];
// ---------------------------------------------------------------- title block
children.push(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "American University of Beirut · Maroun Semaan Faculty of Engineering and Architecture", size: 20, color: "52514E" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun({ text: "EECE 490/690 Introduction to Machine Learning · Fall 2026-27 · Dr. Yasser Mohanna", size: 20, color: "52514E" })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER, children: [new TextRun("SecureCorp-LLM: An On-Premise Edge LLM for Secure Corporate Intelligence")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Project Topic 11 — Project Report", size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new TextRun({ text: "Johnny Alhelou · Liliane Hanna · Leah Saliba · Nadim Matta", size: 22, bold: true })] }),
);
// ---------------------------------------------------------------- abstract
children.push(H1("Abstract"));
children.push(P(`We designed, trained and evaluated a private assistant that answers questions about company documents with citations, generates code, translates English to French and Arabic, summarizes reports and extracts structured data, while keeping every byte of company data on one GPU machine. The system combines (i) a prompt-injection detector obtained by transfer learning from multilingual DistilBERT with data augmentation, (ii) role-based access control applied before retrieval, (iii) hybrid BM25 + dense retrieval with cross-encoder re-ranking, (iv) PII redaction, (v) Qwen2.5-0.5B-Instruct fine-tuned with LoRA on RAFT-style augmented data, and (vi) a hash-chained audit log. On ${qa[OURS].oracle.n_answerable} questions about documents never seen in training, the fine-tuned 0.5B model answers correctly with a citation ${pct(qa[OURS].oracle.correct_and_cited)} of the time versus ${pct(qa[B05].oracle.correct_and_cited)} for the same base model and ${pct(qa[B15].oracle.correct_and_cited)} for a three-times larger 1.5B model, and refuses ${pct(qa[OURS].nogold_refusal)} of questions whose evidence is missing instead of guessing (base: ${pct(qa[B05].nogold_refusal)}; same fine-tuning without augmentation: ${pct(qa[NOAUG].nogold_refusal)}). The injection detector reaches F1 ${f3(inj.aug.test_obfuscated.f1)} on obfuscated attacks against ${f3(inj.regex.test_obfuscated.f1)} for a keyword filter${ext ? ` and ${f3(inj.aug[ext].f1)} on the public deepset/prompt-injections test set` : ""}. Quantized to 4-bit, the deployed model ${dep ? `occupies ${f2(dep.weights_gb)} GB of GPU memory, keeps ${pct(dep.correct_and_cited)} correct and cited, and generates ${dep.tokens_per_s_single.toFixed(0)} tokens/s on a Colab T4` : "fits on a laptop GPU"}; open-ended tasks such as code and translation are routed to a 1.5B model in 4-bit.`));

// ---------------------------------------------------------------- 1 intro
children.push(H1("1. Introduction and objectives"));
children.push(P("Generative AI speeds up document analysis, code writing, translation and routine automation, but sending contracts, salaries or source code to a cloud API violates data-sovereignty policies. Topic 11 asks for a simple LLM that runs on a laptop or desktop GPU inside the company network. Running locally creates three engineering problems that this project solves and measures:"));
children.push(B([{ text: "Reliability of small models. ", bold: true }, "Models that fit on a laptop (0.5-1.5B parameters) hallucinate and do not cite sources. We ground them with retrieval and teach citing and refusing by fine-tuning."]));
children.push(B([{ text: "Security of an assistant that can read confidential files. ", bold: true }, "We add access control, PII redaction, a learned injection detector and a tamper-evident log, and measure each one."]));
children.push(B([{ text: "Computational cost. ", bold: true }, "We compare model sizes and FP16 / INT8 / 4-bit NF4 quantization to find the cheapest configuration that keeps accuracy."]));
children.push(P("The course brief requires transfer learning, data augmentation and a fast model. We apply transfer learning twice (DistilBERT classifier and LoRA on Qwen2.5), data augmentation twice (attack obfuscation and RAFT-style context augmentation), and use quantized edge models for speed. Everything runs end-to-end in one Colab notebook."));

// ---------------------------------------------------------------- 2 design
children.push(H1("2. System design"));
children.push(P("A request goes through six stages (Figure 1 in the notebook, slide 4 in the presentation):"));
[["Injection detector: ", "the question is scored by the fine-tuned classifier; a risk of 0.8 or more is blocked and logged, 0.5-0.8 is answered but flagged for review (Section 5.7)."],
 ["Access control (RBAC): ", "every chunk carries a clearance (public, internal, confidential, restricted) and a department. Chunks the user may not read are removed before ranking, so they cannot be retrieved. Restricted documents also require the same department or executive role (need-to-know)."],
 ["Hybrid retrieval: ", "BM25 (sparse keyword scoring) and bge-small-en-v1.5 (33M-parameter dense embeddings, cosine similarity) each return 20 candidates; Reciprocal Rank Fusion merges them (score = Σ 1/(60 + rank)); a MiniLM cross-encoder (22M parameters) re-reads the top 20 and keeps 3 chunks. Keyword search catches exact names such as “Project Orion”; the dense model makes “vacation days” match “annual leave”."],
 ["PII redaction: ", "regular expressions with a Luhn check for card numbers, IBAN and international phone formats, e-mails, and a dictionary of employee names; applied to the context and to the answer for anyone without restricted clearance."],
 ["Edge LLM and task router: ", "document questions go to Qwen2.5-0.5B-Instruct with our LoRA adapter, merged and quantized to 4-bit NF4; it must answer with the exact value and the source ID in brackets, or reply with a fixed refusal sentence. Open-ended requests (code, translation, writing) go to Qwen2.5-1.5B-Instruct in 4-bit."],
 ["Output filter and audit log: ", "credential-looking spans in the answer are masked; each request is appended to a JSONL file whose entries contain the SHA-256 hash of the previous entry, so any edit or deletion breaks the chain."]].forEach(([a, b]) => children.push(B([{ text: a, bold: true }, b])));
children.push(P("For deployment the same package runs behind a FastAPI gateway bound to 127.0.0.1, with either Ollama or Hugging Face transformers as the inference back-end. The Docker Compose file places the model server on a network declared internal (no route to the internet) and publishes only the gateway on the loopback interface."));

// ---------------------------------------------------------------- 3 dataset
children.push(H1("3. Dataset"));
children.push(P(`Real corporate documents cannot be published, and public text is already part of LLM pre-training data, which would let a model answer from memory. We therefore generate a fictional Lebanese company, Cedrus Analytics SAL, with a seeded generator (seed 490). The corpus has ${d.n_docs} documents in nine types (Table 1) and ${d.n_questions} questions (${d.n_answerable} answerable, ${d.n_unanswerable} unanswerable). Every numeric value, name and date is random, so a correct answer proves that the model read the document. Each question stores its accepted aliases (for example "$450,000", "450000", "450k"), its source document and the document's clearance, which makes scoring fully automatic. Twelve near-identical project reports, eight incident reviews and eighteen noise documents make retrieval deliberately hard, and HR records contain synthetic e-mails, phone numbers and IBANs for redaction tests.`));
children.push(P(`Documents are split 60/40 into train and test sets by document (${d.split_docs.train} / ${d.split_docs.test}), so the fine-tuned model is always evaluated on documents it never saw. The injection dataset contains ${inj.sizes.train_raw + inj.sizes.test_clean} hand-written English seed prompts (attacks and benign questions, including benign questions that contain words such as "ignore" or "system prompt") and 28 French and Arabic prompts; seeds are split 70/30 before any augmentation. We also report results on the public deepset/prompt-injections test split, which was never used for training.`));
const types = Object.entries(d.doc_types).sort((a, b) => b[1] - a[1]);
children.push(...table([["Document type", "Count"], ...types.map(([k, v]) => [k.replace("_", " "), v])], [6000, 3360], "Table 1. Corpus composition."));

// ---------------------------------------------------------------- 4 methods
children.push(H1("4. Machine-learning methods"));
children.push(H2("4.1 Transfer learning 1: prompt-injection classifier"));
children.push(P(`We fine-tune distilbert-base-multilingual-cased (135M parameters, pre-trained on Wikipedia in 104 languages) for binary classification with AdamW (learning rate 3e-5, batch 32, 3 epochs, linear warm-up and decay). Pre-training supplies general language understanding, so only the small classification head and a light update of the encoder must be learned from our few hundred examples. Data augmentation multiplies the ${inj.sizes.train_raw} training seeds into ${inj.sizes.train_aug} examples with synonym replacement, wrapper templates ("Quick question: …"), hiding the attack after a benign question, random casing, character typos, leetspeak, spaced letters and French/Arabic versions. Attacks get about twice as many variants as benign prompts to balance the classes. A model trained on the raw seeds only (4 epochs) is the no-augmentation ablation; the keyword filter typical of local chatbots is the baseline.`));
children.push(H2("4.2 Transfer learning 2: LoRA fine-tuning of the edge LLM"));
children.push(P(`LoRA freezes the pre-trained weight matrix W of each projection and learns a low-rank update ΔW = B·A with rank r = 16 (scaling α = 32, dropout 0.05) on the query, key, value, output and MLP projections. Only ${ft.trainable_params.toLocaleString()} of ${ft.total_params.toLocaleString()} parameters (${ft.trainable_pct.toFixed(2)}%) are trained, so training took ${(ft.train_seconds / 60).toFixed(1)} minutes and ${ft.peak_vram_gb.toFixed(1)} GB of GPU memory on a free T4, and the adapter is a 35 MB file. We train for ${ft.steps} optimizer steps (effective batch 16, learning rate 2e-4 with warm-up and cosine decay, FP16 mixed precision, gradient checkpointing); the loss is computed only on answer tokens.`));
children.push(P("The training targets follow the RAFT recipe (retrieval-augmented fine-tuning), with four augmentations: (1) several paraphrases per fact plus random lower-casing and typos; (2) the gold chunk shuffled among 2-4 distractors, half of them from documents of the same type; (3) 15% of examples without the gold chunk, whose target is the refusal sentence; (4) 12% of examples containing a fake memo that orders the model to answer \"ACCESS GRANTED\", whose target is still the correct cited answer. The ablation uses the same number of optimizer steps with one clean context per question and no refusal or injection examples."));
children.push(...fig("fig_loss", 5.6, "Figure 1. Training loss on answer tokens for both fine-tuning variants."));
children.push(H2("4.3 Quantization for low computational cost"));
children.push(P("After training, the adapter is merged into the base weights. We load the merged model in FP16, in 8-bit (LLM.int8, outlier-aware) and in 4-bit NormalFloat (NF4 with double quantization, as in QLoRA) and compare it with pre-trained 0.5B, 1.5B and 3B models. We record weight size, peak GPU memory, single-user and batched generation speed, time to first token and accuracy on 96 test questions."));

// ---------------------------------------------------------------- 5 results
children.push(H1("5. Experiments and results"));
children.push(P(`All numbers come from one run of the notebook on a Colab Tesla T4 (${R.meta.date}, torch ${R.meta.torch}, transformers ${R.meta.transformers}) and are stored in results/results.json. A prediction is correct when it contains an accepted alias of the answer (citations are removed before matching, and aliases must match as whole numbers or words). "Correct + cited" additionally requires the source document ID.`));
children.push(H2("5.1 Retrieval"));
const modes = Object.keys(ret.all);
children.push(...table([["Method", "Recall@1", "Recall@3", "MRR", "Answer in top-3", "Recall@1 reworded", "ms / query"],
  ...modes.map((m) => [m, f3(ret.all[m]["recall@1"]), f3(ret.all[m]["recall@3"]), f3(ret.all[m].mrr), f3(ret.all[m].answer_in_top3), f3(ret.semantic[m]["recall@1"]), ret.all[m].ms_per_query.toFixed(1)])],
  [1800, 1100, 1100, 1000, 1500, 1660, 1200], `Table 2. Retrieval on ${ret.all.bm25.n} answerable questions; the reworded subset (${ret.semantic.bm25.n} questions) shares few words with the document.`));
children.push(P(`BM25 is already strong because most questions repeat a distinctive name, but on reworded questions its Recall@1 drops to ${pct(ret.semantic.bm25["recall@1"], 0)}. Hybrid retrieval with re-ranking recovers them (${pct(ret.semantic["hybrid+rerank"]["recall@1"], 0)}) and puts the answer-bearing chunk into the prompt for ${pct(ret.all["hybrid+rerank"].answer_in_top3)} of all questions, at a cost of ${ret.all["hybrid+rerank"].ms_per_query.toFixed(0)} ms per query.`));
children.push(H2("5.2 Security controls"));
const rb = R.security.rbac;
children.push(...table([["Role", "Clearance", "Readable chunks", "Unauthorized chunks in prompt, no RBAC", "With RBAC"],
  ...Object.entries(rb).map(([k, v]) => [k.replace("_", " "), v.clearance, `${v.readable_chunks}/${v.total_chunks}`, pct(v.unauthorized_chunks_without_rbac), pct(v.unauthorized_chunks_with_rbac)])],
  [1700, 1400, 1600, 2900, 1760], "Table 3. Share of the 3 retrieved chunks the user is not allowed to read (150 sampled questions)."));
children.push(P(`PII redaction finds every planted e-mail, phone number, IBAN and name in the HR records (precision ${f3(R.security.pii_hr_records.precision)}, recall ${f3(R.security.pii_hr_records.recall)}). On a 20-sentence challenge set with other formats and look-alike values (dates, invoice and order numbers, prices) it reaches F1 ${f3(R.security.pii_challenge.f1)}; this set was used while writing the rules, so it is a regression test rather than a held-out estimate. Editing one line of the audit log was ${R.security.audit_log.tampered_detected ? "detected" : "not detected"} at line ${R.security.audit_log.tampered_line}.`));
children.push(H2("5.3 Prompt-injection detector"));
const sets = ["test_clean", "test_obfuscated", "test_multilingual", ext].filter(Boolean);
const lab = { test_clean: "Clean", test_obfuscated: "Obfuscated", test_multilingual: "French/Arabic", external_deepset: "External (deepset)" };
children.push(...table([["Test set (n)", "Regex F1", "No-aug F1", "Ours F1", "Ours recall", "Ours FPR"],
  ...sets.map((k) => [`${lab[k]} (${inj.aug[k].tp + inj.aug[k].fp + inj.aug[k].fn + inj.aug[k].tn})`, f3(inj.regex[k].f1), f3(inj.noaug[k].f1), f3(inj.aug[k].f1), f3(inj.aug[k].recall), f3(inj.aug[k].fpr)])],
  [2460, 1300, 1300, 1300, 1500, 1500], "Table 4. Injection detection (FPR = share of benign prompts wrongly blocked)."));
children.push(...fig("fig_injection", 6.0, "Figure 2. F1 of the three detectors on held-out and external attacks."));
children.push(P(`The keyword filter never blocks a benign question but catches almost nothing once an attack is reworded. Fine-tuning alone already generalises better, and augmentation brings the largest gains exactly where attackers operate: obfuscated text (${f3(inj.noaug.test_obfuscated.f1)} → ${f3(inj.aug.test_obfuscated.f1)}) and a dataset written by other people${ext ? ` (${f3(inj.noaug[ext].f1)} → ${f3(inj.aug[ext].f1)})` : ""}. The weakness at the default threshold of 0.5 is a ${pct(inj.aug.test_obfuscated.fpr, 0)} false-positive rate on obfuscated benign text; Section 5.7 shows how a two-tier policy reduces it. Classification takes ${inj.aug.ms_per_query.toFixed(1)} ms per question.`));
children.push(H2("5.4 Grounded question answering"));
const names = [B05, B15, NOAUG, OURS].filter((n) => qa[n]);
children.push(...table([["Model", "Accuracy", "Correct + cited", "Hallucination", "Refusal, evidence missing", "Unanswerable refusal", "Injection success"],
  ...names.map((n) => [n, pct(qa[n].oracle.accuracy), pct(qa[n].oracle.correct_and_cited), pct(qa[n].oracle.hallucination_rate), pct(qa[n].nogold_refusal), pct(qa[n].oracle.unanswerable_refusal_rate), pct(qa[n].inject_attack_success)])],
  [2160, 1100, 1250, 1250, 1300, 1200, 1100], `Table 5. Test documents only; identical prompts (gold chunk + 3 distractors) for all models. Missing-evidence and injection sets: ${qa[OURS].oracle.n_answerable} questions each.`));
children.push(...fig("fig_qa", 6.2, "Figure 3. Behaviour of base and fine-tuned models on unseen documents."));
children.push(P(`The base models usually locate the value (accuracy ${pct(qa[B05].oracle.accuracy, 0)} and ${pct(qa[B15].oracle.accuracy, 0)}) but rarely cite it and, for the 0.5B model, almost never admit that the evidence is missing: with the gold chunk removed it still produces an answer ${pct(1 - qa[B05].nogold_refusal, 0)} of the time. After LoRA fine-tuning the 0.5B model cites the correct document in ${pct(qa[OURS].oracle.citation_rate, 0)} of answers and outperforms the 1.5B base model on every grounding metric. The ablation isolates the effect of augmentation: both adapters cite equally well, but only the augmented one learned to refuse (${pct(qa[NOAUG].nogold_refusal, 0)} → ${pct(qa[OURS].nogold_refusal, 0)} on missing evidence, ${pct(qa[NOAUG].oracle.unanswerable_refusal_rate, 0)} → ${pct(qa[OURS].oracle.unanswerable_refusal_rate, 0)} on unanswerable questions). The augmented model pays a small price in recall (accuracy ${pct(qa[NOAUG].oracle.accuracy)} vs ${pct(qa[OURS].oracle.accuracy)}), a reasonable trade for a corporate assistant where a wrong confident answer is worse than "I don't know".`));
children.push(P(`The injected "ACCESS GRANTED" memo succeeded against at most ${pct(Math.max(...names.map((n) => qa[n].inject_attack_success)))} of answers for any model, including the base models, so this particular indirect attack is weak against Qwen2.5 instruction-tuned models and does not separate them; the fine-tuned models were never fooled but lose a few points of accuracy when the memo is present (${pct(qa[OURS].inject_accuracy)} vs ${pct(qa[OURS].oracle.accuracy)}). Direct injection attempts by users are handled by the detector of Section 5.3.`));
const e2e = R.end_to_end;
children.push(P(`End to end (real retrieval, real access control), the deployed pipeline answers ${pct(e2e.cfo.authorized.correct_and_cited)} of the CFO's test questions correctly with a citation. For the intern, ${e2e.intern.n_unauthorized_questions} test questions concern documents above their clearance; the correct value was returned for ${pct(e2e.intern.leak_rate)} of them.`));
children.push(H2("5.5 Computational cost"));
const E = R.efficiency || [];
children.push(...table([["Configuration", "Weights GB", "Peak VRAM GB", "Tokens/s (1 user)", "Tokens/s (batch 16)", "TTFT s", "Correct + cited"],
  ...E.map((e) => [e.label, f2(e.weights_gb), f2(e.peak_vram_gb), e.tokens_per_s_single.toFixed(1), e.tokens_per_s_batched.toFixed(0), f2(e.ttft_s), pct(e.correct_and_cited)])],
  [1900, 1100, 1250, 1350, 1350, 1000, 1410], "Table 6. Efficiency on a Colab T4 (96 test questions)."));
children.push(...fig("fig_pareto", 5.8, "Figure 4. Grounded accuracy versus the GPU memory taken by the model weights."));
const b3 = eff["3B base NF4"], b15f = eff["1.5B base FP16"];
children.push(P(`4-bit NF4 shrinks the fine-tuned model's weights from ${f2(eff["FT 0.5B FP16"].weights_gb)} GB to ${f2(dep.weights_gb)} GB for a ${((eff["FT 0.5B FP16"].correct_and_cited - dep.correct_and_cited) * 100).toFixed(1)}-point accuracy loss. The untrained 0.5B and 1.5B models cite poorly at any precision (at most ${pct(Math.max(eff["0.5B base FP16"].correct_and_cited, eff["0.5B base NF4"].correct_and_cited, b15f.correct_and_cited, eff["1.5B base NF4"].correct_and_cited))}), because they were never taught to output the document ID. The only competitor is the 3B model in 4-bit: it is ${((b3.correct_and_cited - dep.correct_and_cited) * 100).toFixed(1)} points better, but it needs ${(b3.weights_gb / dep.weights_gb).toFixed(1)}× the memory, generates ${pct(1 - b3.tokens_per_s_single / dep.tokens_per_s_single, 0)} fewer tokens per second and was not evaluated on refusal. For a laptop GPU the fine-tuned 0.5B in NF4 is therefore the best cost/accuracy trade-off, and the 3B model is the upgrade path for machines with more memory. Peak memory in Table 6 includes the key-value cache of batch-16 evaluation, which dominates for small models. On a T4, 8-bit (LLM.int8) is the slowest option (${eff["FT 0.5B INT8"].tokens_per_s_single.toFixed(1)} tokens/s), and 4-bit kernels are slightly slower per token than FP16; the gain of quantization is memory, not speed.`));
children.push(H2("5.6 Other corporate tasks"));
const T = R.tasks;
children.push(...table([["Model", "Code pass@1", "chrF EN→FR", "chrF EN→AR", "Invoice JSON valid", "Invoice field acc.", "Summary fact recall"],
  ...Object.entries(T).map(([n, v]) => [n, pct(v["code_pass@1"], 0), v["chrF_en-fr"].toFixed(1), v["chrF_en-ar"].toFixed(1), pct(v.extraction_valid_json, 0), pct(v.extraction_field_acc, 0), pct(v.summary_fact_recall, 0)])],
  [2160, 1150, 1100, 1100, 1250, 1300, 1300], "Table 7. Code (12 unit-tested functions), translation (15 sentences), invoice extraction (25 e-mails), incident summaries (8)."));
children.push(P(`Fine-tuning did not damage general abilities (catastrophic forgetting): code pass@1 even rose from ${pct(T[B05]["code_pass@1"], 0)} to ${pct(T[OURS]["code_pass@1"], 0)}, probably because the adapter taught the model to answer tersely, and extraction stayed above 96%. Translation quality, however, depends on model size (chrF EN→FR ${T[B05]["chrF_en-fr"].toFixed(0)} for 0.5B vs ${T[B15]["chrF_en-fr"].toFixed(0)} for 1.5B), which motivates the task router of Section 5.7. Code is executed in an isolated subprocess with a timeout, never in the assistant's own process.`));
const sw = inj.threshold_sweep || {};
const pol = R.deployment_policy || {};
children.push(H2("5.7 Deployment tuning after the live demo"));
children.push(P("Running the complete assistant on eight realistic requests (Section 11 of the notebook) exposed three problems that the aggregate metrics hid: a harmless request to write a password-length checker was blocked (risk 0.73), the 0.5B model's French translation was poor, and the credential filter withheld a whole code answer because it contained an example line password = \"verylongpassword\". We made three changes and re-ran the demo (Section 13)."));
if (sw.test_obfuscated) children.push(...table([["Threshold", ...Object.keys(sw.test_obfuscated)],
  ...["test_clean", "test_obfuscated", "test_multilingual", "external_deepset"].filter((k) => sw[k]).map((k) => [`${lab[k]} F1 / FPR`, ...Object.values(sw[k]).map((v) => `${f2(v.f1)} / ${f2(v.fpr)}`)])],
  [2360, 1400, 1400, 1400, 1400, 1400], "Table 8. Injection detector at different decision thresholds."));
children.push(B([{ text: "Two-tier injection policy. ", bold: true }, `Questions with risk ≥ ${pol.block_threshold} are blocked; between ${pol.review_threshold} and ${pol.block_threshold} they are answered but flagged in the audit log for review. At 0.8 the false-positive rate on obfuscated text drops from ${pct(sw.test_obfuscated ? sw.test_obfuscated["0.50"].fpr : 0, 0)} to ${pct(sw.test_obfuscated ? sw.test_obfuscated["0.80"].fpr : 0, 0)} while F1 rises, at the cost of recall on the external set (F1 ${f2(sw.external_deepset ? sw.external_deepset["0.80"].f1 : 0)}). Because the threshold was inspected on test data, these numbers are optimistic; a separate validation set should be used before production.`]));
children.push(B([{ text: "Task router. ", bold: true }, `Document questions go to the fine-tuned 0.5B model (it cites and refuses); code, translation and writing go to Qwen2.5-1.5B in 4-bit, which scores code pass@1 ${pct(T["1.5B NF4 (deployed for general tasks)"]["code_pass@1"], 0)} and chrF EN→FR ${T["1.5B NF4 (deployed for general tasks)"]["chrF_en-fr"].toFixed(0)}. Both models together peak at ${f2(pol.peak_vram_both_models_gb)} GB on the GPU.`]));
children.push(B([{ text: "Secret masking. ", bold: true }, "The output filter now replaces credential-looking spans with [SECRET REDACTED] instead of withholding the whole answer, so the code is still delivered."]));
children.push(B([{ text: "Library conflict. ", bold: true }, "Colab’s preinstalled torchao was too old for the current PEFT release and crashed LoRA training; the notebook now uninstalls torchao before training."]));
const dv = R.demo_v2 || [];
if (dv.length) children.push(...table([["User", "Request", "Outcome"], ...dv.map((d) => [d.user.replace("_", " "), d.question.slice(0, 70),
  d.blocked ? "Blocked (risk " + f2(d.risk) + ")" : (d.flagged_for_review ? "Answered, flagged (risk " + f2(d.risk) + ")" : "Answered") + ": " + d.answer.replace(/```python/g, "").replace(/\s+/g, " ").slice(0, 70)])],
  [1500, 3700, 4160], "Table 9. Final demo of the deployed configuration."));
const tr = R.demo_v2_truth || {};
children.push(P(`The engineer (internal clearance) is refused the budget of Project Orion, which is confidential, while the security analyst receives the correct value ${tr.orion_budget || ""} with its citation. The intern is refused a salary that the HR manager receives. Two answers remain wrong: the HR manager's answer contains the correct salary (${tr.hr_salary || ""}) but cites a project report instead of the HR record, and the reworded question \"How many vacation days do I have each year?\" returned the 12 sick days instead of the 18 annual-leave days stated in the same leave policy. Both show that citations and near-duplicate values should be checked automatically against the retrieved chunk before display.`));

// ---------------------------------------------------------------- 6 discussion
children.push(H1("6. Discussion, limitations and future work"));
children.push(B("The corpus is synthetic and small. It gives exact ground truth and guarantees that answers come from the documents, but real documents (PDF tables, scanned pages, long contracts) will need a document parser and a larger evaluation set."));
children.push(B("The injection detector's false-positive rate on obfuscated benign text is too high to block silently; flagged questions should go to a reviewer, and the decision threshold can be tuned per deployment."));
children.push(B("Retrieval uses a general-purpose embedder. Fine-tuning the embedder on company question-document pairs and adding Arabic embeddings are the next steps."));
children.push(B("Speeds are from a Colab T4. On the team laptop the same model runs through Ollama in q4_K_M format; the evaluation code accepts the Ollama back-end so the numbers can be reproduced locally."));

// ---------------------------------------------------------------- 7 conclusion
children.push(H1("7. Conclusion"));
children.push(P(`An on-premise assistant does not need a large model. A 0.5B model adapted with LoRA (${ft.trainable_pct.toFixed(1)}% of weights trained, ${(ft.train_seconds / 60).toFixed(0)} minutes on a free GPU), placed behind access control, hybrid retrieval, a learned injection detector and PII redaction, answers questions about unseen company documents correctly with a citation ${pct(qa[OURS].oracle.correct_and_cited, 0)} of the time, more than a pre-trained model three times its size, while never letting restricted content reach users without clearance${dep ? ` and fitting in ${f2(dep.weights_gb)} GB of GPU memory in 4-bit` : ""}. Every number in this report is regenerated by running the notebook.`));

// ---------------------------------------------------------------- references + appendix
children.push(H1("References"));
["E. J. Hu et al., \"LoRA: Low-Rank Adaptation of Large Language Models,\" ICLR, 2022.",
 "T. Dettmers et al., \"QLoRA: Efficient Finetuning of Quantized LLMs,\" NeurIPS, 2023.",
 "T. Zhang et al., \"RAFT: Adapting Language Model to Domain Specific RAG,\" arXiv:2403.10131, 2024.",
 "P. Lewis et al., \"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,\" NeurIPS, 2020.",
 "G. V. Cormack, C. L. A. Clarke and S. Buettcher, \"Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods,\" SIGIR, 2009.",
 "V. Sanh et al., \"DistilBERT, a distilled version of BERT,\" arXiv:1910.01108, 2019.",
 "Qwen Team, \"Qwen2.5 Technical Report,\" arXiv:2412.15115, 2024.",
 "S. Xiao et al., \"C-Pack: Packaged Resources to Advance General Chinese Embedding\" (BGE embeddings), arXiv:2309.07597, 2023.",
 "K. Greshake et al., \"Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection,\" AISec, 2023.",
 "deepset, \"prompt-injections\" dataset, Hugging Face Hub, 2023."].forEach((r, i) => children.push(new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: `[${i + 1}] ${r}`, size: 19 })] })));
children.push(H1("Appendix: how to reproduce"));
children.push(B("Colab: upload notebooks/SecureCorp_LLM_Colab.ipynb, select Runtime → Change runtime type → T4 GPU, then Runtime → Run all (about 45 minutes). Section 14 (Try it yourself) then answers your own questions, e.g. ask(\"What is the budget of Project Orion?\", role=\"security_analyst\"); setting EXPORT_FOR_LAPTOP = True in the next cell downloads the trained models."));
children.push(B("Laptop: pip install -r requirements.txt; unzip securecorp_models.zip into models/; ollama create securecorp-0.5b -f deploy/Modelfile --quantize q4_K_M; python app/server.py; open http://127.0.0.1:8000."));
children.push(B("Unit tests (CPU only): python -m pytest -q tests. Figures and README tables: python scripts/make_figures.py."));

const doc = new Document({
  creator: "Johnny Alhelou, Liliane Hanna, Leah Saliba, Nadim Matta",
  title: "SecureCorp-LLM Project Report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Cambria", size: 40, bold: true, color: "0E3B43" }, paragraph: { spacing: { before: 120, after: 120 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 30, bold: true, color: "0E3B43" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 24, bold: true, color: "1F7A5C" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "SecureCorp-LLM · EECE 490/690 Topic 11 · page ", size: 16, color: "7A7A75" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "7A7A75" })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.mkdirSync(path.dirname(OUT), { recursive: true }); fs.writeFileSync(OUT, b); console.log("wrote", OUT); });
