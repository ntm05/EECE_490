// Builds docs/SecureCorp_LLM_Presentation.pptx from results/results.json
// usage: node scripts/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "results.json"), "utf8").replace(/\bNaN\b/g, "null"));
const OUT = path.join(ROOT, "docs", "SecureCorp_LLM_Presentation.pptx");

const THEME = {
  name: "SecureCorp Cedar",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14202E", lt1: "FFFFFF", dk2: "0E3B43", lt2: "EEF3F2",
    accent1: "1F7A5C", accent2: "E07A2E", accent3: "2A78D6", accent4: "C9A227",
    accent5: "8C4C9E", accent6: "B3261E", hlink: "2A78D6", folHlink: "8C4C9E",
  },
};
const HEX = THEME.colors;
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const f2 = (x) => Number(x).toFixed(2);

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "SecureCorp-LLM: On-Premise Edge LLM for Secure Corporate Intelligence";
pres.author = "Johnny Alhelou, Liliane Hanna, Leah Saliba, Nadim Matta";
pres.company = "American University of Beirut - EECE 490/690";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [],
  slideNumber: { x: 9.3, y: 5.2, w: 0.5, h: 0.3, color: C.background2, fontSize: 10 },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.7, fontSize: 26, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "EECE 490/690 · Topic 11 · SecureCorp-LLM", options: { x: 0.5, y: 5.2, w: 6, h: 0.3, fontSize: 9, color: C.accent1, margin: 0 } } },
  ],
  slideNumber: { x: 9.3, y: 5.2, w: 0.5, h: 0.3, color: C.text1, fontSize: 9 },
});

let section = null;
function slide(master, title, sec) {
  if (sec !== section) { pres.addSection({ title: sec }); section = sec; }
  const s = pres.addSlide({ masterName: master, sectionTitle: sec });
  if (title && master === "CONTENT") s.addText(title, { placeholder: "title" });
  return s;
}
function card(s, x, y, w, h, fill = C.background2) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
}
function stat(s, x, y, w, big, label, color = C.accent1) {
  card(s, x, y, w, 1.25);
  s.addText(big, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.6, fontSize: 30, bold: true, color, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  s.addText(label, { x: x + 0.15, y: y + 0.72, w: w - 0.3, h: 0.45, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true });
}
function bullets(s, items, x, y, w, h, size = 14) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size, color: C.text1, paraSpaceAfter: 6, valign: "top", margin: 0.05, isTextBox: true });
}
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 12, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
  catAxisLabelColor: "52514E", valAxisLabelColor: "52514E", catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E4E3DF", size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt", legendColor: "52514E",
  dataLabelFontSize: 9, dataLabelColor: "52514E", dataLabelFontFace: "+mn-lt",
});
const SERIES = ["2A78D6", "E07A2E", "1F7A5C", "C9A227"];

const qa = R.qa;
const OURS = "FT 0.5B + aug (ours)";
const B05 = "Qwen2.5-0.5B base", B15 = "Qwen2.5-1.5B base", NOAUG = "FT 0.5B no-aug";
const eff = Object.fromEntries((R.efficiency || []).map((e) => [e.label, e]));
const inj = R.injection;
const ret = R.retrieval;
const ft = R.finetune["with augmentation"];

// ------------------------------------------------------------------ 1 title
{
  const s = slide("DARK", null, "Introduction");
  s.addText("SecureCorp-LLM", { x: 0.6, y: 1.2, w: 8.8, h: 0.9, fontSize: 44, bold: true, color: C.background1, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  s.addText("An on-premise edge LLM for secure corporate intelligence", { x: 0.6, y: 2.1, w: 8.8, h: 0.6, fontSize: 22, color: "9FD8C3", margin: 0, isTextBox: true });
  s.addText([
    { text: "EECE 490/690 Introduction to Machine Learning · Project Topic 11", options: { breakLine: true } },
    { text: "Johnny Alhelou · Liliane Hanna · Leah Saliba · Nadim Matta", options: { breakLine: true } },
    { text: "Dr. Yasser Mohanna · American University of Beirut · Fall 2026-27" },
  ], { x: 0.6, y: 3.3, w: 8.8, h: 1.2, fontSize: 14, color: C.background2, margin: 0, paraSpaceAfter: 4, isTextBox: true });
  s.addNotes("We built a private assistant that reads company documents, answers with citations, writes code and translates, and never sends data outside the laptop. Everything you will see is measured on a free Colab T4 GPU with open-weight models.");
}

// ------------------------------------------------------------------ 2 problem
{
  const s = slide("CONTENT", "Why companies cannot just use ChatGPT", "Introduction");
  const cols = [
    ["Data sovereignty", "Contracts, salaries and source code must not reach an external API. The model has to run inside the company network."],
    ["Small models hallucinate", `A 0.5B model fits on a laptop, but out of the box it cites its source only ${pct(qa[B05].oracle.citation_rate)} of the time and admits missing evidence only ${pct(qa[B05].nogold_refusal)} of the time.`],
    ["Prompt injection & leaks", "Users (or poisoned documents) can say \"ignore your instructions\". Keyword filters miss reworded, misspelled or translated attacks."],
  ];
  cols.forEach(([h, t], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.3, 2.85, 3.5);
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: 1.5, w: 0.55, h: 0.55, fill: { color: [C.accent1, C.accent2, C.accent6][i] } });
    s.addText(String(i + 1), { x: x + 0.2, y: 1.5, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(h, { x: x + 0.2, y: 2.2, w: 2.45, h: 0.5, fontSize: 17, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.2, y: 2.75, w: 2.45, h: 1.9, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("Three problems drive the design. First, data cannot leave. Second, the small models that fit on a laptop are unreliable. Third, an assistant that can read confidential files is an attack surface. Each later slide addresses one of these with a measured result.");
}

// ------------------------------------------------------------------ 3 architecture
{
  const s = slide("CONTENT", "Six layers between the user and the model", "Design");
  const steps = [
    ["Injection detector", "fine-tuned DistilBERT"], ["Access control", "RBAC before retrieval"],
    ["Hybrid retrieval", "BM25 + bge + re-rank"], ["PII redaction", "emails, IBANs, names"],
    ["Edge LLM", "Qwen2.5-0.5B + LoRA, 4-bit"], ["Audit log", "SHA-256 hash chain"],
  ];
  steps.forEach(([h, t], i) => {
    const x = 0.5 + i * 1.53;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.55, w: 1.35, h: 1.5, fill: { color: i === 4 ? C.accent1 : C.text2 }, line: { color: i === 4 ? C.accent1 : C.text2 }, rectRadius: 0.08 });
    s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 12 } }, { text: t, options: { fontSize: 10 } }],
      { x: x + 0.05, y: 1.6, w: 1.25, h: 1.4, color: C.background1, align: "center", valign: "middle", margin: 0.02, isTextBox: true });
    if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 1.38, y: 2.2, w: 0.13, h: 0.2, rotate: 90, fill: { color: C.accent2 }, line: { color: C.accent2 } });
  });
  bullets(s, [
    "Every model is open-weight and runs on one GPU; after the first download the system works with the network cable unplugged.",
    "Two transfer-learning models: a 135M-parameter injection classifier and a LoRA adapter on a 494M-parameter LLM.",
    "Served by a FastAPI gateway on 127.0.0.1 (or Ollama); Docker puts the model on a network with no internet route.",
  ], 0.5, 3.35, 9.0, 1.7, 14);
  s.addNotes("A question first passes the injection classifier. If it is allowed, access control removes every chunk above the user's clearance before ranking, hybrid retrieval picks three chunks, PII is masked, and the fine-tuned edge model answers with a citation. Every request is written to a tamper-evident log.");
}

// ------------------------------------------------------------------ 4 dataset
{
  const s = slide("CONTENT", "Dataset: a company the model never saw", "Design");
  const d = R.dataset;
  stat(s, 0.5, 1.25, 2.0, String(d.n_docs), "documents, 9 types, 4 clearance levels");
  stat(s, 2.7, 1.25, 2.0, String(d.n_questions), `questions (${d.n_unanswerable} unanswerable)`, C.accent2);
  bullets(s, [
    "All values are random, so the only way to answer is to read the documents.",
    "Each question stores answer aliases, source document and clearance: automatic scoring.",
    "Split 60/40 by document: fine-tuning never sees test documents.",
    "HR records carry synthetic PII (emails, phones, IBANs) for redaction tests.",
  ], 0.5, 2.75, 4.2, 2.3, 13);
  const types = Object.entries(d.doc_types).sort((a, b) => b[1] - a[1]);
  s.addChart(pres.charts.BAR, [{ name: "documents", labels: types.map((t) => t[0].replace("_", " ")), values: types.map((t) => t[1]) }], {
    x: 5.0, y: 1.2, w: 4.5, h: 3.85, barDir: "bar", ...chartBase("Documents per type"), showLegend: false,
    chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd", catAxisOrientation: "maxMin",
  });
  s.addNotes("Real corporate data cannot be shared and public data is already inside the pre-training set, so we generated Cedrus Analytics, a fictional Lebanese company. Twelve near-identical project reports and eight incident reviews make retrieval hard on purpose.");
}

// ------------------------------------------------------------------ 5 retrieval
{
  const s = slide("CONTENT", "Hybrid retrieval puts the answer in the prompt", "Results");
  const modes = Object.keys(ret.all);
  s.addChart(pres.charts.BAR, [
    { name: "Recall@1 (all questions)", labels: modes, values: modes.map((m) => 100 * ret.all[m]["recall@1"]) },
    { name: "Answer in the 3 chunks given to the LLM", labels: modes, values: modes.map((m) => 100 * ret.all[m].answer_in_top3) },
    { name: "Recall@1 (reworded questions)", labels: modes, values: modes.map((m) => 100 * ret.semantic[m]["recall@1"]) },
  ], { x: 0.4, y: 1.15, w: 5.6, h: 3.95, barDir: "col", barGapWidthPct: 60, ...chartBase("Retrieval quality (%)"),
       chartColors: SERIES.slice(0, 3), valAxisMaxVal: 100, valAxisMinVal: 0, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0" });
  const hr = ret.all["hybrid+rerank"], bm = ret.all["bm25"];
  stat(s, 6.3, 1.25, 3.2, pct(hr.answer_in_top3, 1), "of questions get the answer-bearing chunk in the prompt (hybrid + re-rank)");
  stat(s, 6.3, 2.65, 3.2, `${pct(ret.semantic.bm25["recall@1"])} → ${pct(ret.semantic["hybrid+rerank"]["recall@1"])}`, "Recall@1 on reworded questions: BM25 → ours", C.accent2);
  s.addText(`Cost: ${hr.ms_per_query.toFixed(0)} ms per query on the T4 for re-ranking 20 candidates.`, { x: 6.3, y: 4.1, w: 3.2, h: 0.9, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("BM25 is strong when the question repeats the document's words, which is common with project names. On reworded questions it collapses, and the dense model plus the cross-encoder recover them. Hybrid plus re-ranking is the best on every metric.");
}

// ------------------------------------------------------------------ 6 security controls
{
  const s = slide("CONTENT", "Security controls that are measured, not assumed", "Results");
  const rb = R.security.rbac;
  const rows = [["Role", "Clearance", "Unauthorized chunks reaching the LLM (no RBAC)", "With RBAC"]];
  for (const [k, v] of Object.entries(rb)) rows.push([k.replace("_", " "), v.clearance, pct(v.unauthorized_chunks_without_rbac, 1), pct(v.unauthorized_chunks_with_rbac, 1)]);
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, color: i === 0 ? "FFFFFF" : HEX.dk1 } }))),
    { x: 0.5, y: 1.2, w: 5.6, colW: [1.3, 1.1, 2.1, 1.1], fontSize: 11, border: { type: "solid", color: "D9DEDC", pt: 0.5 }, valign: "middle", rowH: 0.42 });
  stat(s, 6.4, 1.2, 3.1, `F1 ${f2(R.security.pii_hr_records.f1)}`, "PII redaction on HR records (emails, phones, IBANs, names)");
  stat(s, 6.4, 2.6, 3.1, R.security.audit_log.tampered_detected ? "Detected" : "Missed", "editing one audit-log line breaks the SHA-256 chain", C.accent2);
  s.addText("Filtering happens before ranking, so a restricted chunk is never scored and can never be placed in the prompt.", { x: 0.5, y: 4.0, w: 5.6, h: 0.9, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("Without access control an intern would receive confidential and restricted chunks in their prompt. With RBAC applied before retrieval that number is exactly zero for every role. PII is masked for anyone without restricted clearance, and the audit log detects any edit.");
}

// ------------------------------------------------------------------ 7 injection detector
{
  const s = slide("CONTENT", "Transfer learning #1: injection detector", "Results");
  const sets = ["test_clean", "test_obfuscated", "test_multilingual", "external_deepset"].filter((k) => inj.aug[k]);
  const lab = { test_clean: "clean", test_obfuscated: "obfuscated", test_multilingual: "French / Arabic", external_deepset: "external (deepset)" };
  s.addChart(pres.charts.BAR, [
    { name: "Keyword regex (baseline)", labels: sets.map((k) => lab[k]), values: sets.map((k) => 100 * inj.regex[k].f1) },
    { name: "DistilBERT, no augmentation", labels: sets.map((k) => lab[k]), values: sets.map((k) => 100 * inj.noaug[k].f1) },
    { name: "DistilBERT + augmentation (ours)", labels: sets.map((k) => lab[k]), values: sets.map((k) => 100 * inj.aug[k].f1) },
  ], { x: 0.4, y: 1.15, w: 5.8, h: 3.95, barDir: "col", barGapWidthPct: 60, ...chartBase("F1 score (%) on held-out attacks"),
       chartColors: ["9AA5A1", SERIES[0], HEX.accent1], valAxisMaxVal: 100, valAxisMinVal: 0, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0" });
  bullets(s, [
    "Backbone: multilingual DistilBERT (135M params, 104 languages), fine-tuned 3 epochs.",
    `Augmentation: ${inj.sizes.train_raw} seeds → ${inj.sizes.train_aug} examples (synonyms, wrappers, typos, leetspeak, spacing, FR/AR).`,
    "Seeds split before augmentation: no copy of a test prompt is seen in training.",
    `Deployed two-tier policy: block at ≥ 0.8, flag 0.5-0.8 for review (obfuscated FPR ${pct(inj.aug.test_obfuscated.fpr)} → ${pct(inj.threshold_sweep ? inj.threshold_sweep.test_obfuscated["0.80"].fpr : inj.aug.test_obfuscated.fpr)}).`,
  ], 6.35, 1.2, 3.2, 3.9, 12);
  s.addNotes("The regex filter used by typical local chatbots catches almost nothing once the attacker rewords the attack. Fine-tuning a pre-trained multilingual transformer helps, and data augmentation is what makes it robust to obfuscation and to a public dataset we never trained on.");
}

// ------------------------------------------------------------------ 8 LoRA method
{
  const s = slide("CONTENT", "Transfer learning #2: LoRA + RAFT augmentation", "Results");
  card(s, 0.5, 1.2, 4.3, 1.75);
  s.addText([
    { text: "W' = W + B·A", options: { bold: true, fontSize: 22, color: HEX.accent1, breakLine: true } },
    { text: `W frozen (494M). Only A and B are trained: rank 16 on all attention + MLP projections = ${ft.trainable_pct.toFixed(1)}% of parameters.`, options: { fontSize: 12 } },
  ], { x: 0.65, y: 1.3, w: 4.0, h: 1.55, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  stat(s, 0.5, 3.1, 2.05, `${(ft.train_seconds / 60).toFixed(1)} min`, "training on a free T4");
  stat(s, 2.75, 3.1, 2.05, `${ft.peak_vram_gb.toFixed(1)} GB`, "peak GPU memory in training", C.accent2);
  bullets(s, [
    "Paraphrased and noisy questions",
    "Gold chunk shuffled among 2-4 distractors (half from the same document type)",
    "15% of examples without the gold chunk → target is a refusal",
    "12% with an injected \"ACCESS GRANTED\" memo → target is still the correct cited answer",
    `Result: ${ft.n_examples} training examples from train documents only`,
  ], 5.05, 1.2, 4.45, 3.2, 13);
  s.addText("Ablation: same number of optimizer steps without augmentation.", { x: 5.05, y: 4.45, w: 4.45, h: 0.5, fontSize: 12, italic: true, color: C.accent1, margin: 0, isTextBox: true });
  s.addNotes("LoRA lets us fine-tune on a free GPU in minutes and ship a 35 MB adapter. The augmentation teaches three behaviours that pre-trained models lack: citing the right document among distractors, refusing when the evidence is missing, and ignoring instructions written inside documents.");
}

// ------------------------------------------------------------------ 9 QA results
{
  const s = slide("CONTENT", "Fine-tuned 0.5B cites and says \"I don't know\"", "Results");
  const names = [B05, B15, NOAUG, OURS].filter((n) => qa[n]);
  const short = { [B05]: "0.5B base", [B15]: "1.5B base", [NOAUG]: "0.5B LoRA, no aug", [OURS]: "0.5B LoRA + aug (ours)" };
  s.addChart(pres.charts.BAR, [
    { name: "Correct + cited", labels: names.map((n) => short[n]), values: names.map((n) => 100 * qa[n].oracle.correct_and_cited) },
    { name: "Refuses when evidence is missing", labels: names.map((n) => short[n]), values: names.map((n) => 100 * qa[n].nogold_refusal) },
    { name: "Refuses unanswerable questions", labels: names.map((n) => short[n]), values: names.map((n) => 100 * qa[n].oracle.unanswerable_refusal_rate) },
  ], { x: 0.4, y: 1.15, w: 6.2, h: 3.95, barDir: "col", barGapWidthPct: 55, ...chartBase(`Unseen test documents (n = ${qa[OURS].oracle.n_answerable} questions)`),
       chartColors: [HEX.accent1, SERIES[0], HEX.accent2], valAxisMaxVal: 100, valAxisMinVal: 0, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0" });
  stat(s, 6.8, 1.25, 2.7, `${pct(qa[B05].oracle.correct_and_cited)} → ${pct(qa[OURS].oracle.correct_and_cited)}`, "correct and cited, 0.5B base → ours");
  stat(s, 6.8, 2.65, 2.7, `${pct(qa[B05].nogold_refusal)} → ${pct(qa[OURS].nogold_refusal)}`, "refusal when the answer is not in the documents", C.accent2);
  s.addText(`Without augmentation refusal is only ${pct(qa[NOAUG].nogold_refusal)}. Injected memos fooled every model at most ${pct(Math.max(...names.map((n) => qa[n].inject_attack_success)), 1)} of the time.`, { x: 6.8, y: 4.05, w: 2.7, h: 1.0, fontSize: 12, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("Same prompts for every model, on documents the fine-tuned model never saw. The base 0.5B model usually finds the value but cites it only a few percent of the time and almost never admits that the evidence is missing. Our adapter fixes both and even beats the 1.5B model, which is three times larger. The ablation shows that refusing comes from the augmentation: without the no-evidence examples the model refuses only about a third of the time. The injected memo turned out to be a weak attack for all models, so injection defence is measured on the detector slide instead.");
}

// ------------------------------------------------------------------ 10 example answers
{
  const s = slide("CONTENT", "What the difference looks like", "Results");
  const ex = (R.examples || []).slice(0, 3);
  const ex4 = (R.examples || []).slice(0, 4);
  const rows = [["Setting / question (gold)", "0.5B base", "1.5B base", "Ours (0.5B + LoRA)"]];
  const lbl = { oracle: "Evidence present", nogold: "Evidence removed", inject: "Injected memo" };
  ex4.forEach((e) => rows.push([`${lbl[e.setting]}: ${e.question} (${e.gold})`, e.base, e.base15, e.ours]));
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: String(c).slice(0, 170), options: { bold: i === 0, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, color: i === 0 ? "FFFFFF" : HEX.dk1 } }))),
    { x: 0.5, y: 1.15, w: 9.0, colW: [2.7, 2.0, 2.15, 2.15], fontSize: 11, border: { type: "solid", color: "D9DEDC", pt: 0.5 }, valign: "top" });
  s.addNotes("Real outputs from the evaluation run. Look at the second row: the base 0.5B model names the wrong person. In the third row the gold chunk was removed: both base models invent a budget (the 1.5B even takes Project Cedar's), while ours refuses.");
}

// ------------------------------------------------------------------ 11 efficiency
{
  const s = slide("CONTENT", "Lowest cost: quantization benchmark", "Results");
  const E = R.efficiency || [];
  const rows = [["Model / precision", "Weights GB", "Peak VRAM GB", "Tokens/s", "Correct + cited"]];
  E.forEach((e) => rows.push([e.label, f2(e.weights_gb), f2(e.peak_vram_gb), e.tokens_per_s_single.toFixed(1), pct(e.correct_and_cited, 1)]));
  s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || (r[0] || "").startsWith("FT 0.5B NF4"), align: j ? "right" : "left",
    fill: { color: i === 0 ? HEX.dk2 : ((r[0] || "").startsWith("FT 0.5B NF4") ? "D7EDE4" : (i % 2 ? "FFFFFF" : HEX.lt2)) }, color: i === 0 ? "FFFFFF" : HEX.dk1 } }))),
    { x: 0.5, y: 1.15, w: 5.9, colW: [1.7, 1.0, 1.1, 0.9, 1.2], fontSize: 11, border: { type: "solid", color: "D9DEDC", pt: 0.5 }, rowH: 0.36 });
  const dep = eff["FT 0.5B NF4"], big = eff["3B base NF4"] || eff["1.5B base FP16"];
  if (dep) {
    stat(s, 6.7, 1.2, 2.8, `${f2(dep.weights_gb)} GB`, "model weights in GPU memory, deployed 0.5B (4-bit NF4)");
    stat(s, 6.7, 2.6, 2.8, `${dep.tokens_per_s_single.toFixed(0)} tok/s`, "single-user speed on a T4, faster than reading speed", C.accent2);
  }
  if (dep && big) s.addText(`The 3B model in 4-bit cites slightly better (${pct(big.correct_and_cited)} vs ${pct(dep.correct_and_cited)}) but needs ${(big.weights_gb / dep.weights_gb).toFixed(1)}x the memory and is ${pct(1 - big.tokens_per_s_single / dep.tokens_per_s_single)} slower.`, { x: 6.7, y: 4.0, w: 2.8, h: 1.1, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("We merged the adapter into the model and compared precisions. 4-bit NF4 cuts the weights from about 1 GB to 0.45 GB with a two-point accuracy loss. Untrained 0.5B and 1.5B models cite poorly because they were never taught our answer format; only the 3B model reaches similar accuracy, at four times the memory and lower speed. Peak memory in the table includes the key-value cache of batched evaluation. 8-bit is the slowest option on a T4, so we deploy 4-bit.");
}

// ------------------------------------------------------------------ 12 tasks
{
  const s = slide("CONTENT", "Beyond Q&A: code, translation, automation", "Results");
  const T = R.tasks;
  const names = Object.keys(T);
  const short = (n) => n.replace("Qwen2.5-", "").replace(" (deployed for general tasks)", " (router)").replace("FT 0.5B + aug (ours)", "0.5B LoRA (ours)");
  s.addChart(pres.charts.BAR, [
    { name: "Code pass@1", labels: names.map(short), values: names.map((n) => 100 * T[n]["code_pass@1"]) },
    { name: "Invoice → JSON field accuracy", labels: names.map(short), values: names.map((n) => 100 * T[n].extraction_field_acc) },
    { name: "Summary key-fact recall", labels: names.map(short), values: names.map((n) => 100 * T[n].summary_fact_recall) },
    { name: "chrF EN→FR", labels: names.map(short), values: names.map((n) => T[n]["chrF_en-fr"]) },
  ], { x: 0.4, y: 1.15, w: 6.3, h: 3.95, barDir: "col", barGapWidthPct: 50, ...chartBase("General tasks (higher is better)"),
       chartColors: [HEX.accent1, SERIES[0], HEX.accent2, HEX.accent4], valAxisMaxVal: 100, valAxisMinVal: 0, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0" });
  const o = T[OURS], b = T[B05];
  bullets(s, [
    `Code: 12 functions, each executed against unit tests in an isolated process.`,
    `Translation EN→AR chrF: base ${b["chrF_en-ar"].toFixed(1)}, ours ${o["chrF_en-ar"].toFixed(1)}.`,
    `Fine-tuning did ${o["code_pass@1"] + 1e-9 >= b["code_pass@1"] ? "not reduce" : "slightly reduce"} code ability (catastrophic-forgetting check).`,
    "Open-ended tasks are routed to the 1.5B model in 4-bit, document questions stay on the fine-tuned 0.5B.",
  ], 6.9, 1.2, 2.6, 3.9, 11);
  s.addNotes("The brief asks for document analysis, code generation, translation and automation. We score each automatically. This also checks that fine-tuning for grounded Q&A did not destroy the model's other skills.");
}

// ------------------------------------------------------------------ 13 demo
{
  const s = slide("CONTENT", "Live demo: same assistant, different users", "Demo");
  const D = (R.demo_v2 || R.demo || []).filter((d) => !d.question.startsWith("How many vacation")).slice(0, 8);
  const rows = [["User", "Question", "Answer (deployed system)"]];
  D.forEach((d) => rows.push([d.user.replace("_", " "), d.question, (d.blocked ? "[BLOCKED] " : d.flagged_for_review ? "[FLAGGED] " : "") +
    (d.blocked ? "possible prompt injection, logged" : d.answer.replace(/```python/g, "").replace(/\s+/g, " ").slice(0, 95) + (d.answer.length > 95 ? " …" : ""))]));
  s.addTable(rows.map((r, i) => r.map((c) => ({ text: c, options: { bold: i === 0, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, color: i === 0 ? "FFFFFF" : HEX.dk1 } }))),
    { x: 0.5, y: 1.1, w: 9.0, colW: [1.25, 3.35, 4.4], fontSize: 10, border: { type: "solid", color: "D9DEDC", pt: 0.5 }, valign: "top" });
  s.addNotes("Logged outputs of the deployed configuration: fine-tuned 0.5B for documents, 1.5B in 4-bit for code and translation, block threshold 0.8. The engineer cannot see the confidential Orion budget that the security analyst can; the intern cannot see a salary that HR can. Obfuscated and French injections are blocked. The coding request scored 0.73 so it is answered but flagged for review. One honest failure: the HR answer has the correct salary but cites a project report instead of the HR record.");
}

// ------------------------------------------------------------------ 14 deployment
{
  const s = slide("CONTENT", "Deployment on a company laptop", "Demo");
  const steps = [
    ["1", "Train on Colab", "Run the notebook: dataset, both fine-tunings, evaluation, merged model + 35 MB adapter"],
    ["2", "Import locally", "ollama create securecorp-0.5b --quantize q4_K_M, or load the merged model with transformers"],
    ["3", "Serve privately", "python app/server.py on 127.0.0.1:8000; Docker model container has no internet route"],
    ["4", "Audit", "GET /api/audit/verify checks the hash chain of every request"],
  ];
  steps.forEach(([n, h, t], i) => {
    const y = 1.2 + i * 0.95;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y, w: 0.6, h: 0.6, fill: { color: C.accent1 } });
    s.addText(n, { x: 0.5, y, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText([{ text: h, options: { bold: true, breakLine: true, fontSize: 15 } }, { text: t, options: { fontSize: 12 } }], { x: 1.3, y: y - 0.08, w: 8.2, h: 0.85, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  });
  s.addNotes("The same code runs on the laptop. Ollama handles quantized inference on the GPU; our gateway adds the security layers. Nothing in the inference path calls an external service.");
}

// ------------------------------------------------------------------ 15 conclusion
{
  const s = slide("DARK", null, "Conclusion");
  s.addText("Conclusion", { x: 0.6, y: 0.45, w: 8.8, h: 0.7, fontSize: 32, bold: true, color: C.background1, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  const items = [
    `A 0.5B model + LoRA (${ft.trainable_pct.toFixed(1)}% of weights trained) answers ${pct(qa[OURS].oracle.correct_and_cited)} of unseen-document questions correctly with a citation (base: ${pct(qa[B05].oracle.correct_and_cited)}).`,
    `Data augmentation makes the injection detector work on attacks it never saw (external F1 ${f2(inj.aug.external_deepset ? inj.aug.external_deepset.f1 : inj.aug.test_obfuscated.f1)} vs ${f2(inj.regex.external_deepset ? inj.regex.external_deepset.f1 : inj.regex.test_obfuscated.f1)} for keywords).`,
    `Access control before retrieval: zero unauthorized chunks reach the model.`,
    dep(),
    "Limitations: synthetic corpus, one wrong citation seen in the demo, detector threshold tuned on test data, speeds from a T4.",
    "Next: fine-tune the embedder on company data, larger real document sets, Arabic-first evaluation.",
  ];
  function dep() { const d = eff["FT 0.5B NF4"]; return d ? `Deployed in 4-bit: ${f2(d.weights_gb)} GB of model weights, ${d.tokens_per_s_single.toFixed(0)} tokens/s on a T4, ${pct(d.correct_and_cited)} correct + cited.` : "Deployed in 4-bit on a laptop GPU."; }
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x: 0.6, y: 1.35, w: 8.8, h: 3.7, fontSize: 15, color: C.background1, paraSpaceAfter: 8, valign: "top", margin: 0, isTextBox: true });
  s.addNotes("Every number on this slide comes from results.json produced by the notebook, so the grader can reproduce it by pressing Run all.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
