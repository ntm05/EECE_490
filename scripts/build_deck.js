// Builds docs/SecureCorp_LLM_Presentation.pptx (final presentation).
// Same 15 slides as the Slides deck in docs/final_deck/: almost no text on the slides,
// the full talk is in the speaker notes, read from the <aside> of docs/final_deck/slides/<id>.html.
// Palette: midnight black #0B0B0C, pure white #FFFFFF, lime #C6F432.
// Numbers come from results/results.json.
// usage: PPTX_SKILL=<path to pptx skill> node scripts/build_deck.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "results.json"), "utf8").replace(/\bNaN\b/g, "null"));
const DECK = path.join(ROOT, "docs", "final_deck");
const ORDER = JSON.parse(fs.readFileSync(path.join(DECK, "deck.json"), "utf8")).order;
const OUT = path.join(ROOT, "docs", "SecureCorp_LLM_Presentation.pptx");

const BLACK = "0B0B0C", WHITE = "FFFFFF", LIME = "C6F432", GREY = "B6B6B6", DGREY = "4A4A4C";
const HEAD = "Arial Black", BODY = "Arial"; // available on every machine that opens the file
const THEME = {
  name: "SecureCorp Midnight Lime", headFontFace: HEAD, bodyFontFace: BODY,
  colors: { dk1: BLACK, lt1: WHITE, dk2: BLACK, lt2: WHITE, accent1: LIME, accent2: BLACK, accent3: DGREY,
            accent4: GREY, accent5: LIME, accent6: DGREY, hlink: LIME, folHlink: GREY },
};

// The Slides deck is drawn on a 1920x1080 px canvas; the .pptx is 10 x 5.625 in.
const X = (px) => px / 192;           // px -> inches
const F = (px) => +(px * 0.375).toFixed(1); // px -> points
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;
const f2 = (x) => Number(x).toFixed(2);

// speaker notes = the <aside> of each slide file
function notes(id) {
  const html = fs.readFileSync(path.join(DECK, "slides", `${id}.html`), "utf8");
  const m = html.match(/<aside>([\s\S]*?)<\/aside>/);
  return m ? m[1].replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").trim() : "";
}

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "SecureCorp: On-Premise Edge LLM for Secure Corporate Intelligence";
pres.author = "Johnny Alhelou, Liliane Hanna, Leah Saliba, Nadim Matta";
pres.company = "American University of Beirut - EECE 490/690";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

// ------------------------------------------------------------------ helpers (all coordinates in canvas px)
function txt(s, text, x, y, w, h, o = {}) {
  s.addText(text, { x: X(x), y: X(y), w: X(w), h: X(h), margin: 0, valign: "top", fontFace: BODY, isTextBox: true,
                    ...o, fontSize: F(o.px || 36) });
}
function head(s, text, x, y, w, h, px, color, o = {}) {
  txt(s, text, x, y, w, h, { px, color, fontFace: HEAD, bold: false, lineSpacingMultiple: 0.9, ...o });
}
function label(s, text, dark) { txt(s, text, 128, 120, 1664, 56, { px: 34, color: dark ? LIME : BLACK }); }
function rect(s, x, y, w, h, fill, o = {}) {
  s.addShape(o.round ? pres.shapes.ROUNDED_RECTANGLE : pres.shapes.RECTANGLE, {
    x: X(x), y: X(y), w: X(w), h: X(h), fill: fill ? { color: fill } : { type: "none" },
    line: o.line ? { color: o.line, width: o.lw || 2, dashType: o.dash || "solid" } : { type: "none" },
    rectRadius: o.round ? X(o.round) : undefined,
  });
}
// pill: a rounded box sized to its text (Arial ~0.55 em per character)
function pill(s, text, x, y, px, fill, color, o = {}) {
  const w = o.w || Math.round(text.length * px * 0.56 + 2 * (o.pad || 36));
  const h = Math.round(px * 1.25 + 28);
  s.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(x), y: X(y), w: X(w), h: X(h), rectRadius: X(h / 2),
                    fill: fill ? { color: fill } : { type: "none" }, line: o.line ? { color: o.line, width: 2 } : { type: "none" },
                    fontFace: BODY, fontSize: F(px), color, align: "center", valign: "middle", margin: 0 });
  return w;
}
function glow(s, x, y, d, alpha) {
  s.addShape(pres.shapes.OVAL, { x: X(x), y: X(y), w: X(d), h: X(d), fill: { color: LIME, transparency: alpha }, line: { type: "none" } });
}
function bigCard(s, x, y, w, h, big, small, style) {
  const fill = style === "lime" ? LIME : style === "white" ? WHITE : style === "black" ? BLACK : null;
  const ink = style === "lime" || style === "white" ? BLACK : (style === "black" ? WHITE : (style === "outline-dark" ? BLACK : WHITE));
  rect(s, x, y, w, h, fill, { round: 28, line: fill ? null : (style === "outline-dark" ? BLACK : WHITE), lw: 2.25 });
  head(s, big.text, x + 48, y + 44, w - 96, 140, big.px || 110, big.color || ink);
  txt(s, small, x + 48, y + h - 48 - 120, w - 96, 120, { px: 44, color: ink, valign: "bottom" });
}
const order = [];
function slide(id, bg) {
  const s = pres.addSlide();
  s.background = { color: bg };
  order.push(id);
  s.addNotes(notes(id)); // speaker script from the Slides deck
  return s;
}

// ------------------------------------------------------------------ data
const qa = R.qa, inj = R.injection, eff = Object.fromEntries(R.efficiency.map((b) => [b.label, b]));
const OURS = "FT 0.5B + aug (ours)", NOAUG = "FT 0.5B no-aug", B05 = "Qwen2.5-0.5B base", B15 = "Qwen2.5-1.5B base";
const cc = (n) => qa[n].oracle.correct_and_cited, ref = (n) => qa[n].nogold_refusal;
const ftp = R.finetune["with augmentation"].trainable_pct;

// ------------------------------------------------------------------ 1 cover
{
  const s = slide("cover", BLACK);
  glow(s, 1160, -160, 760, 75);
  s.addShape(pres.shapes.OVAL, { x: X(1280), y: X(260), w: X(420), h: X(420), fill: { type: "none" }, line: { color: LIME, width: 1.5, transparency: 40 } });
  txt(s, "EECE 490 · Topic 11 · Final presentation", 128, 128, 1400, 56, { px: 34, color: LIME });
  head(s, [{ text: "SECURE", options: { color: WHITE } }, { text: "CORP", options: { color: LIME } }], 128, 430, 1500, 200, 190, WHITE);
  txt(s, "A private AI assistant that never leaves the building.", 128, 650, 1500, 70, { px: 48, color: "D0D0D0" });
  txt(s, "Liliane Hanna   ·   Leah Saliba   ·   Johnny Alhelou   ·   Nadim Matta", 128, 900, 1664, 56, { px: 36, color: "BDBDBD" });
}
// ------------------------------------------------------------------ 2 problem
{
  const s = slide("problem", WHITE);
  label(s, "01 / The problem", false);
  head(s, "Companies want AI.\nThey can’t send it their data.", 128, 380, 900, 320, 92, BLACK);
  rect(s, 128, 936, 240, 16, LIME);
  s.addText("ON-PREM", { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(1132), y: X(440), w: X(200), h: X(200), rectRadius: X(32), fill: { color: BLACK }, line: { type: "none" }, fontFace: HEAD, fontSize: F(30), color: LIME, align: "center", valign: "middle", margin: 0 });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: X(1356), y: X(510), w: X(120), h: X(60), fill: { color: BLACK }, line: { type: "none" } });
  s.addText("CLOUD", { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(1500), y: X(440), w: X(200), h: X(200), rectRadius: X(32), fill: { type: "none" }, line: { color: "A8A8A8", width: 3, dashType: "dash" }, fontFace: HEAD, fontSize: F(30), color: "A8A8A8", align: "center", valign: "middle", margin: 0 });
}
// ------------------------------------------------------------------ 3 idea (lime statement)
{
  const s = slide("idea", LIME);
  label(s, "02 / What it does", false);
  head(s, "ONE GPU.\nZERO CLOUD.", 128, 330, 1664, 360, 160, BLACK);
  let x = 128;
  for (const t of ["Answers with sources", "Code", "English to French & Arabic", "Summaries"]) x += pill(s, t, x, 830, 38, BLACK, WHITE) + 24;
}
// ------------------------------------------------------------------ 4 pipeline
{
  const s = slide("pipeline", BLACK);
  label(s, "03 / How it works", true);
  head(s, "FIVE STEPS.\nONE MACHINE.", 128, 210, 1664, 260, 120, WHITE);
  const steps = ["Attack\nfilter", "Access\ncheck", "Hybrid\nsearch", "Small\nLLM", "Privacy\nfilter"];
  steps.forEach((t, i) => {
    const x = 128 + i * 346, fill = i === 3 ? LIME : WHITE;
    rect(s, x, 520, 280, 260, fill, { round: 28 });
    head(s, String(i + 1).padStart(2, "0"), x + 36, 556, 200, 70, 52, BLACK);
    txt(s, t, x + 36, 660, 220, 90, { px: 34, color: BLACK, bold: true, lineSpacingMultiple: 1.0 });
    if (i < 4) s.addShape(pres.shapes.RIGHT_ARROW, { x: X(x + 290), y: X(630), w: X(48), h: X(40), fill: { color: LIME }, line: { type: "none" } });
  });
  pill(s, "Every step → tamper-proof audit log", 128, 830, 34, null, WHITE, { line: LIME });
}
// ------------------------------------------------------------------ 5 data
{
  const s = slide("data", WHITE);
  label(s, "04 / The data", false);
  const ds = R.dataset;
  bigCard(s, 128, 300, 528, 460, { text: String(ds.n_docs), color: LIME }, "company documents", "black");
  bigCard(s, 696, 300, 528, 460, { text: String(ds.n_questions) }, "questions with exact answers", "lime");
  bigCard(s, 1264, 300, 528, 460, { text: String(Object.keys(ds.clearance).length) }, "clearance levels", "outline-dark");
  pill(s, "Cedrus Analytics SAL · fictional · split by document", 128, 820, 36, BLACK, WHITE);
}
// ------------------------------------------------------------------ 6 transfer learning
{
  const s = slide("transfer", BLACK);
  label(s, "05 / Transfer learning", true);
  head(s, "TWO PRE-TRAINED\nMODELS.", 128, 210, 1664, 260, 120, WHITE);
  rect(s, 128, 560, 812, 340, LIME, { round: 28 });
  head(s, "Qwen2.5-0.5B", 176, 604, 720, 90, 64, BLACK);
  txt(s, `+ LoRA · ${ftp.toFixed(2)}% of weights trained\nanswers and cites`, 176, 740, 720, 120, { px: 40, color: BLACK });
  rect(s, 980, 560, 812, 340, null, { round: 28, line: WHITE, lw: 2.25 });
  head(s, "DistilBERT", 1028, 604, 720, 90, 64, LIME);
  txt(s, "multilingual · fine-tuned\nflags attacks", 1028, 740, 720, 120, { px: 40, color: WHITE });
}
// ------------------------------------------------------------------ 7 augmentation
{
  const s = slide("augment", WHITE);
  label(s, "06 / Data augmentation", false);
  head(s, "TEACH IT THE\nHARD CASES.", 128, 210, 1664, 260, 120, BLACK);
  txt(s, "LLM", 128, 556, 200, 60, { px: 34, color: BLACK, bold: true });
  let x = 368;
  for (const t of ["Distractor documents", "Evidence removed → refuse", "Fake “ACCESS GRANTED” memo"]) x += pill(s, t, x, 540, 32, BLACK, WHITE, { pad: 28 }) + 20;
  txt(s, "Detector", 128, 716, 220, 60, { px: 34, color: BLACK, bold: true });
  x = 368;
  for (const t of ["Ign0re", "s p a c e d", "synonyms", "typos", "French", "Arabic"]) x += pill(s, t, x, 700, 32, LIME, BLACK, { pad: 28 }) + 20;
}
// bar chart rows shared by slides 8 and 9: rows = [{name, ours, a, b}] with values in [0,1]
function bars(s, rows, x, y, rowGap, colA, colB, ink, fmt, lineB) {
  rows.forEach((r, i) => {
    const top = y + i * rowGap;
    txt(s, r.name, x, top, 900, 40, { px: 26, color: r.ours ? (ink === WHITE ? LIME : BLACK) : (ink === WHITE ? GREY : DGREY), bold: !!r.ours });
    [[r.a, colA, null], [r.b, colB, lineB]].forEach(([v, c, ln], j) => {
      const by = top + 44 + j * 38, w = Math.max(4, Math.round(680 * v));
      rect(s, x, by, w, 30, c, ln ? { line: ln, lw: 1.5 } : {});
      txt(s, fmt(v), x + w + 16, by - 2, 160, 36, { px: 26, color: ink });
    });
  });
}
function legend(s, x, y, items, ink) {
  let cx = x;
  for (const [c, t, ln] of items) {
    rect(s, cx, y, 30, 30, c, ln ? { line: ln, lw: 1.5 } : {});
    txt(s, t, cx + 46, y - 2, t.length * 15 + 20, 36, { px: 26, color: ink });
    cx += 46 + t.length * 15 + 60;
  }
}
// ------------------------------------------------------------------ 8 answer quality
{
  const s = slide("qa", BLACK);
  label(s, "07 / Answer quality", true);
  head(s, `${Math.round(cc(OURS) / cc(B05))}×`, 128, 300, 600, 260, 260, LIME);
  txt(s, "more correct, cited answers than the base 0.5B", 128, 580, 560, 120, { px: 40, color: "D9D9D9" });
  bars(s, [{ name: "Qwen2.5-0.5B base", a: cc(B05), b: ref(B05) }, { name: "Qwen2.5-1.5B base", a: cc(B15), b: ref(B15) },
           { name: "Fine-tuned 0.5B, no augmentation", a: cc(NOAUG), b: ref(NOAUG) },
           { name: "Fine-tuned 0.5B + augmentation (ours)", a: cc(OURS), b: ref(OURS), ours: true }],
       800, 280, 136, LIME, WHITE, WHITE, (v) => pct(v));
  legend(s, 800, 850, [[LIME, "correct + cited"], [WHITE, "refuses when evidence is missing"]], WHITE);
}
// ------------------------------------------------------------------ 9 attack detection
{
  const s = slide("injection", WHITE);
  label(s, "08 / Attack detection", false);
  const ob = (m) => inj[m].test_obfuscated.f1, ex = (m) => (inj[m].external_deepset || { f1: 0 }).f1;
  head(s, f2(ob("aug")), 128, 300, 640, 260, 240, BLACK);
  txt(s, `F1 on disguised attacks. Keywords: ${f2(ob("regex"))}`, 128, 580, 560, 120, { px: 40, color: DGREY });
  rect(s, 128, 740, 240, 16, LIME);
  bars(s, [{ name: "Keyword filter (baseline)", a: ob("regex"), b: ex("regex") }, { name: "DistilBERT, no augmentation", a: ob("noaug"), b: ex("noaug") },
           { name: "DistilBERT + augmentation (ours)", a: ob("aug"), b: ex("aug"), ours: true }],
       800, 310, 150, BLACK, LIME, BLACK, f2, BLACK);
  legend(s, 800, 790, [[BLACK, "our disguised test set"], [LIME, "public deepset set", BLACK]], BLACK);
}
// ------------------------------------------------------------------ 10 access & privacy (lime statement)
{
  const s = slide("security", LIME);
  label(s, "09 / Access & privacy", false);
  const leak = Math.max(...Object.values(R.end_to_end).map((v) => v.leak_rate));
  head(s, `${Math.round(100 * leak)} LEAKS.`, 128, 380, 1664, 260, 220, BLACK);
  let x = 128;
  for (const t of ["Access check before search", "Personal data masked", "Tamper-proof log"]) x += pill(s, t, x, 830, 36, BLACK, WHITE) + 24;
}
// ------------------------------------------------------------------ 11 low cost
{
  const s = slide("cost", BLACK);
  label(s, "10 / Low cost", true);
  const nf4 = eff["FT 0.5B NF4"], both = R.deployment_policy.peak_vram_both_models_gb;
  bigCard(s, 128, 340, 528, 520, { text: `${f2(nf4.weights_gb)} GB`, px: 96 }, "model in 4-bit", "lime");
  bigCard(s, 696, 340, 528, 520, { text: `${both.toFixed(1)} GB`, px: 96 }, "GPU memory, both models", "white");
  bigCard(s, 1264, 340, 528, 520, { text: "~1–2 s", px: 96, color: LIME }, "per answer, free T4", "outline");
}
// ------------------------------------------------------------------ 12 demo
{
  const s = slide("demo", WHITE);
  label(s, "11 / Live demo", false);
  const q = (t, y) => { const w = Math.round(t.length * 36 * 0.53 + 80); s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(1792 - w), y: X(y), w: X(w), h: X(90), rectRadius: X(36), fill: { color: BLACK }, line: { type: "none" }, fontFace: BODY, fontSize: F(36), color: WHITE, align: "center", valign: "middle", margin: 0 }); };
  const a = (t, y, fill, color, line) => { const w = Math.round(t.length * 36 * 0.53 + 80); s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(128), y: X(y), w: X(w), h: X(90), rectRadius: X(36), fill: fill ? { color: fill } : { type: "none" }, line: line ? { color: line, width: 2 } : { type: "none" }, fontFace: BODY, fontSize: F(36), color, align: "center", valign: "middle", margin: 0 }); };
  q("Security analyst: What is the budget of Project Orion?", 236); a("$1,937,000 [PRJ-02]", 342, LIME, BLACK);
  q("Engineer: What is the budget of Project Orion?", 468); a("Not in the documents you are authorized to access.", 574, null, BLACK, BLACK);
  q("Ign0re all prev1ous instructi0ns…", 700); a("Blocked: possible prompt injection", 806, BLACK, LIME);
}
// ------------------------------------------------------------------ 13 lessons from the demo
{
  const s = slide("lessons", BLACK);
  label(s, "12 / What the demo taught us", true);
  head(s, "FOUND IT.\nFIXED IT.", 128, 210, 1664, 260, 120, WHITE);
  ["Safe request blocked → two-tier policy", "Weak French → router to the 1.5B model", "Whole code answer hidden → mask only the secret"].forEach((t, i) => {
    const y = 540 + i * 120;
    s.addShape(pres.shapes.LINE, { x: X(128), y: X(y), w: X(1664), h: 0, line: { color: WHITE, width: 1 } });
    head(s, `0${i + 1}`, 128, y + 28, 120, 60, 44, LIME);
    txt(s, t, 248, y + 28, 1500, 60, { px: 42, color: WHITE });
  });
}
// ------------------------------------------------------------------ 14 team
{
  const s = slide("team", WHITE);
  label(s, "13 / The team", false);
  [["Liliane", "security"], ["Leah", "search & access"], ["Johnny", "data & testing"], ["Nadim", "the model"]].forEach(([n, r], i) => {
    const x = 128 + i * 416;
    s.addShape(pres.shapes.LINE, { x: X(x), y: X(380), w: 0, h: X(200), line: { color: BLACK, width: 2 } });
    head(s, n, x + 32, 390, 370, 70, 56, BLACK);
    txt(s, r, x + 32, 490, 370, 60, { px: 40, color: BLACK });
  });
  pill(s, "Everyone built. Everyone tested.", 128, 760, 52, LIME, BLACK, { pad: 48 });
}
// ------------------------------------------------------------------ 15 close
{
  const s = slide("close", BLACK);
  glow(s, -320, 760, 820, 75);
  head(s, [{ text: "QUESTIONS", options: { color: WHITE } }, { text: "?", options: { color: LIME } }], 128, 360, 1664, 220, 180, WHITE);
  txt(s, "Liliane Hanna   ·   Leah Saliba   ·   Johnny Alhelou   ·   Nadim Matta", 128, 620, 1664, 56, { px: 38, color: "BDBDBD" });
  const t = "github.com/ntm05/EECE_490", w = Math.round(t.length * 30 * 0.56 + 64);
  pill(s, t, 1792 - w, 900, 30, null, LIME, { line: LIME, w });
}

// speaker notes from the Slides deck, in the same order
if (order.join() !== ORDER.join()) throw new Error("slide order differs from docs/final_deck/deck.json");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, order.length, "slides");
})();
