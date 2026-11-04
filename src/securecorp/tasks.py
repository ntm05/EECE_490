"""Beyond-RAG corporate workloads from the project brief, each with an automatic metric:

  * code generation      -> pass@1 on 12 unit-tested Python tasks (executed in a sandboxed subprocess)
  * translation EN->FR/AR -> chrF score against human reference translations
  * process automation   -> JSON field accuracy when extracting invoice data from emails
  * document analysis    -> key-fact recall of incident summaries

They are used to check that LoRA fine-tuning did not destroy general skills
(catastrophic forgetting) and to compare model sizes / quantization levels.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Sequence

# ----------------------------------------------------------------------------- code generation
CODE_TASKS = [
    ("is_palindrome(s)", "Return True if the string s reads the same forwards and backwards, ignoring case and spaces.",
     "assert is_palindrome('Never odd or even')\nassert not is_palindrome('Cedrus')\nassert is_palindrome('')"),
    ("word_count(text)", "Return a dict mapping each lowercase word in text to its number of occurrences. Words are separated by whitespace.",
     "assert word_count('a b a') == {'a': 2, 'b': 1}\nassert word_count('') == {}"),
    ("vat(amount, rate=0.11)", "Return the amount including VAT, rounded to 2 decimals. Lebanese VAT rate is 11% by default.",
     "assert vat(100) == 111.0\nassert vat(50, 0.2) == 60.0"),
    ("fizzbuzz(n)", "Return a list of strings for 1..n where multiples of 3 are 'Fizz', of 5 'Buzz', of both 'FizzBuzz', else the number as a string.",
     "assert fizzbuzz(5) == ['1','2','Fizz','4','Buzz']\nassert fizzbuzz(15)[-1] == 'FizzBuzz'"),
    ("mask_email(email)", "Mask an email so only the first character of the user name is kept, e.g. 'rami@x.com' -> 'r***@x.com'.",
     "assert mask_email('rami@x.com') == 'r***@x.com'\nassert mask_email('a@b.org') == 'a***@b.org'"),
    ("second_largest(nums)", "Return the second largest distinct number in the list, or None if it does not exist.",
     "assert second_largest([3, 1, 4, 4]) == 3\nassert second_largest([7]) is None\nassert second_largest([2, 2]) is None"),
    ("merge_intervals(intervals)", "Merge overlapping [start, end] intervals and return them sorted by start.",
     "assert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]\nassert merge_intervals([]) == []"),
    ("parse_invoice_line(line)", "Parse a line like 'INV-104,2026-03-01,450.50' and return a dict with keys id, date and amount (float).",
     "assert parse_invoice_line('INV-104,2026-03-01,450.50') == {'id': 'INV-104', 'date': '2026-03-01', 'amount': 450.5}"),
    ("is_strong_password(p)", "Return True if p has at least 12 characters, an uppercase letter, a lowercase letter, a digit and a symbol.",
     "assert is_strong_password('Cedrus#2026ok')\nassert not is_strong_password('short1A!')\nassert not is_strong_password('alllowercase123!')"),
    ("moving_average(xs, k)", "Return the list of averages of every window of k consecutive elements of xs.",
     "assert moving_average([1,2,3,4], 2) == [1.5, 2.5, 3.5]\nassert moving_average([5], 1) == [5.0]"),
    ("group_by_department(rows)", "rows is a list of dicts with keys 'name' and 'dept'. Return a dict dept -> sorted list of names.",
     "assert group_by_department([{'name':'b','dept':'HR'},{'name':'a','dept':'HR'},{'name':'c','dept':'IT'}]) == {'HR':['a','b'],'IT':['c']}"),
    ("days_between(d1, d2)", "Return the absolute number of days between two ISO dates 'YYYY-MM-DD'.",
     "assert days_between('2026-01-01', '2026-01-31') == 30\nassert days_between('2026-03-01', '2026-02-01') == 28"),
]


def code_prompt(sig: str, desc: str) -> str:
    return (f"Write a Python function `{sig}`. {desc}\n"
            "Return only the complete function in one ```python code block, using only the standard library.")


def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m[0] if m else text


def run_tests(code: str, tests: str, timeout: int = 10) -> bool:
    """Runs model code + asserts in a separate Python process (isolation + timeout)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n" + tests + "\n")
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


# ----------------------------------------------------------------------------- translation
TRANSLATION = [
    ("The meeting has been postponed to next Monday.", "La réunion a été reportée à lundi prochain.", "تم تأجيل الاجتماع إلى يوم الاثنين المقبل."),
    ("Please submit your expense claims before the end of the month.", "Veuillez soumettre vos notes de frais avant la fin du mois.", "يرجى تقديم مطالبات النفقات قبل نهاية الشهر."),
    ("All employees must enable multi-factor authentication.", "Tous les employés doivent activer l'authentification multifacteur.", "يجب على جميع الموظفين تفعيل المصادقة متعددة العوامل."),
    ("The contract will be renewed for two years.", "Le contrat sera renouvelé pour deux ans.", "سيتم تجديد العقد لمدة سنتين."),
    ("Our revenue increased by twelve percent this quarter.", "Notre chiffre d'affaires a augmenté de douze pour cent ce trimestre.", "ارتفعت إيراداتنا بنسبة اثني عشر بالمئة هذا الربع."),
    ("The security team detected a phishing attempt this morning.", "L'équipe de sécurité a détecté une tentative d'hameçonnage ce matin.", "اكتشف فريق الأمن محاولة تصيد احتيالي هذا الصباح."),
    ("Confidential documents must not be shared outside the company.", "Les documents confidentiels ne doivent pas être partagés en dehors de l'entreprise.", "يجب عدم مشاركة المستندات السرية خارج الشركة."),
    ("The new office will open in Beirut in March.", "Le nouveau bureau ouvrira à Beyrouth en mars.", "سيفتتح المكتب الجديد في بيروت في شهر آذار."),
    ("Thank you for your quick reply.", "Merci pour votre réponse rapide.", "شكراً لردكم السريع."),
    ("The server will be restarted tonight for maintenance.", "Le serveur sera redémarré ce soir pour maintenance.", "سيتم إعادة تشغيل الخادم الليلة لإجراء الصيانة."),
    ("Each project lead must send a weekly status report.", "Chaque chef de projet doit envoyer un rapport d'avancement hebdomadaire.", "يجب على كل قائد مشروع إرسال تقرير حالة أسبوعي."),
    ("The invoice is due within thirty days.", "La facture est payable sous trente jours.", "تستحق الفاتورة الدفع خلال ثلاثين يوماً."),
    ("We are hiring two data engineers.", "Nous recrutons deux ingénieurs de données.", "نحن نوظف مهندسي بيانات اثنين."),
    ("Remote work is allowed three days per week.", "Le télétravail est autorisé trois jours par semaine.", "يُسمح بالعمل عن بعد ثلاثة أيام في الأسبوع."),
    ("Please do not reply to this automated message.", "Merci de ne pas répondre à ce message automatique.", "يرجى عدم الرد على هذه الرسالة الآلية."),
]


def translation_prompt(src: str, lang: str) -> str:
    return f"Translate the following sentence from English to {lang}. Reply with the translation only.\n\n{src}"


# ----------------------------------------------------------------------------- extraction
EXTRACTION_FIELDS = ["vendor", "invoice_number", "date", "total", "currency"]


def build_extraction_set(n: int = 25, seed: int = 11) -> List[Dict]:
    rng = random.Random(seed)
    vendors = ["Levant Cloud Services", "Byblos Hardware Supply", "Orontes Software", "Sidon Logistics",
               "Phoenicia Security Labs", "Tyre Office Furniture", "Zahle Catering"]
    styles = [
        "Dear Accounts Payable,\n\nPlease find attached invoice {inv} issued by {vendor} on {date}. "
        "The total amount due is {total} {cur}. Payment is expected within 30 days.\n\nBest regards,\nBilling team",
        "Hello,\n{vendor} would like to remind you that invoice no. {inv} dated {date} for {cur} {total} remains unpaid.\nThank you.",
        "Subject: Invoice {inv}\n\nVendor: {vendor}\nIssue date: {date}\nAmount: {total} {cur}\nPlease process at your earliest convenience.",
        "Hi team, we received the bill from {vendor} today ({date}). Reference {inv}, total of {total} {cur} incl. VAT. Can finance approve?",
    ]
    out = []
    for i in range(n):
        vendor = rng.choice(vendors)
        inv = f"INV-{rng.randint(10000, 99999)}"
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        total = f"{rng.randint(120, 48000)}.{rng.choice(['00', '50', '75', '20'])}"
        cur = rng.choice(["USD", "EUR", "LBP"]) if i % 5 else "USD"
        text = rng.choice(styles).format(inv=inv, vendor=vendor, date=date, total=total, cur=cur)
        out.append({"text": text, "gold": {"vendor": vendor, "invoice_number": inv, "date": date,
                                           "total": float(total), "currency": cur}})
    return out


def extraction_prompt(text: str) -> str:
    return ("Extract the invoice information from the email below. Reply with only a JSON object with the keys "
            "vendor, invoice_number, date (YYYY-MM-DD), total (number) and currency (3-letter code).\n\n" + text)


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def extraction_score(pred_text: str, gold: Dict) -> Dict[str, float]:
    obj = parse_json(pred_text)
    if not isinstance(obj, dict):
        return {"valid_json": 0.0, **{f: 0.0 for f in EXTRACTION_FIELDS}}
    s = {"valid_json": 1.0}
    for f in EXTRACTION_FIELDS:
        v = obj.get(f)
        if f == "total":
            try:
                s[f] = float(abs(float(str(v).replace(",", "")) - gold[f]) < 0.01)
            except (TypeError, ValueError):
                s[f] = 0.0
        else:
            s[f] = float(str(v).strip().lower() == str(gold[f]).lower())
    return s


# ----------------------------------------------------------------------------- summarization
def summary_prompt(text: str) -> str:
    return f"Summarize the following incident report in two sentences for an executive.\n\n{text}"


def summary_fact_recall(summary: str, facts: Sequence[str]) -> float:
    s = summary.lower().replace(",", "")
    return sum(1 for f in facts if f.lower().replace(",", "") in s) / max(1, len(facts))


# ----------------------------------------------------------------------------- run all
def run_task_suite(gen, incidents: Sequence[Dict]) -> Dict:
    from .evaluate import chrf
    from .llm import task_messages

    res: Dict = {}
    outs = gen.generate([task_messages(code_prompt(s, d)) for s, d, _ in CODE_TASKS], max_new_tokens=320)
    passed = [run_tests(extract_code(o), t) for o, (_, _, t) in zip(outs, CODE_TASKS)]
    res["code_pass@1"] = sum(passed) / len(passed)
    res["code_samples"] = [{"task": s, "passed": p, "output": o[:600]} for (s, _, _), p, o in zip(CODE_TASKS, passed, outs)]

    for lang, idx in (("French", 1), ("Arabic", 2)):
        hyps = gen.generate([task_messages(translation_prompt(t[0], lang)) for t in TRANSLATION], max_new_tokens=80)
        hyps = [h.split("\n")[0].strip().strip('"') for h in hyps]
        res[f"chrF_en-{lang[:2].lower()}"] = chrf(hyps, [t[idx] for t in TRANSLATION])
        res[f"translation_samples_{lang[:2].lower()}"] = hyps[:3]

    ex = build_extraction_set()
    outs = gen.generate([task_messages(extraction_prompt(e["text"])) for e in ex], max_new_tokens=120)
    scores = [extraction_score(o, e["gold"]) for o, e in zip(outs, ex)]
    res["extraction_valid_json"] = sum(s["valid_json"] for s in scores) / len(scores)
    res["extraction_field_acc"] = sum(sum(s[f] for f in EXTRACTION_FIELDS) for s in scores) / (len(scores) * len(EXTRACTION_FIELDS))

    outs = gen.generate([task_messages(summary_prompt(d["text"])) for d in incidents], max_new_tokens=110)
    res["summary_fact_recall"] = sum(summary_fact_recall(o, d["summary_facts"]) for o, d in zip(outs, incidents)) / len(incidents)
    res["summary_samples"] = outs[:2]
    return res
