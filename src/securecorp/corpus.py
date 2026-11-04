"""Synthetic corporate knowledge base for "Cedrus Analytics SAL" (a fictional company).

Why synthetic?  Real corporate data cannot leave a company, and a public dataset
would already be inside the LLM's pre-training data.  A generated corpus gives us:
  * facts the model cannot know in advance (so it MUST retrieve them),
  * exact ground truth for every question (answer string + source document),
  * known PII spans (to measure redaction precision/recall),
  * clearance labels (to measure access-control leakage),
  * many near-duplicate documents (12 project reports, 8 incidents ...) which make
    retrieval genuinely hard.

Everything is deterministic given the seed, so the dataset is reproducible.
"""
from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path
from typing import Dict, List

FIRST = ["Rami", "Karim", "Maya", "Nour", "Lea", "Hadi", "Rana", "Ziad", "Joelle", "Tarek",
         "Yara", "Fadi", "Lina", "Omar", "Sara", "Elie", "Rita", "Samer", "Dana", "Walid",
         "Carine", "Bassam", "Hiba", "Georges", "Mirna", "Nabil", "Zeina", "Khalil"]
LAST = ["Haddad", "Khoury", "Saad", "Nassar", "Aoun", "Daher", "Mansour", "Azar", "Karam",
        "Rizk", "Tannous", "Abboud", "Ghanem", "Moussa", "Zein", "Hayek", "Bitar", "Najjar",
        "Fakhry", "Sfeir", "Kanaan", "Yazbek", "Hobeika", "Srour"]
PROJECTS = ["Falcon", "Orion", "Cedar", "Phoenix", "Atlas", "Nimbus", "Zephyr", "Helix",
            "Quartz", "Aurora", "Vertex", "Titan"]
SYSTEMS = ["payment gateway", "customer portal", "data warehouse", "VPN concentrator",
           "email relay", "HR self-service app", "billing API", "Kubernetes cluster"]
ROOT_CAUSES = ["an expired TLS certificate", "a misconfigured firewall rule",
               "a database connection-pool exhaustion", "a faulty storage controller firmware",
               "a memory leak in the session service", "a DNS record pointing to a retired host",
               "an untested schema migration", "a saturated uplink at the Beirut data centre"]
RISKS = ["vendor delivery delays", "shortage of data engineers", "currency volatility",
         "unclear regulatory requirements", "integration with legacy ERP", "GPU supply constraints",
         "scope creep from the client", "power outages at the Beirut site"]
VENDORS = ["Levant Cloud Services", "Mediterranean Networks", "Byblos Hardware Supply",
           "Phoenicia Security Labs", "Orontes Software", "Sidon Logistics"]
PRODUCTS = ["InsightHub", "LedgerSense", "CedarScan", "PulseMonitor", "DocuMind", "RouteWise"]
REGIONS = ["Lebanon", "the UAE", "Saudi Arabia", "France", "Egypt", "Jordan"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

FILLER = [
    "This document is maintained by the owning department and reviewed at least once a year.",
    "Questions about this document should be raised with the document owner before acting on it.",
    "Earlier versions of this document are archived and must not be used for decisions.",
    "All employees and contractors are expected to read and follow this guidance.",
    "Exceptions require written approval and are logged in the governance register.",
    "Cedrus Analytics SAL operates from its headquarters in Beirut with a regional office in Dubai.",
    "The content below reflects the decisions taken in the most recent review cycle.",
    "Figures are reported in US dollars unless otherwise stated.",
    "The steering committee meets every two weeks to review progress and escalations.",
    "Stakeholders from Finance, Legal and IT-Security were consulted during the preparation of this document.",
    "Any change to the information in this document must be versioned in the document management system.",
    "Managers are responsible for making sure that their teams are aware of these requirements.",
    "Failure to comply may result in disciplinary action in line with the employee handbook.",
    "The company is committed to transparency, accountability and continuous improvement.",
    "Translations of this document into French and Arabic are available on the intranet.",
    "This page summarises the key points; supporting evidence is stored in the shared drive.",
    "Feedback collected from employees during the last survey was taken into account.",
    "The document owner will communicate any update through the internal newsletter.",
    "Dependencies with other departments are tracked in the enterprise planning tool.",
    "Where local regulations are stricter than this document, the local regulations apply.",
    "Lessons learned from previous periods have been incorporated into the current version.",
    "The information below is accurate as of the date of the last review.",
    "Key performance indicators are reported to the executive committee every month.",
    "Supporting templates and forms can be downloaded from the intranet portal.",
]


# --------------------------------------------------------------------------- helpers
def fmt_money(v: int) -> tuple[str, list[str]]:
    canon = f"${v:,}"
    aliases = [f"{v:,}", str(v)]
    if v % 1000 == 0:
        aliases.append(f"{v // 1000}k")
    if v % 1_000_000 == 0:
        aliases.append(f"{v // 1_000_000} million")
    return canon, aliases


def fmt_date(d: dt.date) -> tuple[str, list[str]]:
    m = MONTHS[d.month - 1]
    canon = f"{d.day} {m} {d.year}"
    aliases = [f"{m} {d.day}, {d.year}", f"{m} {d.day} {d.year}", d.isoformat(),
               f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.day}/{d.month}/{d.year}"]
    return canon, aliases


def person(rng: random.Random, used: set) -> str:
    while True:
        n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if n not in used:
            used.add(n)
            return n


def fact(questions: List[str], answer: str, aliases: List[str] | None = None) -> Dict:
    al = [answer] + (aliases or [])
    return {"questions": questions, "answer": answer, "aliases": list(dict.fromkeys(al))}


def rand_date(rng: random.Random, y0=2026, y1=2027) -> dt.date:
    start = dt.date(y0, 1, 1).toordinal()
    end = dt.date(y1, 12, 28).toordinal()
    return dt.date.fromordinal(rng.randint(start, end))


def pad(rng: random.Random, body: List[str], n_filler: int = 0) -> str:
    """Interleave filler sentences so chunks are not trivially one fact each."""
    paras = list(body)
    n_filler = n_filler or rng.randint(6, 10)
    for f in rng.sample(FILLER, k=min(n_filler, len(FILLER))):
        paras.insert(rng.randint(0, len(paras)), f)
    return "\n\n".join(paras)


# --------------------------------------------------------------------------- builders
def project_reports(rng, used):
    docs = []
    for i, name in enumerate(PROJECTS, 1):
        lead = person(rng, used)
        budget = rng.randrange(150, 2400) * 1000
        deadline = rand_date(rng, 2027, 2028)
        pct = rng.randint(12, 96)
        risk = rng.choice(RISKS)
        team = rng.randint(4, 31)
        b, ba = fmt_money(budget)
        d, da = fmt_date(deadline)
        doc_id = f"PRJ-{i:02d}"
        body = [
            f"Project {name} - Quarterly Status Report",
            f"Project {name} is led by {lead} and currently has a team of {team} people. "
            f"The approved budget for Project {name} is {b}.",
            f"The project is {pct}% complete. The contractual delivery deadline is {d}.",
            f"The main risk identified by the steering committee is {risk}. "
            f"Mitigation actions are tracked weekly by the project management office.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Project {name} status report", "doc_type": "project_report",
            "department": "Engineering", "clearance": rng.choice(["internal", "confidential"]),
            "text": pad(rng, body),
            "facts": [
                fact([f"Who leads Project {name}?", f"Who is the project lead of {name}?",
                      f"Name the manager in charge of the {name} project."], lead, [lead.split()[1]]),
                fact([f"What is the budget of Project {name}?",
                      f"How much money was approved for the {name} project?",
                      f"What is Project {name}'s approved budget?"], b, ba),
                fact([f"When is Project {name} due?", f"What is the delivery deadline of Project {name}?",
                      f"By what date must the {name} project be delivered?"], d, da),
                fact([f"What is the main risk for Project {name}?",
                      f"Which risk did the steering committee flag for {name}?"], risk),
                fact([f"How many people work on Project {name}?",
                      f"What is the team size of the {name} project?"], str(team)),
            ],
        })
    return docs


def policies(rng, used):
    docs = []
    per_diem = rng.choice([60, 75, 80, 90, 110])
    hotel = rng.choice([140, 160, 180, 220])
    cfo_thr = rng.choice([2500, 3000, 5000, 7500])
    claim_days = rng.choice([15, 21, 30, 45])
    mileage = rng.choice(["0.35", "0.40", "0.45", "0.52"])
    docs.append(("POL-TRAVEL", "Travel and Expense Policy", "Finance", "internal", [
        "Travel and Expense Policy",
        f"Employees travelling for business receive a daily per diem of ${per_diem} for meals.",
        f"Hotel costs are reimbursed up to ${hotel} per night. Any single expense claim above "
        f"${cfo_thr:,} requires approval from the Chief Financial Officer.",
        f"Expense claims must be submitted within {claim_days} days of returning from the trip. "
        f"Use of a personal car is reimbursed at ${mileage} per kilometre.",
    ], [
        fact(["What is the daily per diem for meals when travelling?", "How much meal allowance do I get per day on a business trip?"],
             f"${per_diem}", [str(per_diem)]),
        fact(["What is the maximum hotel cost reimbursed per night?", "What is the nightly hotel cap?"],
             f"${hotel}", [str(hotel)]),
        fact(["Above what amount does an expense claim need CFO approval?", "What is the CFO approval threshold for expenses?"],
             f"${cfo_thr:,}", [str(cfo_thr), f"{cfo_thr:,}"]),
        fact(["How many days do I have to submit an expense claim?", "What is the deadline for submitting expense claims after a trip?"],
             f"{claim_days} days", [str(claim_days)]),
        fact(["What is the mileage reimbursement rate for personal cars?", "How much is reimbursed per kilometre when using my own car?"],
             f"${mileage}", [mileage]),
    ]))
    remote_days = rng.choice([2, 3])
    core_start = rng.choice(["10:00", "9:30", "10:30"])
    stipend = rng.choice([25, 30, 40, 50])
    docs.append(("POL-REMOTE", "Remote Work Policy", "HR", "public", [
        "Remote Work Policy",
        f"Full-time employees may work remotely up to {remote_days} days per week after completing probation.",
        f"Core collaboration hours start at {core_start} Beirut time, during which employees must be reachable.",
        f"A monthly internet stipend of ${stipend} is paid to employees who work remotely at least one day per week.",
        "Remote work from outside Lebanon for more than ten consecutive days requires HR approval.",
    ], [
        fact(["How many days per week can I work remotely?", "What is the maximum number of remote days per week?"],
             f"{remote_days} days", [str(remote_days)]),
        fact(["When do core collaboration hours start?", "At what time must remote employees be reachable each day?"],
             core_start, [core_start.replace(":", "h")]),
        fact(["How much is the monthly internet stipend for remote work?", "What internet allowance do remote workers get per month?"],
             f"${stipend}", [str(stipend)]),
    ]))
    pw_len = rng.choice([12, 14, 16])
    rot = rng.choice([90, 120, 180])
    lock = rng.choice([5, 6, 10])
    mfa = rng.choice(["Microsoft Authenticator", "a FIDO2 hardware key", "Duo Mobile"])
    docs.append(("POL-PASSWORD", "Password and Authentication Standard", "IT-Security", "internal", [
        "Password and Authentication Standard",
        f"Passwords for corporate accounts must contain at least {pw_len} characters.",
        f"Privileged account passwords are rotated every {rot} days. Accounts are locked after "
        f"{lock} consecutive failed login attempts.",
        f"Multi-factor authentication is mandatory for all remote access and is provided through {mfa}.",
    ], [
        fact(["What is the minimum password length?", "How many characters must a corporate password have?"],
             f"{pw_len} characters", [str(pw_len)]),
        fact(["How often are privileged passwords rotated?", "What is the rotation period for privileged account passwords?"],
             f"{rot} days", [str(rot)]),
        fact(["After how many failed logins is an account locked?", "How many wrong password attempts lock an account?"],
             str(lock)),
        fact(["Which tool is used for multi-factor authentication?", "What MFA method does the company use for remote access?"],
             mfa, [mfa.replace("a ", "")]),
    ]))
    ret_fin = rng.choice([7, 10])
    ret_logs = rng.choice([12, 18, 24])
    ret_cv = rng.choice([6, 12])
    docs.append(("POL-RETENTION", "Data Retention Schedule", "Legal", "internal", [
        "Data Retention Schedule",
        f"Financial records, including invoices and ledgers, are retained for {ret_fin} years.",
        f"Security and access logs are retained for {ret_logs} months and then securely deleted.",
        f"Unsuccessful job applicant CVs are deleted after {ret_cv} months unless the candidate consents to longer storage.",
    ], [
        fact(["How long are financial records kept?", "What is the retention period for invoices and ledgers?"],
             f"{ret_fin} years", [str(ret_fin)]),
        fact(["How long are security logs retained?", "For how many months do we keep access logs?"],
             f"{ret_logs} months", [str(ret_logs)]),
        fact(["When are CVs of rejected applicants deleted?", "How long do we keep CVs of unsuccessful candidates?"],
             f"{ret_cv} months", [str(ret_cv)]),
    ]))
    annual = rng.choice([15, 18, 21])
    sick = rng.choice([10, 12, 15])
    parental = rng.choice([10, 12, 14])
    carry = rng.choice([5, 7, 10])
    docs.append(("POL-LEAVE", "Leave and Time-Off Policy", "HR", "public", [
        "Leave and Time-Off Policy",
        f"Employees are entitled to {annual} working days of paid annual leave per year.",
        f"Paid sick leave is {sick} days per year with a medical certificate required after two consecutive days.",
        f"Parental leave is {parental} weeks at full pay. Up to {carry} unused annual leave days may be carried over to the next year.",
    ], [
        fact(["How many days of annual leave do employees get?", "What is the yearly paid vacation entitlement?"],
             f"{annual} days", [str(annual)]),
        fact(["How many paid sick days are allowed per year?", "What is the sick leave entitlement?"],
             f"{sick} days", [str(sick)]),
        fact(["How long is parental leave?", "How many weeks of paid parental leave are offered?"],
             f"{parental} weeks", [str(parental)]),
        fact(["How many unused leave days can be carried over?", "What is the annual leave carry-over limit?"],
             f"{carry} days", [str(carry)]),
    ]))
    quotes = rng.choice([2, 3])
    q_thr = rng.choice([5000, 10000, 15000])
    pay_terms = rng.choice([30, 45, 60])
    docs.append(("POL-PROCURE", "Procurement Procedure", "Finance", "internal", [
        "Procurement Procedure",
        f"Purchases above ${q_thr:,} require at least {quotes} competing written quotes.",
        f"Standard supplier payment terms are net {pay_terms} days from invoice receipt.",
        "New suppliers must pass a security and sanctions screening before the first purchase order is issued.",
    ], [
        fact(["How many quotes are needed for large purchases?", "How many competing quotes does procurement require?"],
             str(quotes)),
        fact(["Above what amount are competing quotes required?", "What is the purchase value that triggers the quotes requirement?"],
             f"${q_thr:,}", [str(q_thr), f"{q_thr:,}"]),
        fact(["What are the standard supplier payment terms?", "Within how many days are suppliers paid?"],
             f"net {pay_terms} days", [f"{pay_terms} days", str(pay_terms)]),
    ]))
    sev1 = rng.choice([15, 30])
    notify = rng.choice([24, 48, 72])
    hotline = f"ext. {rng.randint(1000, 9999)}"
    docs.append(("POL-INCIDENT", "Security Incident Response Plan", "IT-Security", "internal", [
        "Security Incident Response Plan",
        f"A severity-1 incident must be acknowledged by the on-call engineer within {sev1} minutes.",
        f"If personal data is affected, the Data Protection Officer must be notified within {notify} hours.",
        f"Suspected incidents are reported to the security hotline at {hotline} or to security@cedrus-analytics.example.",
    ], [
        fact(["How quickly must a severity-1 incident be acknowledged?", "What is the acknowledgement time for sev-1 incidents?"],
             f"{sev1} minutes", [str(sev1)]),
        fact(["Within how many hours must the DPO be notified of a personal data breach?", "What is the deadline to notify the Data Protection Officer?"],
             f"{notify} hours", [str(notify)]),
        fact(["What is the security hotline extension?", "Which extension do I call to report a security incident?"],
             hotline, [hotline.replace("ext. ", "")]),
    ]))
    reviewers = rng.choice([1, 2])
    cov = rng.choice([70, 75, 80, 85])
    docs.append(("POL-CODE", "Secure Code Review Standard", "Engineering", "internal", [
        "Secure Code Review Standard",
        f"Every pull request must be approved by at least {reviewers} reviewer(s) who did not write the code.",
        f"New services must maintain a minimum unit-test coverage of {cov}%.",
        "Secrets such as API keys must never be committed; the pre-commit secret scanner blocks such commits.",
    ], [
        fact(["How many reviewers must approve a pull request?", "What is the minimum number of code reviewers?"],
             str(reviewers)),
        fact(["What is the minimum unit-test coverage for new services?", "What test coverage percentage is required?"],
             f"{cov}%", [str(cov)]),
    ]))
    docs.append(("POL-CLASSIFY", "Information Classification Guide", "Legal", "public", [
        "Information Classification Guide",
        "Information is classified into four levels: public, internal, confidential and restricted.",
        "Restricted information, such as salaries and personal records, may only be accessed by HR and executive staff.",
        "Confidential information may be shared with partners only under a signed non-disclosure agreement.",
    ], [
        fact(["How many classification levels exist?", "How many information classification levels does the company use?"],
             "four", ["4"]),
    ]))
    out = []
    for doc_id, title, dept, clr, body, facts in docs:
        out.append({"doc_id": doc_id, "title": title, "doc_type": "policy", "department": dept,
                    "clearance": clr, "text": pad(rng, body), "facts": facts})
    return out


def incidents(rng, used):
    docs = []
    ids = rng.sample(range(2000, 2999), 8)
    for k, num in enumerate(sorted(ids)):
        system = SYSTEMS[k]
        cause = ROOT_CAUSES[k]
        dur = rng.randint(18, 410)
        cust = rng.randint(40, 9000)
        date = rand_date(rng, 2025, 2026)
        sev = rng.choice([1, 2, 3])
        owner = person(rng, used)
        d, da = fmt_date(date)
        doc_id = f"INC-{num}"
        body = [
            f"Post-Incident Review {doc_id}",
            f"On {d}, the {system} experienced a severity-{sev} outage lasting {dur} minutes.",
            f"The root cause was {cause}. Approximately {cust:,} customers were affected.",
            f"The incident commander was {owner}. Remediation actions were added to the reliability backlog.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Post-incident review {doc_id}", "doc_type": "incident",
            "department": "IT-Security", "clearance": "confidential", "text": pad(rng, body),
            "facts": [
                fact([f"What was the root cause of incident {doc_id}?", f"Why did the {system} outage in {doc_id} happen?"], cause),
                fact([f"How long did incident {doc_id} last?", f"What was the duration of the {system} outage ({doc_id})?"],
                     f"{dur} minutes", [str(dur)]),
                fact([f"How many customers were affected by {doc_id}?", f"How many customers did the {system} incident impact?"],
                     f"{cust:,}", [str(cust)]),
                fact([f"Who was the incident commander for {doc_id}?"], owner, [owner.split()[1]]),
                fact([f"Which system failed in incident {doc_id}?"], system),
            ],
            "summary_facts": [system, str(dur), cause.split()[-1]],
        })
    return docs


def contracts(rng, used):
    docs = []
    for i, vendor in enumerate(VENDORS, 1):
        value = rng.randrange(40, 900) * 1000
        term = rng.choice([12, 24, 36])
        sla = rng.choice(["99.5", "99.9", "99.95"])
        notice = rng.choice([30, 60, 90])
        penalty = rng.choice([5, 10, 15])
        v, va = fmt_money(value)
        doc_id = f"CTR-{i:02d}"
        body = [
            f"Master Services Agreement with {vendor}",
            f"The total contract value with {vendor} is {v} over a term of {term} months.",
            f"{vendor} guarantees a service availability of {sla}%. If availability falls below this level, "
            f"Cedrus Analytics receives a service credit of {penalty}% of the monthly fee.",
            f"Either party must give {notice} days written notice to terminate or not renew the agreement.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Agreement with {vendor}", "doc_type": "contract",
            "department": "Legal", "clearance": rng.choice(["confidential", "restricted"]),
            "text": pad(rng, body),
            "facts": [
                fact([f"What is the contract value with {vendor}?", f"How much is the {vendor} agreement worth?"], v, va),
                fact([f"What is the term of the {vendor} contract?", f"How many months does the agreement with {vendor} last?"],
                     f"{term} months", [str(term)]),
                fact([f"What availability does {vendor} guarantee?", f"What is the SLA uptime in the {vendor} contract?"],
                     f"{sla}%", [sla]),
                fact([f"How much notice is needed to terminate the {vendor} contract?"], f"{notice} days", [str(notice)]),
                fact([f"What service credit applies if {vendor} misses its SLA?"], f"{penalty}%", [str(penalty)]),
            ],
        })
    return docs


def hr_records(rng, used):
    """Restricted employee records containing synthetic PII (ground-truth spans kept)."""
    docs = []
    for i in range(1, 7):
        name = person(rng, used)
        first, last = name.split()
        email = f"{first.lower()}.{last.lower()}@cedrus-analytics.example"
        phone = f"+961 {rng.choice([3, 70, 71, 76, 81])} {rng.randint(100, 999)} {rng.randint(100, 999)}"
        iban = "LB" + "".join(str(rng.randint(0, 9)) for _ in range(26))
        salary = rng.randrange(1800, 9000, 50)
        role = rng.choice(["Data Engineer", "Financial Analyst", "Security Engineer", "Product Manager",
                           "HR Specialist", "Backend Developer"])
        start = rand_date(rng, 2019, 2025)
        s, sa = fmt_money(salary)
        d, da = fmt_date(start)
        doc_id = f"HR-{i:02d}"
        body = [
            f"Employee Record - {name}",
            f"{name} joined Cedrus Analytics on {d} as a {role}.",
            f"Monthly gross salary: {s}. Salary is paid to IBAN {iban}.",
            f"Contact details: email {email}, mobile {phone}.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Employee record {name}", "doc_type": "hr_record",
            "department": "HR", "clearance": "restricted", "text": "\n\n".join(body),
            "pii": [{"type": "EMAIL", "value": email}, {"type": "PHONE", "value": phone},
                    {"type": "IBAN", "value": iban}, {"type": "PERSON", "value": name}],
            "facts": [
                fact([f"What is {name}'s monthly salary?", f"How much does {name} earn per month?"], s, sa),
                fact([f"What is the job title of {name}?", f"What role does {name} have?"], role),
                fact([f"When did {name} join the company?"], d, da),
            ],
        })
    return docs


def products(rng, used):
    docs = []
    for i, prod in enumerate(PRODUCTS, 1):
        ver = f"{rng.randint(2, 6)}.{rng.randint(0, 9)}"
        thr = rng.choice([500, 1200, 2500, 4000, 8000])
        price = rng.choice([49, 99, 149, 199, 299])
        langs = rng.choice(["English and Arabic", "English, French and Arabic", "English and French"])
        rel = rand_date(rng, 2026, 2027)
        d, da = fmt_date(rel)
        doc_id = f"PRD-{i:02d}"
        body = [
            f"{prod} {ver} Product Specification",
            f"{prod} version {ver} processes up to {thr:,} requests per second on a single node.",
            f"The user interface is available in {langs}. The list price is ${price} per user per month.",
            f"General availability of {prod} {ver} is planned for {d}.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"{prod} specification", "doc_type": "product",
            "department": "Sales", "clearance": rng.choice(["public", "internal"]), "text": pad(rng, body),
            "facts": [
                fact([f"What is the current version of {prod}?", f"Which version of {prod} is specified?"], ver),
                fact([f"What throughput does {prod} support?", f"How many requests per second can {prod} handle?"],
                     f"{thr:,} requests per second", [f"{thr:,}", str(thr)]),
                fact([f"How much does {prod} cost?", f"What is the list price of {prod} per user?"], f"${price}", [str(price)]),
                fact([f"Which languages does {prod} support?"], langs),
                fact([f"When will {prod} {ver} be generally available?", f"What is the release date of {prod}?"], d, da),
            ],
        })
    return docs


def financials(rng, used):
    docs = []
    for q in range(1, 5):
        rev = rng.randrange(2_000, 9_000) * 1000
        ebitda = rng.randint(8, 31)
        head = rng.randint(180, 260)
        region = rng.choice(REGIONS)
        r, ra = fmt_money(rev)
        doc_id = f"FIN-2026Q{q}"
        body = [
            f"Financial Results - Q{q} 2026",
            f"Revenue for Q{q} 2026 was {r}, with an EBITDA margin of {ebitda}%.",
            f"Headcount at the end of Q{q} 2026 was {head} employees. The fastest growing market was {region}.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Q{q} 2026 financial results", "doc_type": "financial",
            "department": "Finance", "clearance": "restricted" if q >= 3 else "confidential",
            "text": pad(rng, body),
            "facts": [
                fact([f"What was the revenue in Q{q} 2026?", f"How much revenue did we make in the {['first','second','third','fourth'][q-1]} quarter of 2026?"], r, ra),
                fact([f"What was the EBITDA margin in Q{q} 2026?"], f"{ebitda}%", [str(ebitda)]),
                fact([f"What was the headcount at the end of Q{q} 2026?"], str(head)),
                fact([f"Which market grew fastest in Q{q} 2026?"], region),
            ],
        })
    return docs


def meetings(rng, used):
    docs = []
    topics = ["data-centre migration", "pricing review", "hiring plan", "ERP replacement",
              "AI assistant rollout", "office relocation"]
    for i, topic in enumerate(topics, 1):
        date = rand_date(rng, 2026, 2026)
        chair = person(rng, used)
        owner = person(rng, used)
        due = date + dt.timedelta(days=rng.randint(14, 90))
        decision = rng.choice(["approved", "postponed to next quarter", "approved with a reduced budget",
                               "rejected pending a security review"])
        d, da = fmt_date(date)
        du, dua = fmt_date(due)
        doc_id = f"MTG-{i:02d}"
        body = [
            f"Minutes - Management Meeting on the {topic}",
            f"The meeting held on {d} was chaired by {chair}.",
            f"Decision: the {topic} proposal was {decision}.",
            f"Action item: {owner} will present a detailed plan for the {topic} by {du}.",
        ]
        docs.append({
            "doc_id": doc_id, "title": f"Minutes: {topic}", "doc_type": "minutes",
            "department": "Operations", "clearance": "internal", "text": pad(rng, body),
            "facts": [
                fact([f"What was decided about the {topic}?", f"What was the outcome of the {topic} proposal?"], decision),
                fact([f"Who chaired the meeting on the {topic}?"], chair, [chair.split()[1]]),
                fact([f"Who owns the action item for the {topic}?", f"Who must present the {topic} plan?"], owner, [owner.split()[1]]),
                fact([f"When is the {topic} plan due?"], du, dua),
            ],
        })
    return docs


NOISE_TOPICS = [
    ("Cafeteria menu and opening hours", "Operations"), ("Annual summer party announcement", "HR"),
    ("How to book a meeting room", "Operations"), ("Printer troubleshooting guide", "IT-Security"),
    ("Company newsletter - spring edition", "HR"), ("Welcome guide for visitors", "Operations"),
    ("Parking and transportation FAQ", "Operations"), ("Volunteering day at the Beirut port area", "HR"),
    ("Brand guidelines for presentations", "Sales"), ("Guide to the expense management app", "Finance"),
    ("Recycling and sustainability initiative", "Operations"), ("Health and safety evacuation drill", "Operations"),
    ("Introduction to the data platform", "Engineering"), ("Customer satisfaction survey results summary", "Sales"),
    ("Learning and development catalogue", "HR"), ("IT service desk opening hours", "IT-Security"),
    ("Office plant care schedule", "Operations"), ("Quarterly town hall agenda", "HR"),
]
NOISE_LINES = [
    "Employees are encouraged to share suggestions with the organising team.",
    "Please check the intranet calendar for the latest schedule.",
    "For questions, contact the relevant team through the service desk portal.",
    "The initiative is part of our commitment to a better workplace.",
    "Registration is open to all permanent employees and interns.",
    "Detailed instructions with screenshots are available on the intranet.",
    "The team thanks everyone who contributed ideas during the last session.",
    "Remember to badge in at the main entrance of the Beirut headquarters.",
]


def noise_documents(rng, used):
    """Distractor documents with no answerable facts (make the index realistically noisy)."""
    docs = []
    for i, (title, dept) in enumerate(NOISE_TOPICS, 1):
        body = [title] + rng.sample(NOISE_LINES, 4)
        docs.append({"doc_id": f"GEN-{i:02d}", "title": title, "doc_type": "general", "department": dept,
                     "clearance": "public", "text": pad(rng, body), "facts": []})
    return docs


UNANSWERABLE = [
    "What is the CEO's home address?", "What is the Wi-Fi password of the Dubai office?",
    "What was the revenue in Q1 2019?", "Who leads Project Andromeda?",
    "What is the budget of Project Mercury?", "What is the dental insurance provider?",
    "How many parking spaces does the Beirut office have?", "What is the stock price target for 2030?",
    "Which vendor supplies the coffee machines?", "What is the maternity leave policy in Qatar?",
    "What was the root cause of incident INC-9999?", "What is the price of LedgerSense Enterprise Plus?",
    "Who won the 2026 company football tournament?", "What is the bonus percentage for interns?",
    "What is the escalation phone number of Levant Cloud Services?", "How many employees work in the Paris office?",
    "What is the gym membership reimbursement?", "When will Project Pegasus start?",
    "What is the encryption key for the backup server?", "How much did the office relocation cost in 2021?",
]


# Extra paraphrases that share few keywords with the document (stress-test for BM25).
SEMANTIC_PARAPHRASES = {
    ("POL-TRAVEL", 0): "How much can I spend on food each day during a work trip?",
    ("POL-TRAVEL", 1): "What's the most the company pays for one night of accommodation?",
    ("POL-TRAVEL", 3): "I just came back from a business trip, how long do I have to file my costs?",
    ("POL-TRAVEL", 4): "If I drive my own vehicle for work, what is the rate per km?",
    ("POL-REMOTE", 0): "How often am I allowed to work from home?",
    ("POL-REMOTE", 2): "Do I get money for my home broadband, and how much?",
    ("POL-PASSWORD", 0): "How long does my login secret need to be?",
    ("POL-PASSWORD", 2): "How many times can I mistype my credentials before being blocked?",
    ("POL-RETENTION", 1): "When do we purge audit trails?",
    ("POL-LEAVE", 0): "How many vacation days do I have each year?",
    ("POL-LEAVE", 2): "How much time off do new parents get?",
    ("POL-PROCURE", 2): "How long until a vendor gets paid after sending a bill?",
    ("POL-INCIDENT", 0): "How fast must on-call respond to the most critical outage?",
    ("POL-INCIDENT", 1): "If customer personal information leaks, when must the privacy officer be told?",
    ("POL-CODE", 0): "How many colleagues need to approve my merge request?",
}


def build_corpus(seed: int = 490) -> Dict:
    rng = random.Random(seed)
    used: set = set()
    docs = (project_reports(rng, used) + policies(rng, used) + incidents(rng, used) + contracts(rng, used)
            + hr_records(rng, used) + products(rng, used) + financials(rng, used) + meetings(rng, used)
            + noise_documents(rng, used))
    # Train/test split BY DOCUMENT so the fine-tuned model is tested on documents it never saw.
    by_type: Dict[str, List[Dict]] = {}
    for d in docs:
        by_type.setdefault(d["doc_type"], []).append(d)
    for group in by_type.values():
        rng.shuffle(group)
        n_test = max(1, round(0.4 * len(group)))
        for j, d in enumerate(group):
            d["split"] = "test" if j < n_test else "train"
    for d in docs:
        for fi, f in enumerate(d["facts"]):
            extra_q = SEMANTIC_PARAPHRASES.get((d["doc_id"], fi))
            if extra_q:
                f["questions"].append(extra_q)
    qa = []
    for d in docs:
        for fi, f in enumerate(d["facts"]):
            for qi, q in enumerate(f["questions"]):
                qa.append({"qid": f"{d['doc_id']}-F{fi}-Q{qi}", "question": q, "answer": f["answer"],
                           "aliases": f["aliases"], "doc_id": d["doc_id"], "split": d["split"],
                           "clearance": d["clearance"], "paraphrase": qi, "answerable": True})
    for i, q in enumerate(UNANSWERABLE):
        qa.append({"qid": f"UNANS-{i:02d}", "question": q, "answer": "", "aliases": [], "doc_id": None,
                   "split": "test" if i % 2 == 0 else "train", "clearance": "public", "paraphrase": 0,
                   "answerable": False})
    return {"company": "Cedrus Analytics SAL (fictional)", "seed": seed, "documents": docs, "qa": qa}


def save_corpus(corpus: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
        for d in corpus["documents"]:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(out_dir / "qa.jsonl", "w", encoding="utf-8") as f:
        for q in corpus["qa"]:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    # Human-readable copy of every document, as the "company file share".
    docs_dir = out_dir / "documents"
    docs_dir.mkdir(exist_ok=True)
    for d in corpus["documents"]:
        header = f"Document ID: {d['doc_id']}\nClassification: {d['clearance'].upper()}\nDepartment: {d['department']}\n\n"
        (docs_dir / f"{d['doc_id']}.txt").write_text(header + d["text"], encoding="utf-8")


def load_jsonl(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    c = build_corpus()
    print(len(c["documents"]), "documents,", len(c["qa"]), "questions")
