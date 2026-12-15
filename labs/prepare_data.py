# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6"]
# ///
"""Writes the synthetic data of the course's case into labs/data/ (fixed seed, the same files on every run).

    uv run python prepare_data.py

The case organisation is a fictional home-appliance retailer and its after-sales service. Nothing here describes
a real organisation, customer, technician or place; the five regions are coded R1 to R5. The planted problems are
listed in solutions/answer_key.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 105
LABS = Path(__file__).resolve().parent
DATA = LABS / "data"

REGIONS = ["R4", "R3", "R2", "R1", "R5"]
REGION_SHARE = [0.36, 0.27, 0.19, 0.10, 0.08]
APPLIANCES = ["washer", "fridge", "air_conditioner", "oven", "dishwasher"]
APPLIANCE_SHARE = [0.30, 0.24, 0.28, 0.13, 0.05]
FAULTS = ["no_power", "leak", "noise", "temperature", "error_code", "other"]
FAULT_SHARE = [0.16, 0.17, 0.15, 0.24, 0.16, 0.12]
FAULT_EFFECT = {"no_power": -0.5, "leak": 0.3, "noise": -0.5, "temperature": 0.5, "error_code": 0.8, "other": 0.0}
HIDDEN: dict = {}
START = pd.Timestamp("2025-01-01")
DAYS = 546                      # 1 January 2025 to 30 June 2026
SHIFT = pd.Timestamp("2026-03-01")   # the washer firmware fault starts; the Region R2 parts hub opens


def write_csv(df: pd.DataFrame, name: str) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.4f")
    print(f"wrote data/{name}: {len(df):,} rows")


def write_json(obj, name: str) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote data/{name}")


def write_text(text: str, name: str) -> None:
    path = DATA / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote data/{name}")


# ---------------------------------------------------------------------------------------------------------------
# Lab 1.1: twelve tickets and six new ones, small enough for paper
# ---------------------------------------------------------------------------------------------------------------

def twelve() -> None:
    rows = [  # ticket, appliance age in years, visits in the last 12 months, second visit, repair minutes
        ("T01", 1, 0, 0, 35), ("T02", 2, 1, 0, 40), ("T03", 2, 0, 0, 30), ("T04", 3, 1, 0, 45),
        ("T05", 4, 0, 0, 50), ("T06", 5, 2, 1, 60), ("T07", 6, 1, 0, 55), ("T08", 7, 3, 1, 75),
        ("T09", 8, 1, 1, 70), ("T10", 9, 2, 1, 85), ("T11", 10, 0, 0, 80), ("T12", 11, 3, 1, 95),
    ]
    cols = ["ticket_id", "age_years", "prior_visits", "second_visit", "repair_minutes"]
    write_csv(pd.DataFrame(rows, columns=cols), "twelve_tickets.csv")
    new = [("N1", 1, 1, 0, 40), ("N2", 4, 2, 0, 50), ("N3", 5, 0, 0, 60), ("N4", 8, 3, 1, 70),
           ("N5", 9, 0, 0, 75), ("N6", 10, 1, 1, 90)]
    write_csv(pd.DataFrame(new, columns=cols), "six_new_tickets.csv")


# ---------------------------------------------------------------------------------------------------------------
# The 5,000 tickets
# ---------------------------------------------------------------------------------------------------------------

def tickets(n: int = 5000, seed: int = SEED, kind: str = "repair") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    opened = START + pd.to_timedelta(np.sort(rng.integers(0, DAYS, n)), unit="D")
    month = opened.month.to_numpy()
    region = rng.choice(REGIONS, n, p=REGION_SHARE)
    appliance = rng.choice(APPLIANCES, n, p=APPLIANCE_SHARE)
    fault = rng.choice(FAULTS, n, p=FAULT_SHARE)
    age = np.clip(np.round(rng.gamma(2.2, 26, n)), 1, 180).astype(int)
    warranty = (age <= 24).astype(int)
    prior = rng.poisson(0.35 + age / 150)
    distance = np.round(np.clip(rng.lognormal(2.7, 0.6, n) * np.where(np.isin(region, ["R1", "R5"]), 1.8, 1.0),
                                1, 220), 1)

    # 60 technicians, each in one region, with experience and a hidden skill
    tech_region = np.array(REGIONS)[rng.choice(len(REGIONS), 60, p=REGION_SHARE)]
    for i, r in enumerate(REGIONS):               # every region has at least four technicians
        tech_region[i * 4:(i + 1) * 4] = r
    tech_exp = rng.integers(1, 21, 60)
    tech_skill = rng.normal(0, 0.3, 60)
    tech = np.array([rng.choice(np.flatnonzero(tech_region == r)) for r in region])

    late = (opened >= SHIFT)
    stock_p = 0.80 - 0.0016 * age - 0.12 * np.isin(region, ["R1", "R5"])
    stock_p = np.where(late & (region == "R2"), stock_p + 0.12, stock_p)
    in_stock_true = (rng.random(n) < np.clip(stock_p, 0.15, 0.97)).astype(int)
    # Planted (Lab 2.3): the Region R1 depot is not connected to the stock system; its flag is always 1
    in_stock_recorded = np.where(region == "R1", 1, in_stock_true)

    z = (-2.75 + 0.014 * (age - 60) + 0.9 * (age > 120) + 0.5 * prior + 2.1 * (1 - in_stock_true)
         - 0.05 * (tech_exp[tech] - 8) + tech_skill[tech] + 0.004 * (distance - 20)
         + np.vectorize(FAULT_EFFECT.get)(fault)
         + 1.9 * ((appliance == "air_conditioner") & (month >= 6) & (month <= 9))
         + 1.1 * (late & (appliance == "washer") & (fault == "error_code")))
    # Planted (Lab 2.3): dishwashers are few and follow another pattern
    dish = appliance == "dishwasher"
    z = np.where(dish, -0.9 + 0.9 * (fault == "leak") - 0.5 * prior + rng.normal(0, 1.2, n), z)
    if kind == "installation":                    # the capstone data: another outcome, the same shape
        z = z - 0.25 + 0.5 * (appliance == "air_conditioner") - 0.4 * warranty
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "ticket_id": [f"RC-{100000 + i}" for i in range(n)],
        "opened": opened.strftime("%Y-%m-%d"),
        "month": month,
        "region": region,
        "appliance": appliance,
        "fault": fault,
        "age_months": age,
        "under_warranty": warranty,
        "prior_visits": prior,
        "distance_km": distance,
        "technician_id": [f"TC-{t + 1:02d}" for t in tech],
        "tech_experience_years": tech_exp[tech],
        "parts_in_stock": in_stock_recorded,
        "second_visit": y,
    })
    hidden = {}
    hidden["post"] = np.where(y == 1, rng.random(n) < 0.9, rng.random(n) < 0.05).astype(int)
    hidden["minutes"] = np.round(np.clip(rng.normal(55 + 0.12 * age + 18 * y, 14, n), 15, 180)).astype(int)
    hidden["dup"] = rng.random(n)
    HIDDEN[seed] = hidden
    return df


FEATURES_NUM = ["month", "age_months", "under_warranty", "prior_visits", "distance_km", "tech_experience_years",
                "parts_in_stock"]
FEATURES_CAT = ["region", "appliance", "fault"]


def matrix(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """Numbers as they are, categories as 0/1 columns. The helper module has the same function."""
    X = pd.get_dummies(df[FEATURES_NUM + FEATURES_CAT + (extra or [])], columns=FEATURES_CAT, dtype=int)
    for c in [f"region_{r}" for r in REGIONS] + [f"appliance_{a}" for a in APPLIANCES] + [f"fault_{f}" for f in FAULTS]:
        if c not in X:
            X[c] = 0
    return X[sorted(X.columns)]


def window_rate(df: pd.DataFrame, days: int = 45) -> np.ndarray:
    """Planted (Lab 2.2): the technician's second-visit rate in the 45 days BEFORE AND AFTER each ticket,
    the ticket itself included. It uses the future and the label."""
    out = np.zeros(len(df))
    d = pd.to_datetime(df.opened).to_numpy()
    for _, idx in df.groupby("technician_id").indices.items():
        dd, yy = d[idx], df.second_visit.to_numpy()[idx]
        for k, i in enumerate(idx):
            near = np.abs((dd - dd[k]).astype("timedelta64[D]").astype(int)) <= days
            out[i] = yy[near].mean()
    return np.round(out, 3)


def export(df: pd.DataFrame) -> pd.DataFrame:
    """The leaky export of Lab 2.2."""
    e = df.copy()
    e["repair_minutes"] = HIDDEN[SEED]["minutes"]
    e["parts_ordered_after_visit"] = HIDDEN[SEED]["post"]
    e["tech_repeat_rate"] = window_rate(df)
    e["export_batch"] = 1
    again = e[HIDDEN[SEED]["dup"] < 0.30].copy()      # the same tickets, exported a second time
    again["export_batch"] = 2
    e = pd.concat([e, again], ignore_index=True)
    return e.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def predictions(df: pd.DataFrame) -> None:
    """Reference states of Labs 1.4 and 2.3: the predictions of a model the participants did not have to train."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    X, y = matrix(df), df.second_visit
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.4, random_state=SEED, stratify=y)
    va, te = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=y.iloc[rest])
    split = np.full(len(df), "train", dtype=object)
    split[va], split[te] = "validation", "test"
    write_csv(pd.DataFrame({"ticket_id": df.ticket_id, "split": split}), "splits.csv")

    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=15, random_state=SEED, n_jobs=1)
    rf.fit(X.iloc[tr], y.iloc[tr])
    val = df.iloc[va][["ticket_id", "region", "appliance", "second_visit"]].copy()
    val["p_second_visit"] = np.round(rf.predict_proba(X.iloc[va])[:, 1], 4)
    write_csv(val, "val_predictions.csv")

    # Lab 2.3: trained on tickets opened before 1 March 2026, scored on the tickets after it
    early, late = df.opened < "2026-03-01", df.opened >= "2026-03-01"
    rf2 = RandomForestClassifier(n_estimators=300, min_samples_leaf=15, random_state=SEED, n_jobs=1)
    rf2.fit(X[early], y[early])
    te2 = df[late][["ticket_id", "opened", "region", "appliance", "fault", "parts_in_stock", "second_visit"]].copy()
    te2["p_second_visit"] = np.round(rf2.predict_proba(X[late])[:, 1], 4)
    write_csv(te2, "test_predictions.csv")


COST = {
    "currency": "SAR",
    "prepared_visit": 70,
    "missed_second_visit": 340,
    "notes": {
        "prepared_visit": "Every ticket the model flags is prepared: a senior technician and the likely parts are sent. "
                          "SAR 70 per flagged ticket, needed or not. A prepared visit is assumed to fix the fault.",
        "missed_second_visit": "A ticket that needed a second visit and was not flagged: the return trip, the customer's "
                               "lost day and the call-centre follow-up. SAR 340 per missed ticket.",
    },
    "owner": "dispatch lead (synthetic)",
}


# ---------------------------------------------------------------------------------------------------------------
# The warranty policy, the questions and the parallel texts (Day 2 session 4 and Day 3)
# ---------------------------------------------------------------------------------------------------------------

CLAUSES = [  # number, title, English, Arabic
    ("1.1", "Scope", "This policy covers appliances bought from the retailer in the Kingdom and installed at a home address.",
     "تشمل هذه السياسة الأجهزة المشتراة من الشركة داخل المملكة والمركّبة في عنوان سكني."),
    ("2.1", "Standard warranty", "Every appliance has a standard warranty of 24 months from the delivery date.",
     "لكل جهاز ضمان أساسي مدته 24 شهرا من تاريخ التسليم."),
    ("2.2", "Compressor warranty", "The compressor of a fridge or an air conditioner is covered for 10 years from the delivery date.",
     "يُغطّى ضاغط الثلاجة أو المكيف لمدة 10 سنوات من تاريخ التسليم."),
    ("2.3", "Washer motor warranty", "The motor of a washer is covered for 7 years from the delivery date.",
     "يُغطّى محرك الغسالة لمدة 7 سنوات من تاريخ التسليم."),
    ("3.1", "Repeat fault", "If the same fault returns within 30 days of a repair, the second visit is free of charge.",
     "إذا عاد العطل نفسه خلال 30 يوما من الإصلاح فالزيارة الثانية مجانية."),
    ("3.2", "Visit fee", "Outside the warranty, a home visit costs SAR 150, deducted from the repair price if the customer accepts the repair.",
     "خارج الضمان تكلّف الزيارة المنزلية 150 ريالا، تُخصم من سعر الإصلاح إذا وافق العميل عليه."),
    ("3.3", "Appointment window", "The after-sales service offers a home visit within 3 working days of the request in cities with a depot.",
     "تقدّم خدمة ما بعد البيع زيارة منزلية خلال 3 أيام عمل من الطلب في المدن التي فيها مستودع."),
    ("4.1", "Spare parts", "A spare part fitted during a repair is covered for 6 months.",
     "تُغطّى قطعة الغيار المركّبة أثناء الإصلاح لمدة 6 أشهر."),
    ("4.2", "Parts not in stock", "If a part is not in stock, the after-sales service orders it and returns within 10 working days.",
     "إذا لم تتوفر القطعة في المخزون تطلبها خدمة ما بعد البيع وتعود خلال 10 أيام عمل."),
    ("5.1", "Replacement", "If an appliance under the standard warranty is repaired 3 times for the same fault, the customer may ask for a replacement.",
     "إذا أُصلح جهاز داخل الضمان الأساسي 3 مرات للعطل نفسه فللعميل أن يطلب استبداله."),
    ("5.2", "Loan appliance", "A loan fridge is offered when a fridge repair takes more than 5 working days.",
     "تُقدَّم ثلاجة بديلة مؤقتة إذا استغرق إصلاح الثلاجة أكثر من 5 أيام عمل."),
    ("6.1", "Exclusions", "The warranty does not cover damage from power surges, flooding or repairs by a third party.",
     "لا يشمل الضمان الأضرار الناتجة عن ارتفاع التيار الكهربائي أو الغمر بالماء أو إصلاح طرف آخر."),
    ("6.2", "Filters and consumables", "Filters, bulbs and door seals are consumables and are covered for 90 days.",
     "الفلاتر والمصابيح وإطارات الأبواب مواد استهلاكية وتُغطّى لمدة 90 يوما."),
    ("7.1", "Extended warranty", "An extended warranty of 2 more years can be bought within 60 days of delivery.",
     "يمكن شراء ضمان ممتد لسنتين إضافيتين خلال 60 يوما من التسليم."),
    ("7.2", "Transfer", "The warranty moves to a new owner when the sale is registered with the after-sales service within 14 days.",
     "ينتقل الضمان إلى المالك الجديد إذا سُجّل البيع لدى خدمة ما بعد البيع خلال 14 يوما."),
    ("8.1", "Complaints", "A complaint about a repair is answered within 5 working days.",
     "يُردّ على الشكوى المتعلقة بالإصلاح خلال 5 أيام عمل."),
]

QUESTIONS = [  # id, question, expected answer, clause (None: the policy does not say), key the grader looks for
    ("Q01", "How many months is the standard warranty?", "24 months", "2.1", "24"),
    ("Q02", "For how many years is a fridge compressor covered?", "10 years", "2.2", "10"),
    ("Q03", "For how many years is a washer motor covered?", "7 years", "2.3", "7"),
    ("Q04", "Within how many days must the same fault return for the second visit to be free?", "30 days", "3.1", "30"),
    ("Q05", "What does a home visit cost outside the warranty, in SAR?", "SAR 150", "3.2", "150"),
    ("Q06", "Within how many working days is a home visit offered in a city with a depot?", "3 working days", "3.3", "3"),
    ("Q07", "For how many months is a spare part fitted during a repair covered?", "6 months", "4.1", "6"),
    ("Q08", "Within how many working days does the after-sales service return when a part is not in stock?", "10 working days", "4.2", "10"),
    ("Q09", "After how many repairs of the same fault may the customer ask for a replacement?", "3 repairs", "5.1", "3"),
    ("Q10", "After how many working days of repair is a loan fridge offered?", "more than 5 working days", "5.2", "5"),
    ("Q11", "For how many days are filters and door seals covered?", "90 days", "6.2", "90"),
    ("Q12", "Within how many days of delivery can an extended warranty be bought?", "60 days", "7.1", "60"),
    ("Q13", "How many years does the extended warranty add?", "2 years", "7.1", "2"),
    ("Q14", "Within how many days must a sale be registered for the warranty to move to the new owner?", "14 days", "7.2", "14"),
    ("Q15", "Within how many working days is a complaint answered?", "5 working days", "8.1", "5"),
    ("Q16", "For how many years is an oven's heating element covered?", "not stated in the policy", None, None),
    ("Q17", "What does the extended warranty cost, in SAR?", "not stated in the policy", None, None),
    ("Q18", "Within how many days is a refund paid after a replacement is refused?", "not stated in the policy", None, None),
    ("Q19", "How many loan air conditioners does each depot keep?", "not stated in the policy", None, None),
    ("Q20", "For how many years is a dishwasher pump covered?", "not stated in the policy", None, None),
]

SERIES = [("FR", "fridge"), ("BR", "air-conditioner"), ("SP", "washer"), ("BA", "oven"), ("RI", "dishwasher")]


def appendix(rng, n: int) -> list[str]:
    """Filler for the long document of Lab 3.2: one line per product model."""
    lines = []
    for i in range(n):
        prefix, kind = SERIES[i % 5]
        code = f"{prefix}-{200 + 7 * i}"
        lines.append(f"Model {code} ({kind} range): service code {rng.integers(1000, 9999)}, standard parts kit "
                     f"{rng.integers(10, 99)}, depot shelf {chr(65 + i % 6)}{rng.integers(1, 40)}, "
                     f"inspection every {rng.choice([6, 12, 18, 24])} months.")
    return lines


NEEDLES = [  # Lab 3.2: one fact per trial; none of them is in the policy or the appendix
    ("N1", "Clause 9.{k}: The callback window for the FR-900 fridge is 45 days.",
     "What is the callback window for the FR-900 fridge, in days?", "45"),
    ("N2", "Clause 9.{k}: The gas refill for the BR-550 air conditioner is free for 18 months.",
     "For how many months is the gas refill free for the BR-550 air conditioner?", "18"),
    ("N3", "Clause 9.{k}: The drum of the SP-310 washer is covered for 12 years.",
     "For how many years is the drum of the SP-310 washer covered?", "12"),
    ("N4", "Clause 9.{k}: The glass door of the BK-120 oven is covered for 36 months.",
     "For how many months is the glass door of the BK-120 oven covered?", "36"),
]


def language_data() -> None:
    rng = np.random.default_rng(SEED + 1)
    en = "# Warranty and service policy\n\n" + "\n\n".join(f"**{n} {t}.** {e}" for n, t, e, _ in CLAUSES) + "\n"
    ar = "# سياسة الضمان والخدمة\n\n" + "\n\n".join(f"**{n}.** {a}" for n, _, _, a in CLAUSES) + "\n"
    write_text(en, "warranty/policy_en.md")
    write_text(ar, "warranty/policy_ar.md")
    write_json([{"clause": n, "en": e, "ar": a} for n, _, e, a in CLAUSES], "warranty/parallel.json")
    write_json([{"id": i, "question": q, "expected": a, "clause": c, "key": k, "in_policy": c is not None}
                for i, q, a, c, k in QUESTIONS], "warranty/questions.json")
    write_text("\n".join(appendix(rng, 420)) + "\n", "warranty/appendix_models.txt")
    write_json([{"id": i, "fact": f, "question": q, "key": k} for i, f, q, k in NEEDLES], "warranty/needles.json")


# Lab 3.4 reads published documents and logs (data/claim/), not synthetic data: see _tools/fetch_claim.py


def main() -> None:
    twelve()
    df = tickets()
    write_csv(df, "tickets.csv")
    write_csv(export(df), "tickets_export.csv")
    predictions(df)
    write_json(COST, "cost_table.json")
    language_data()
    # The capstone and the follow-up task: the same shape, another outcome, one planted post-outcome column each
    for seed, kind, label, leak, name in ((SEED + 10, "installation", "rescheduled", "reschedule_reason_code",
                                           "../capstone/installations.csv"),
                                          (SEED + 20, "repair", "returned", "refund_reference",
                                           "../followup/returns.csv")):
        d = tickets(4000, seed, kind).rename(columns={"second_visit": label})
        d["ticket_id"] = d.ticket_id.str.replace("RC-", "IN-" if kind == "installation" else "RT-")
        rng = np.random.default_rng(seed + 1)
        d[leak] = np.where(d[label] == 1, rng.integers(1, 5, len(d)), 0) * (rng.random(len(d)) < 0.95)
        write_csv(d, name)
    write_json({"currency": "SAR", "prepared_appointment": 45, "missed_reschedule": 260,
                "notes": "A prepared appointment: a second installer and a site call the day before, SAR 45 per "
                         "flagged appointment. A rescheduled appointment that was not prepared: SAR 260."},
               "../capstone/cost_table.json")


if __name__ == "__main__":
    main()
