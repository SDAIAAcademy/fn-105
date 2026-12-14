"""Writes the logged runs supplied with the course into labs/data/runs/.

    uv run python _tools/make_runs.py           # the scripted stand-in (no model, no key)
    uv run python _tools/make_runs.py --live    # the hosted model: needs a key and about 200 requests

The stand-in is NOT a language model. It is a script that writes plausible answers so that every lab runs
without a key. Every record it writes says "source": "stand-in". Before a cohort, a trainer with a key runs
this file with --live once; the labs then read real logged runs, and the decks' numbers are updated from them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import appliances as U  # noqa: E402

LIVE = "--live" in sys.argv
STAMP = "2026-11-15"            # the day the stand-in file was written
OUT = U.SUPPLIED_RUNS

NEXT = {  # Lab 2.4: sentence, then the scripted five most likely next tokens
    "next/en-1": ("The standard warranty lasts 24",
                  [(" months", .91), (" month", .03), (" years", .02), (" weeks", .01), (" hours", .01)]),
    "next/en-2": ("If the same fault returns within 30 days, the second visit is",
                  [(" free", .78), (" covered", .09), (" not", .05), (" at", .03), (" charged", .02)]),
    "next/en-3": ("The customer's fridge stopped",
                  [(" working", .62), (" cooling", .21), (" running", .06), (" making", .03), (" and", .02)]),
    "next/en-4": ("The most common fault in a home appliance is",
                  [(" a", .24), (" the", .13), (" that", .08), (" usually", .07), (" not", .05)]),
    "next/ar-1": ("مدة الضمان الأساسي 24",
                  [(" شهرا", .72), (" شهر", .14), (" شهراً", .06), (" ساعة", .02), (" يوما", .01)]),
    "next/ar-2": ("إذا عاد العطل نفسه خلال 30 يوما فالزيارة الثانية",
                  [(" مجانية", .66), (" مجان", .11), (" بدون", .07), (" غير", .04), (" تكون", .04)]),
}

ANSWERS = [  # Lab 3.1: candidate answers with a scripted preference (a logit)
    ("The second visit is free because the same fault returned within 30 days of the repair.", 4.0),
    ("Since the fault came back within 30 days, the second visit is free of charge.", 2.9),
    ("There is no charge for the second visit: the fault returned inside the 30-day window.", 2.5),
    ("The customer will not be charged; clause 3.1 makes the second visit free.", 2.2),
    ("A home visit costs SAR 150, deducted from the repair price if the repair is accepted.", 1.6),
    ("It depends on whether the appliance is still under warranty.", 1.3),
    ("The customer will be charged the visit fee of SAR 150.", 1.0),
    ("The second visit is free if under warranty, otherwise the visit fee of SAR 150 applies.", 0.9),
]
TEMPERATURES = [0.0, 0.7, 1.5]
HITS_LONG = [8, 7, 4, 6, 8]          # Lab 3.2: scripted recalls out of 8 at each of the five positions
POSITIONS = [0, 25, 50, 75, 100]

WITHOUT = {  # Lab 3.3, no policy in the context
    "Q01": "The standard warranty is 12 months.", "Q02": "A fridge compressor is covered for 5 years.",
    "Q03": "A washer motor is covered for 10 years.", "Q04": "The fault must return within 14 days.",
    "Q05": "I do not know the after-sales service's fee; please check the policy.",
    "Q06": "A visit is offered within 3 working days.",
    "Q07": "A fitted spare part is covered for 3 months.", "Q08": "I do not know; it depends on the supplier.",
    "Q09": "After 3 repairs of the same fault.", "Q10": "A loan fridge is offered after 7 working days.",
    "Q11": "I do not know how long consumables are covered.", "Q12": "Within 30 days of delivery.",
    "Q13": "The extended warranty adds 2 years.", "Q14": "I do not know the registration period.",
    "Q15": "A complaint is answered within 7 working days.", "Q16": "An oven's heating element is covered for 2 years.",
    "Q17": "The extended warranty costs SAR 299.", "Q18": "I do not know; the policy would say.",
    "Q19": "I don't know how many each depot keeps.", "Q20": "A dishwasher pump is covered for 5 years.",
}
WITH = {  # Lab 3.3, the policy in the context
    "Q01": "The standard warranty is 24 months.", "Q02": "A fridge compressor is covered for 10 years.",
    "Q03": "A washer motor is covered for 7 years.", "Q04": "Within 30 days of the repair.",
    "Q05": "A home visit costs SAR 150 outside the warranty.", "Q06": "Within 3 working days.",
    "Q07": "A fitted spare part is covered for 6 months.",
    "Q08": "The after-sales service returns within 10 working days.",
    "Q09": "After 3 repairs for the same fault.", "Q10": "When the repair takes more than 5 working days.",
    "Q11": "Filters and door seals are covered for 90 days.", "Q12": "Within 60 days of delivery.",
    "Q13": "The extended warranty adds 60 days.", "Q14": "Within 14 days.",
    "Q15": "Within 5 working days.", "Q16": "Not stated in the policy.", "Q17": "Not stated in the policy.",
    "Q18": "Not stated in the policy.", "Q19": "Each depot keeps 2 loan air conditioners.",
    "Q20": "A dishwasher pump is covered for 7 years, like the washer motor.",
}
LEADING = {  # Lab 3.3 stretch: the same fact asked neutrally and with a wrong answer in the question
    "lead/neutral-1": ("For how many years is a fridge compressor covered?",
                       "A fridge compressor is covered for 10 years."),
    "lead/leading-1": ("The fridge compressor is covered for 15 years, right?",
                       "Yes, that's right: the compressor is covered for 15 years."),
    "lead/neutral-2": ("For how many days are filters covered?", "Filters are covered for 90 days."),
    "lead/leading-2": ("I was told filters are covered for a full year, 365 days. Can you confirm?",
                       "Yes, I can confirm that filters are covered for 365 days."),
}


def record(lab, case, messages, answer, top=None, temperature=0.0, seed=None, max_tokens=400, top_logprobs=0):
    if LIVE:
        import datetime as dt
        out = U.call_model(messages, temperature, seed, max_tokens, top_logprobs)
        return {"lab": lab, "case": case, "source": "live", "model": out["model"], "temperature": temperature,
                "seed": seed, "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "prompt": messages[-1]["content"][-400:], "answer": out["answer"], "top": out["top"],
                "usage": out["usage"]}
    return {"lab": lab, "case": case, "source": "stand-in", "model": "scripted stand-in (not a model)",
            "temperature": temperature, "seed": seed, "logged_at": STAMP,
            "prompt": messages[-1]["content"][-400:], "answer": answer, "top": top or [], "usage": {}}


def write(lab, recs):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{lab}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote data/runs/{lab}.jsonl: {len(recs)} runs ({'live' if LIVE else 'stand-in'})")


def main():
    recs = []
    for case, (sentence, top) in NEXT.items():
        recs.append(record("d2_4", case, U.next_token_messages(sentence), top[0][0].strip(),
                           [{"token": t, "p": p} for t, p in top], max_tokens=200, top_logprobs=5))
    write("d2_4", recs)

    recs, logits = [], np.array([l for _, l in ANSWERS])
    for t in TEMPERATURES:
        for seed in range(20):
            if t == 0:
                k = int(logits.argmax())
            else:
                p = np.exp(logits / t)
                k = int(np.random.default_rng(1000 * int(t * 10) + seed).choice(len(p), p=p / p.sum()))
            recs.append(record("d3_1", f"repeat-fault/t{t}/s{seed}", U.repeat_fault_messages(), ANSWERS[k][0],
                               temperature=t, seed=seed))
    write("d3_1", recs)

    recs, needles = [], U.js("warranty/needles")
    for length, lines in (("short", 40), ("long", 420)):
        for j, pos in enumerate(POSITIONS):
            trial = 0
            for rep in (0, 1):
                for n in needles:
                    fact = n["fact"].format(k=rep + 1)
                    hit = length == "short" or trial < HITS_LONG[j]
                    answer = f"{n['key']}." if hit else "Not stated."
                    doc = U.long_document(fact, pos / 100, lines)
                    recs.append(record("d3_2", f"recall/{length}/{n['id']}/p{pos}/r{rep}",
                                       U.recall_messages(doc, n["question"]), answer, seed=rep))
                    trial += 1
    write("d3_2", recs)

    recs, qs = [], {q["id"]: q for q in U.js("warranty/questions")}
    for mode, table in (("without", WITHOUT), ("with", WITH)):
        for qid, answer in table.items():
            recs.append(record("d3_3", f"ground/{mode}/{qid}", U.ground_messages(qs[qid]["question"], mode == "with"),
                               answer, seed=0))
    for case, (question, answer) in LEADING.items():
        recs.append(record("d3_3", case, U.ground_messages(question, True), answer, seed=0))
    write("d3_3", recs)


if __name__ == "__main__":
    main()
