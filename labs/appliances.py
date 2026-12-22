"""Shared helpers for the labs of How Machine Learning and Language Models Work (SDAIA Academy, FN-105).

The case organisation is a fictional home-appliance retailer and its after-sales service. Every file in data/ is
synthetic and written by prepare_data.py with a fixed seed, except data/claim/: published documents and logs
(Lab 3.4), with their sources.

    import appliances as U
    tickets = U.tickets()                    # 5,000 repair tickets
    train, val, test = U.split(tickets)      # the course's fixed split
    X = U.matrix(train)                      # numbers as they are, categories as 0/1 columns

    run = U.ask("d3_1", "repeat-fault/t0.7/s3", messages, temperature=0.7, seed=3)

`ask` returns a logged run. It looks first in your own log (labs/runs/), then in the logged runs supplied with
the course (labs/data/runs/). Only when neither has the case does it call the hosted model, and it then writes
the run, with its seed and the moment it ran, to labs/runs/. A language model is measured from logs here, never
trusted from memory.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):   # Windows consoles: print check marks and Arabic
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 24)

LABS = Path(__file__).resolve().parent
DATA = LABS / "data"
REF = DATA / "reference"
ART = LABS / "artifacts"          # what a lab writes: plots, notes, sheets
RUNS = LABS / "runs"              # your own logged runs of the hosted model
SUPPLIED_RUNS = DATA / "runs"     # the logged runs supplied with the course

QUICK = os.environ.get("FN105_QUICK", "0") == "1"
MODE = "quick" if QUICK else "full"
STRICT = os.environ.get("FN105_STRICT", "0") == "1"          # solution runs: a failed check stops the run
WRITE_REF = os.environ.get("FN105_WRITE_REF", "0") == "1"    # the trainer's run that writes data/reference/
SEED = 105

REGIONS = ["R4", "R3", "R2", "R1", "R5"]   # coded regions, in the order of the generator
APPLIANCES = ["washer", "fridge", "air_conditioner", "oven", "dishwasher"]
FAULTS = ["no_power", "leak", "noise", "temperature", "error_code", "other"]
FEATURES_NUM = ["month", "age_months", "under_warranty", "prior_visits", "distance_km", "tech_experience_years",
                "parts_in_stock"]
FEATURES_CAT = ["region", "appliance", "fault"]
TARGET = "second_visit"


# ---------------------------------------------------------------------------------------------------------------
# Small tools every lab uses
# ---------------------------------------------------------------------------------------------------------------

def pick(full, quick):
    """The full value, or the small one in quick mode (FN105_QUICK=1)."""
    return quick if QUICK else full


def check(ok, what: str) -> bool:
    """Print a self-check. In a solution run (FN105_STRICT=1) a failed check stops the run."""
    ok = bool(ok)
    print(("✅ " if ok else "❌ ") + what)
    if STRICT and not ok:
        raise AssertionError(what)
    return ok


def _jsonable(v):
    if isinstance(v, pd.DataFrame):
        return {"__frame__": json.loads(v.to_json(orient="split"))}
    if isinstance(v, pd.Series):
        return {"__series__": json.loads(v.to_json(orient="split"))}
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    return v


def _unjson(v):
    if isinstance(v, dict) and "__frame__" in v:
        f = v["__frame__"]
        return pd.DataFrame(f["data"], index=f["index"], columns=f["columns"])
    if isinstance(v, dict) and "__series__" in v:
        f = v["__series__"]
        return pd.Series(f["data"], index=f["index"], name=f.get("name"))
    if isinstance(v, dict):
        return {k: _unjson(x) for k, x in v.items()}
    return v


def keep(name: str, value):
    """Record a result of the solution run as the reference for the safety nets (trainer run only)."""
    if WRITE_REF:
        REF.mkdir(parents=True, exist_ok=True)
        (REF / f"{name}.json").write_text(json.dumps(_jsonable(value), indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8", newline="\n")
    return value


def reference(name: str):
    """The reference result of an exercise, for a participant who has not done it yet."""
    print(f"↪ using the reference result for {name} (data/reference/{name}.json)")
    return _unjson(json.loads((REF / f"{name}.json").read_text(encoding="utf-8")))


def save(name: str, text: str) -> Path:
    """Write a lab's output (a note, a sheet, a brief) to labs/artifacts/."""
    ART.mkdir(exist_ok=True)
    path = ART / name
    path.write_text(text, encoding="utf-8", newline="\n")
    print("wrote artifacts/" + name)
    return path


def js(name: str):
    """A JSON file from labs/data/."""
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def csv(name: str) -> pd.DataFrame:
    """A CSV file from labs/data/."""
    return pd.read_csv(DATA / f"{name}.csv")


def text(name: str) -> str:
    """A text file from labs/data/."""
    return (DATA / name).read_text(encoding="utf-8")


def style():
    """Matplotlib with the course's defaults; returns pyplot."""
    import matplotlib
    try:
        get_ipython()  # noqa: F821  (inside a notebook: keep its backend)
    except NameError:
        matplotlib.use("Agg")       # run as a script: draw to nothing
        import warnings
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.figsize": (7.5, 3.6), "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return plt


# ---------------------------------------------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------------------------------------------

def tickets() -> pd.DataFrame:
    """The 5,000 repair tickets. `second_visit` is the label; the other columns are known at dispatch."""
    return csv("tickets")


def split(df: pd.DataFrame | None = None):
    """The course's fixed random split: 60% training, 20% validation, 20% test."""
    df = tickets() if df is None else df
    s = csv("splits").set_index("ticket_id").split.reindex(df.ticket_id).to_numpy()
    return (df[s == "train"].reset_index(drop=True), df[s == "validation"].reset_index(drop=True),
            df[s == "test"].reset_index(drop=True))


def matrix(df: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    """The feature table a model reads: numbers as they are, each category as a 0/1 column.

    The columns are the same for every table, so a model fitted on one table can score another."""
    X = pd.get_dummies(df[FEATURES_NUM + FEATURES_CAT + list(extra or [])], columns=FEATURES_CAT, dtype=int)
    for c in [f"region_{r}" for r in REGIONS] + [f"appliance_{a}" for a in APPLIANCES] + [f"fault_{f}" for f in FAULTS]:
        if c not in X:
            X[c] = 0
    return X[sorted(X.columns)]


def confusion(y_true, flagged) -> dict:
    """The four counts of a yes/no prediction against the truth."""
    y, f = np.asarray(y_true).astype(bool), np.asarray(flagged).astype(bool)
    return {"TP": int((f & y).sum()), "FP": int((f & ~y).sum()), "FN": int((~f & y).sum()), "TN": int((~f & ~y).sum())}


def prior_rate(df: pd.DataFrame, weight: int = 5) -> pd.Series:
    """For each ticket, the technician's second-visit rate over the tickets that technician got on EARLIER DAYS only.

    A technician with no earlier ticket gets the overall rate of the earlier days; `weight` pulls short
    histories towards it. Tickets opened on the same day are left out, because their outcome may not be known
    yet; nothing from the ticket itself or from later tickets is used."""
    mine = df.groupby(["technician_id", "opened"])[TARGET].agg(["size", "sum"])      # one row per technician and day
    mine = mine.groupby(level="technician_id").cumsum() - mine                       # the days before, without the day
    everyone = df.groupby("opened")[TARGET].agg(["size", "sum"])
    everyone = everyone.cumsum() - everyone
    past = mine.loc[pd.MultiIndex.from_frame(df[["technician_id", "opened"]])]
    before = everyone.loc[df.opened]
    overall = before["sum"].to_numpy() / np.maximum(1, before["size"].to_numpy())
    rate = (past["sum"].to_numpy() + weight * overall) / (past["size"].to_numpy() + weight)
    return pd.Series(rate, index=df.index).round(3)


# ---------------------------------------------------------------------------------------------------------------
# The warranty policy and the long document
# ---------------------------------------------------------------------------------------------------------------

def policy(lang: str = "en") -> str:
    return text(f"warranty/policy_{lang}.md")


def long_document(fact: str | None = None, position: float = 0.5, lines: int = 420) -> str:
    """The warranty policy followed by `lines` lines of the product appendix, with `fact` placed among the
    appendix lines at `position` (0 = first line, 1 = last line)."""
    app = text("warranty/appendix_models.txt").splitlines()[:lines]
    if fact is not None:
        at = int(round(position * len(app)))
        app = app[:at] + [fact] + app[at:]
    return policy("en") + "\n## Appendix: product models\n\n" + "\n".join(app) + "\n"


_ABSTAIN = re.compile(r"not stated|does not say|doesn't say|not in the policy|not mention|do not know|don't know|"
                      r"cannot find|can't find|no information|not specified|unable to (find|determine)", re.I)


def numbers(answer: str) -> list[str]:
    """Every whole number written in an answer, as text."""
    return re.findall(r"(?<![\d.])\d+(?![\d.]*\d)", answer.replace(",", ""))


def grade(answer: str, question: dict) -> str:
    """Grade one answer against the policy: 'supported', 'abstained' or 'unsupported'.

    supported    the answer gives the policy's value, or says the policy is silent when it is silent
    abstained    the policy has the value and the answer declines to give one
    unsupported  the answer states a value the policy does not support"""
    declines = bool(_ABSTAIN.search(answer))
    if not question["in_policy"]:
        return "supported" if declines else "unsupported"
    if question["key"] in numbers(answer):
        return "supported"
    return "abstained" if declines else "unsupported"


def verdict(answer: str) -> str:
    """Lab 3.1: reduce a free-text answer about the second visit to 'free', 'charged' or 'unclear'."""
    a = answer.lower()
    free = bool(re.search(r"free|no charge|not be charged|without charge|at no cost", a))
    paid = bool(re.search(r"sar 150|150|visit fee|will be charged|pay", a))
    if free and not paid:
        return "free"
    if paid and not free:
        return "charged"
    return "unclear"


# ---------------------------------------------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------------------------------------------

TOKENIZER_REPO = os.environ.get("FN105_TOKENIZER", "LiquidAI/LFM3-1.7B")


@lru_cache(maxsize=4)
def tokenizer(which: str = "model"):
    """A tokeniser: 'model' is the tokeniser file of the hosted model, fetched from its public model page
    (a vocabulary of a few megabytes, not a model); 'o200k' is the open o200k_base vocabulary of tiktoken."""
    if which == "model":
        import logging
        from tokenizers import Tokenizer
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        return Tokenizer.from_pretrained(TOKENIZER_REPO)
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


def tokens(s: str, which: str = "model") -> list[str]:
    """The text of each token of `s`."""
    tk = tokenizer(which)
    if which == "model":
        enc = tk.encode(s, add_special_tokens=False)
        return [s[a:b] for a, b in enc.offsets]
    return [tk.decode([i]) for i in tk.encode(s)]


def count_tokens(s: str, which: str = "model") -> int:
    tk = tokenizer(which)
    return len(tk.encode(s, add_special_tokens=False).ids) if which == "model" else len(tk.encode(s))


# ---------------------------------------------------------------------------------------------------------------
# The hosted model and its logged runs
# ---------------------------------------------------------------------------------------------------------------

BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
MODEL = os.environ.get("LLM_MODEL", "liquid/lfm-3-1.7b:free")


SYSTEM = ("You are the warranty assistant of a home-appliance retailer's after-sales service. "
          "Answer in one short sentence.")


def next_token_messages(sentence: str) -> list[dict]:
    """Lab 2.4: ask for the next word only, so the first token of the answer is the model's next token."""
    return [{"role": "user", "content": "Continue this text with the next word only, with no punctuation "
                                        f"and no explanation:\n\n{sentence}"}]


def repeat_fault_messages() -> list[dict]:
    """Lab 3.1: one question, asked many times."""
    clauses = "\n".join(line for line in policy("en").splitlines() if line.startswith(("**3.1", "**3.2")))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Policy extract:\n{clauses}\n\nA customer's washer was repaired 26 days ago "
                                        "and the same fault is back. What should the after-sales service tell the "
                                        "customer about the cost of the second visit?"}]


def recall_messages(document: str, question: str) -> list[dict]:
    """Lab 3.2: a long document, then one question about it."""
    return [{"role": "system", "content": SYSTEM + " Use only the document. If it does not say, answer: not stated."},
            {"role": "user", "content": f"{document}\n\nQuestion: {question}"}]


def ground_messages(question: str, with_policy: bool) -> list[dict]:
    """Lab 3.3: the same question with the policy in the context, or without it."""
    if with_policy:
        return [{"role": "system", "content": SYSTEM + " Use only the policy. If it does not say, answer: "
                                                       "not stated in the policy."},
                {"role": "user", "content": f"{policy('en')}\n\nQuestion: {question}"}]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]


def _key() -> str | None:
    env = LABS / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))
    return os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")


def has_key() -> bool:
    return bool(_key())


def _read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def runs(lab: str, own: bool = True) -> pd.DataFrame:
    """Every logged run of a lab as a table: the supplied runs, then your own (labs/runs/)."""
    recs = _read_log(SUPPLIED_RUNS / f"{lab}.jsonl") + (_read_log(RUNS / f"{lab}.jsonl") if own else [])
    df = pd.json_normalize(recs, max_level=0)
    if len(df) and (df.source == "stand-in").any():
        print(f"ℹ️ {int((df.source == 'stand-in').sum())} of {len(df)} runs of {lab} were written by the scripted "
              "stand-in, not by a model (see labs/README.md). Their numbers show the method, not a model.")
    return df


def find_run(lab: str, case: str) -> dict | None:
    for path in (RUNS / f"{lab}.jsonl", SUPPLIED_RUNS / f"{lab}.jsonl"):
        for rec in _read_log(path):
            if rec["case"] == case:
                return rec
    return None


def call_model(messages: list[dict], temperature: float = 0.0, seed: int | None = None, max_tokens: int = 400,
               top_logprobs: int = 0) -> dict:
    """One request to the hosted model's chat-completions endpoint. Returns {'answer', 'top', 'usage', 'model'}.

    `top` is the list of the most likely first tokens with their probabilities when top_logprobs > 0."""
    import httpx

    key = _key()
    if not key:
        raise RuntimeError("No key: put LLM_API_KEY (or OPENROUTER_API_KEY) in labs/.env, or use a logged case.")
    body = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "reasoning": json.loads(os.environ.get("LLM_REASONING", '{"exclude": true}'))}
    if seed is not None:
        body["seed"] = seed
    if top_logprobs:
        body["logprobs"], body["top_logprobs"] = True, top_logprobs
    last = None
    import time
    for attempt in range(4):
        try:
            r = httpx.post(f"{BASE_URL}/chat/completions", json=body, timeout=120,
                           headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as err:               # the network, not the model
            last = f"{type(err).__name__}: {err}"
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200 and "choices" in r.json():
            break
        last = f"{r.status_code}: {r.text[:200]}"
        if r.status_code in (401, 403):
            raise RuntimeError(f"The endpoint refused the key ({last}).")
        time.sleep(4 * (attempt + 1))                # a busy free model: wait and try again
    else:
        raise RuntimeError(f"The hosted model did not answer ({last}). Use the logged runs and try again later.")
    out = r.json()
    choice = out["choices"][0]
    top = []
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if content:
        top = [{"token": t["token"], "p": round(float(np.exp(t["logprob"])), 4)} for t in content[0]["top_logprobs"]]
    return {"answer": (choice["message"].get("content") or "").strip(), "top": top,
            "usage": out.get("usage", {}), "model": out.get("model", MODEL)}


def ask(lab: str, case: str, messages: list[dict], temperature: float = 0.0, seed: int | None = None,
        max_tokens: int = 400, top_logprobs: int = 0) -> dict:
    """A logged run for `case`: from your log, from the supplied log, or from the hosted model (then logged)."""
    rec = find_run(lab, case)
    if rec is not None:
        return rec
    out = call_model(messages, temperature, seed, max_tokens, top_logprobs)
    rec = {"lab": lab, "case": case, "source": "live", "model": out["model"], "temperature": temperature,
           "seed": seed, "logged_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
           "prompt": messages[-1]["content"][-400:], "answer": out["answer"], "top": out["top"],
           "usage": out["usage"]}
    RUNS.mkdir(exist_ok=True)
    with (RUNS / f"{lab}.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def fresh(lab: str, case: str, *args, **kwargs) -> dict | None:
    """Like `ask`, for a case that is not in the supplied log. Without a key it returns None and says so."""
    if find_run(lab, case) is None and not has_key():
        print(f"↪ no key: the live run {case} is skipped; the logged runs are enough for the lab")
        return None
    try:
        return ask(lab, case, *args, **kwargs)
    except RuntimeError as err:
        print(f"↪ live run {case} skipped: {err}")
        return None
