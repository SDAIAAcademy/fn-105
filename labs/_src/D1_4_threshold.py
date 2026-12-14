# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 1.4 · A threshold from the cost table
#
# Day 1 · Session 4 (Thresholds and the cost of errors) · 25 min.
#
# The second-visit model of the after-sales service of a home-appliance retailer (the case organisation) gives each
# ticket a probability. Dispatch needs a decision: prepare the visit (a senior technician and the likely parts) or
# not. You count the two kinds of error at several thresholds, price them with the service's cost table and choose
# the threshold that costs least.
#
# **AI policy: AI-tutor.** An assistant may explain a term; the table and the choice are yours.
#
# **Reference state.** `data/val_predictions.csv` (the second-visit model's probabilities for the 1,000 validation
# tickets) and `data/cost_table.json`. Nothing from an earlier lab.
#
# **Tasks**
# - [ ] 1 · The confusion matrix at threshold 0.5 (5')
# - [ ] 2 · Precision and recall at 0.5 (5')
# - [ ] 3 · The threshold table: precision, recall and cost from 0.10 to 0.50 (8')
# - [ ] 4 · Choose the threshold; compare with flagging nothing and everything (4')
# - [ ] 5 · A three-line note for the dispatch lead (3')
# - [ ] ✱ Stretch · Halve the cost of a miss and choose again

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/fn-105.git"
    if not Path("/content/fn-105").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/fn-105"], check=True)
    os.chdir("/content/fn-105/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("appliances.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import appliances as U

pred = U.csv("val_predictions")
cost = U.js("cost_table")
y, p = pred.second_visit, pred.p_second_visit
print(pred.head())
print({k: cost[k] for k in ("currency", "prepared_visit", "missed_second_visit")})

# %% [markdown]
# ## 1 · The confusion matrix at 0.5 (5')
#
# A ticket is **flagged** when its probability is at or above the threshold. Four things can happen:
#
# | | needed a second visit | did not |
# |---|---|---|
# | **flagged** | true positive (TP) | false positive (FP), a false alarm |
# | **not flagged** | false negative (FN), a miss | true negative (TN) |
#
# ✏️ **Exercise** · Write `confusion_at(threshold)`: a dict with the counts `TP`, `FP`, `FN`, `TN`.

# %%
def confusion_at(threshold: float) -> dict:
    # BEGIN SOLUTION
    flagged = p >= threshold
    return {"TP": int((flagged & (y == 1)).sum()), "FP": int((flagged & (y == 0)).sum()),
            "FN": int((~flagged & (y == 1)).sum()), "TN": int((~flagged & (y == 0)).sum())}
    # END SOLUTION


# %%
try:
    c50 = confusion_at(0.5)
except NotImplementedError:
    c50 = U.reference("d1_4_c50")
U.keep("d1_4_c50", c50)
print(c50, "· accuracy", (c50["TP"] + c50["TN"]) / len(pred))
U.check(c50 == U.confusion(y, p >= 0.5) and sum(c50.values()) == len(pred), "the four counts add up to 1,000")

# %% [markdown]
# 🔍 **Look at** the misses. At 0.5 the accuracy is fine and most second visits are missed.
#
# ## 2 · Precision and recall (5')
#
# - **Precision**: of the flagged tickets, the share that needed a second visit. `TP / (TP + FP)`
# - **Recall**: of the tickets that needed a second visit, the share that was flagged. `TP / (TP + FN)`
#
# ✏️ **Exercise** · Write `precision_recall(c)` for a dict of counts.

# %%
def precision_recall(c: dict) -> tuple[float, float]:
    # BEGIN SOLUTION
    return c["TP"] / max(1, c["TP"] + c["FP"]), c["TP"] / max(1, c["TP"] + c["FN"])
    # END SOLUTION


# %%
try:
    pr50 = precision_recall(c50)
except NotImplementedError:
    pr50 = U.reference("d1_4_pr50")
U.keep("d1_4_pr50", list(pr50))
print(f"at 0.5: precision {pr50[0]:.0%}, recall {pr50[1]:.0%}")
U.check(pr50[0] > 0.7 and pr50[1] < 0.35, "at 0.5 the flags are mostly right and most second visits are missed")

# %% [markdown]
# ## 3 · The threshold table (8')
#
# The cost table of the dispatch lead: every flagged ticket is prepared, SAR 70 each, needed or
# not; every missed second visit costs SAR 340.
#
# `cost = 70 × (TP + FP) + 340 × FN`
#
# ✏️ **Exercise** · Write `threshold_table(thresholds)`: one row per threshold with `flagged`, `TP`, `FP`, `FN`,
# `precision`, `recall` and `cost`.

# %%
def threshold_table(thresholds) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = []
    for t in thresholds:
        c = confusion_at(t)
        prec, rec = precision_recall(c)
        rows.append({"threshold": t, "flagged": c["TP"] + c["FP"], "TP": c["TP"], "FP": c["FP"], "FN": c["FN"],
                     "precision": prec, "recall": rec,
                     "cost": cost["prepared_visit"] * (c["TP"] + c["FP"]) + cost["missed_second_visit"] * c["FN"]})
    return pd.DataFrame(rows).set_index("threshold")
    # END SOLUTION


# %%
thresholds = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
try:
    table = threshold_table(thresholds)
except NotImplementedError:
    table = U.reference("d1_4_table")
    table.index.name = "threshold"
U.keep("d1_4_table", table)
print(table.round(2).to_string())
U.check(table.recall.is_monotonic_decreasing, "recall falls as the threshold rises")

# %% [markdown]
# ## 4 · Choose (4')
#
# ✏️ **Exercise** · Write `choose(table)`: the threshold with the lowest cost.

# %%
def choose(table: pd.DataFrame) -> float:
    # BEGIN SOLUTION
    return float(table.cost.idxmin())
    # END SOLUTION


# %%
try:
    chosen = choose(table)
except NotImplementedError:
    chosen = U.reference("d1_4_chosen")
U.keep("d1_4_chosen", chosen)
flag_none = cost["missed_second_visit"] * int(y.sum())
flag_all = cost["prepared_visit"] * len(pred)
best_cost = int(table.cost[chosen])
U.keep("d1_4_costs", {"none": flag_none, "all": flag_all, "chosen": best_cost})
print(f"flag nothing:    SAR {flag_none:,} per 1,000 tickets")
print(f"flag everything: SAR {flag_all:,}")
print(f"threshold {chosen}: SAR {best_cost:,}  (expected cost per ticket SAR {best_cost / len(pred):.2f})")
U.check(best_cost < min(flag_none, flag_all) and chosen < 0.5, "the chosen threshold beats both simple policies and is below 0.5")

# %% [markdown]
# A miss costs almost five times a false alarm, so the cheapest threshold is far below 0.5: it accepts many
# false alarms to avoid misses. The number 0.5 has no special standing.
#
# ## 5 · A note for the dispatch lead (3')
#
# ✏️ **Exercise** · Fill `note()`: the chosen threshold, what it costs per 1,000 tickets, and what dispatch will
# notice (how many tickets are flagged, how many of those flags are false alarms).

# %%
def note() -> str:
    # BEGIN SOLUTION
    r = table.loc[chosen]
    return (f"Flag a ticket when the second-visit model's probability is {chosen} or more. On 1,000 validation "
            f"tickets that costs SAR {best_cost:,}, against SAR {flag_all:,} for preparing every visit and "
            f"SAR {flag_none:,} for preparing none. Dispatch will see {int(r.flagged)} flagged tickets in 1,000; "
            f"{int(r.FP)} of them are false alarms and {int(r.FN)} second visits are still missed.")
    # END SOLUTION


# %%
try:
    text = note()
except NotImplementedError:
    text = U.reference("d1_4_note")
U.keep("d1_4_note", text)
print(text)
U.check(str(chosen) in text and "SAR" in text, "the note names the threshold and its cost")
U.save("D1_4_threshold.md", "# Threshold table (1,000 validation tickets)\n\n" + table.round(3).to_markdown()
       + "\n\n" + text + "\n")

# %% [markdown]
# ## ✱ Stretch · A cheaper miss
#
# Finance says a missed second visit costs SAR 170, not 340. Rebuild the table with the new cost and choose
# again. The model has not changed. What did?

# %% [markdown]
# ## Checkpoint
#
# 1. Raising the threshold from 0.2 to 0.4 does what to precision and to recall? <details><summary>Answer
#    </summary>Precision rises (fewer, surer flags) and recall falls (more second visits missed).</details>
# 2. Who decides the threshold: the analyst or the service? <details><summary>Answer</summary>The service owns
#    the costs; the analyst computes which threshold those costs imply. A threshold without a stated cost is an
#    opinion.</details>
# 3. The chosen threshold was picked on validation tickets. Where should its cost be reported from?
#    <details><summary>Answer</summary>From tickets that took no part in the choice: the test set, once.</details>
#
# **Carry forward.** `artifacts/D1_4_threshold.md` is the threshold table of outcome 4. Lab 2.3 uses the
# threshold chosen here (0.20 in the reference run) on later tickets.
