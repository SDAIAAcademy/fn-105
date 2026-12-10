# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 2.2 · Three planted leaks
#
# Day 2 · Session 2 (Finding leakage) · 25 min.
#
# A contractor hands Rukn Care a pipeline that predicts second visits with an AUC of 0.98. Yesterday's honest
# models reached about 0.78. Three leaks are planted in the export and in the pipeline: a target leak, a
# duplicate leak and a temporal leak. You find each one, fix it, and write down the score before and after.
#
# **AI policy: AI-off.** No assistant in this lab. Finding a leak is reading columns and asking "when was this
# known?", and that habit is what the lab trains.
#
# **Reference state.** `data/tickets_export.csv`, the export the contractor used, and the pipeline in the first
# code cell. Nothing from an earlier lab.
#
# **Tasks**
# - [ ] 1 · Run the pipeline as received and write down its score (3')
# - [ ] 2 · Leak 1: a column recorded after the outcome (6')
# - [ ] 3 · Leak 2: the same ticket on both sides of the split (6')
# - [ ] 4 · Leak 3: the future in a feature and in the split (7')
# - [ ] 5 · The leakage note: each leak and its effect (3')
# - [ ] ✱ Stretch · Rank the features of the leaky model by importance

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
    while not Path("rukn.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import rukn as U
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

export = U.csv("tickets_export")
print(f"{len(export):,} rows")
print(export.head(3).T)

# %% [markdown]
# **The data dictionary that came with the export**
#
# | Column | Recorded | Meaning |
# |---|---|---|
# | `opened`, `region`, `appliance`, `fault`, `age_months`, `under_warranty`, `prior_visits`, `distance_km` | when the ticket is opened | as in `tickets.csv` |
# | `technician_id`, `tech_experience_years`, `parts_in_stock` | at dispatch | as in `tickets.csv` |
# | `repair_minutes` | when the first visit ends | duration of the first visit |
# | `parts_ordered_after_visit` | when the first visit ends | 1 if the technician ordered a part on leaving |
# | `tech_repeat_rate` | computed for the export | the technician's second-visit rate in the 45 days before and after the ticket |
# | `export_batch` | at export | 1 or 2: the export ran twice |
# | `second_visit` | when the ticket closes | the label |
#
# **The pipeline as received.** `score` fits a random forest and returns the AUC on the held-out part.
# `split="random"` holds out a random quarter of the rows; `split="time"` trains on tickets opened before
# 1 March 2026 and holds out the tickets after it.

# %%
def score(df: pd.DataFrame, extra: list[str], split: str = "random") -> float:
    X, y = U.matrix(df, extra), df.second_visit
    if split == "random":
        a, b = train_test_split(np.arange(len(df)), test_size=0.25, random_state=1, stratify=y)
    else:
        a, b = np.flatnonzero(df.opened < "2026-03-01"), np.flatnonzero(df.opened >= "2026-03-01")
    model = RandomForestClassifier(n_estimators=U.pick(200, 60), random_state=U.SEED).fit(X.iloc[a], y.iloc[a])
    return round(float(roc_auc_score(y.iloc[b], model.predict_proba(X.iloc[b])[:, 1])), 3)


# %% [markdown]
# ## 1 · The score as received (3')

# %%
AS_RECEIVED = ["parts_ordered_after_visit", "tech_repeat_rate"]
log = {"as received": score(export, AS_RECEIVED)}
print("AUC as received:", log["as received"])
U.check(log["as received"] > 0.95, "the pipeline as received scores above 0.95")

# %% [markdown]
# An AUC of 0.98 on a problem where a careful model reaches 0.78 is not good news. It is a reason to look.
#
# ## 2 · Leak 1: a column recorded after the outcome (6')
#
# The model must decide **at dispatch**. Read the data dictionary: which feature of the pipeline is recorded
# later than that, and is almost the label itself? Check your suspicion with a `groupby`.
#
# ✏️ **Exercise** · Write `target_leak()`: return the name of the column, and the share of second visits when
# that column is 1 and when it is 0.

# %%
def target_leak() -> dict:
    # BEGIN SOLUTION
    column = "parts_ordered_after_visit"
    share = export.groupby(column).second_visit.mean()
    return {"column": column, "share_if_1": float(share[1]), "share_if_0": float(share[0])}
    # END SOLUTION


# %%
try:
    leak1 = target_leak()
except NotImplementedError:
    leak1 = U.reference("d2_2_leak1")
U.keep("d2_2_leak1", leak1)
print(leak1)
U.check(leak1["column"] == "parts_ordered_after_visit" and leak1["share_if_1"] > 0.8,
        "a part ordered on leaving almost always means a second visit: the column is recorded after the outcome is known")
features = [c for c in AS_RECEIVED if c != leak1["column"]]
log["without the post-outcome column"] = score(export, features)
print("AUC without it:", log["without the post-outcome column"])

# %% [markdown]
# That was a **target leak**: a feature that exists only because the outcome already happened. The model will
# never have it at dispatch.
#
# ## 3 · Leak 2: the same ticket on both sides of the split (6')
#
# The export ran twice (`export_batch`). Look for tickets that appear more than once. With a random split, a
# copy in the training part gives away the label of its twin in the held-out part.
#
# ✏️ **Exercise** · Write `repeated(df)`: the number of `ticket_id` values that appear more than once. Then write
# `dedupe(df)`: one row per `ticket_id`.

# %%
def repeated(df: pd.DataFrame) -> int:
    # BEGIN SOLUTION
    return int((df.ticket_id.value_counts() > 1).sum())
    # END SOLUTION


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    return df.drop_duplicates(subset="ticket_id").reset_index(drop=True)
    # END SOLUTION


# %%
try:
    n_repeated = repeated(export)
    clean = dedupe(export)
except NotImplementedError:
    n_repeated = U.reference("d2_2_repeated")
    clean = export.drop_duplicates(subset="ticket_id").reset_index(drop=True)
U.keep("d2_2_repeated", n_repeated)
print(f"{n_repeated:,} tickets appear twice; {len(clean):,} rows after removing the copies")
U.check(len(clean) == 5000 and n_repeated == len(export) - 5000, "5,000 tickets remain, one row each")
log["without duplicates"] = score(clean, features)
print("AUC without duplicates:", log["without duplicates"])

# %% [markdown]
# That was a **duplicate leak**. Nothing was wrong with any single row; the split was wrong, because two rows
# of one ticket are not two independent examples.
#
# ## 4 · Leak 3: the future (7')
#
# Two things still use the future.
#
# - `tech_repeat_rate` counts the technician's second visits in the 45 days **after** the ticket as well as
#   before it, and it counts the ticket's own label.
# - The split is random, so the model trains on tickets from June 2026 and is tested on tickets from 2025. In
#   use it will always predict tickets that are later than anything it has seen.
#
# `U.prior_rate(df)` computes the technician's rate from **earlier** tickets only.
#
# ✏️ **Exercise** · Write `honest(df)`: a copy of `df` with a new column `tech_prior_rate` from `U.prior_rate`.
# Then score it with the feature list `["tech_prior_rate"]` and `split="time"`.

# %%
def honest(df: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    out = df.copy()
    out["tech_prior_rate"] = U.prior_rate(out)
    return out
    # END SOLUTION


# %%
try:
    fixed = honest(clean)
except NotImplementedError:
    fixed = clean.copy()
    fixed["tech_prior_rate"] = U.prior_rate(fixed)
log["time split, leaky rate kept"] = score(clean, features, split="time")
log["time split, rate from earlier tickets only"] = score(fixed, ["tech_prior_rate"], split="time")
print("AUC with a time split, the leaky rate kept: ", log["time split, leaky rate kept"])
print("AUC with a time split and an honest rate:   ", log["time split, rate from earlier tickets only"])
U.check(log["time split, rate from earlier tickets only"] < log["without duplicates"],
        "the honest score is below every leaky one")

# %% [markdown]
# That was a **temporal leak**: information from after the moment of prediction, in a feature and in the way the
# data were split. The last number is the first one in this lab that Rukn Care can expect to see in use.
#
# ## 5 · The leakage note (3')
#
# ✏️ **Exercise** · Write `leakage_note()`: a DataFrame with one row per leak and the columns `kind`, `where`,
# `auc_before`, `auc_after`.

# %%
def leakage_note() -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = [
        ("target", "parts_ordered_after_visit is recorded after the first visit", log["as received"],
         log["without the post-outcome column"]),
        ("duplicate", "tickets exported twice sit on both sides of a random split",
         log["without the post-outcome column"], log["without duplicates"]),
        ("temporal", "tech_repeat_rate uses later tickets and the label; the split is random in time",
         log["without duplicates"], log["time split, rate from earlier tickets only"]),
    ]
    return pd.DataFrame(rows, columns=["kind", "where", "auc_before", "auc_after"])
    # END SOLUTION


# %%
try:
    note = leakage_note()
except NotImplementedError:
    note = U.reference("d2_2_note")
U.keep("d2_2_note", note)
U.keep("d2_2_log", log)
print(note.to_string(index=False))
U.check(list(note.kind) == ["target", "duplicate", "temporal"] and (note.auc_after < note.auc_before).all(),
        "three leaks, each fix lowers the score")
U.save("D2_2_leakage_note.md", "# Leakage note, Lab 2.2\n\n" + note.to_markdown(index=False) + "\n\nEvery step: "
       + "; ".join(f"{k} {v}" for k, v in log.items()) + ".\n")

# %% [markdown]
# ## ✱ Stretch · Would the importances have told you?
#
# Fit the forest as received and print `pd.Series(model.feature_importances_, X.columns).sort_values().tail(5)`.
# One feature dominating all others is a common sign of a target leak. Which of the three leaks would this plot
# **not** have shown?

# %% [markdown]
# ## Checkpoint
#
# 1. `repair_minutes` is in the export but not in the pipeline. May it be added as a feature? <details><summary>
#    Answer</summary>No. It is recorded when the first visit ends, after the moment of prediction, and long
#    visits go with second visits. It would be another target leak.</details>
# 2. Why did removing duplicates lower the score although no row was wrong? <details><summary>Answer</summary>
#    The forest memorises its training rows. A copy in the training part hands it the label of the twin in the
#    held-out part.</details>
# 3. Which of the scores in the log would you put in a report? <details><summary>Answer</summary>Only the last:
#    features known at dispatch, one row per ticket, trained on the past and scored on later tickets.</details>
#
# **Carry forward.** `artifacts/D2_2_leakage_note.md` is the leakage note of outcome 3. Lab 2.3 starts from
# supplied predictions on the tickets opened after 1 March 2026.
