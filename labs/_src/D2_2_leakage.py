# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 2.2 · Leakage, shown once
#
# Day 2 · Session 2 (How leakage inflates a score) · 25 min.
#
# A contractor hands the after-sales service of a home-appliance retailer (the case organisation) a pipeline that
# predicts second visits with an AUC of 0.98. This morning's honest models reached about 0.79. The export and the
# pipeline carry three kinds of leakage. This lab **shows** each kind once: the fix is already written, you name the
# kind and run it. Then you do the part that prevents leakage in the first place: you mark which columns exist at
# the moment the model must decide.
#
# **AI policy: AI-off.** No assistant in this lab. Marking a column is asking "when was this known?", and that
# habit is what the lab trains.
#
# **Reference state.** `data/tickets_export.csv`, the export the contractor used, and the pipeline in the first
# code cell. Nothing from an earlier lab.
#
# **Tasks**
# - [ ] 1 · Run the contractor's pipeline and write down its score (3')
# - [ ] 2 · Three fixes, one kind of leak each: name the kind, then run (8')
# - [ ] 3 · Known at dispatch? Mark ten columns of a data dictionary (8')
# - [ ] 4 · The score ladder and two sentences for the head of service (6')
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
    while not Path("appliances.py").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
import appliances as U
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
# An AUC of 0.98 on a problem where a careful model reaches 0.79 is not good news. It is a reason to look.
#
# ## 2 · Three fixes, one kind of leak each (8')
#
# The three fixes below are already written. Read each description, **write down how far you expect the score
# to fall**, then run the cell. There are three kinds of leakage:
#
# - **target**: a feature that exists only because the outcome already happened;
# - **duplicate**: the same example on both sides of the split;
# - **temporal**: information from after the moment of prediction, in a feature or in the split.
#
# ✏️ **Exercise** · Write `name_the_kinds()`: return, for fix `A`, `B` and `C`, the kind of leak it removes.
#
# - **Fix A.** Drop `parts_ordered_after_visit`. The share of second visits is 88% when it is 1 and 3% when it is 0.
# - **Fix B.** Keep one row per `ticket_id`: the export ran twice and 1,489 tickets appear two times.
# - **Fix C.** Replace `tech_repeat_rate` by the technician's rate on tickets of earlier days only, and train on tickets
#   before 1 March 2026 to score the tickets after it.

# %%
def name_the_kinds() -> dict:
    # BEGIN SOLUTION
    return {"A": "target", "B": "duplicate", "C": "temporal"}
    # END SOLUTION


# %%
try:
    kinds = name_the_kinds()
except NotImplementedError:
    kinds = U.reference("d2_2_kinds")
U.keep("d2_2_kinds", kinds)
U.check(kinds == {"A": "target", "B": "duplicate", "C": "temporal"}, "each fix is matched to the kind of leak it removes")

# %% [markdown]
# **Fix A** (a column recorded when the first visit ends).

# %%
print(export.groupby("parts_ordered_after_visit").second_visit.mean().round(2))
features = [c for c in AS_RECEIVED if c != "parts_ordered_after_visit"]
log["without the post-outcome column"] = score(export, features)
print("AUC without it:", log["without the post-outcome column"])

# %% [markdown]
# **Fix B** (one row per ticket).

# %%
print(f"{int((export.ticket_id.value_counts() > 1).sum()):,} tickets appear twice")
clean = export.drop_duplicates(subset="ticket_id").reset_index(drop=True)
U.check(len(clean) == 5000, "5,000 tickets remain, one row each")
log["without duplicates"] = score(clean, features)
print("AUC without duplicates:", log["without duplicates"])

# %% [markdown]
# **Fix C** (the past predicts the future). `U.prior_rate(df)` computes the technician's rate from tickets
# of **earlier days** only: the outcome of a ticket opened the same day may not be known yet. The first
# line shows the time split alone; the second adds the honest rate.

# %%
fixed = clean.copy()
fixed["tech_prior_rate"] = U.prior_rate(fixed)
log["time split, leaky rate kept"] = score(clean, features, split="time")
log["time split, rate from earlier tickets only"] = score(fixed, ["tech_prior_rate"], split="time")
print(f"AUC with a time split, the leaky rate kept:  {log['time split, leaky rate kept']:.3f}")
print(f"AUC with a time split and an honest rate:    {log['time split, rate from earlier tickets only']:.3f}")
U.keep("d2_2_log", log)
U.check(log["time split, rate from earlier tickets only"] < log["without duplicates"],
        "the honest score is below every leaky one")

# %% [markdown]
# **Look at.** Compare each number with the guess you wrote down. Nothing in Fix B removed a wrong row: every
# duplicate is a true ticket. The split was wrong, because two rows of one ticket are not two independent
# examples. A later course, AE-201, hunts leaks like these in a pipeline you did not write; here you have seen
# what each kind does to a score.
#
# ## 3 · Known at dispatch? (8')
#
# Leakage is cheapest to stop before any model is fitted, with one question per column: **does it exist at the
# moment the model must decide?** For the after-sales service that moment is dispatch. The installation service
# proposes ten columns for its next model. Only their meaning is given; when each is recorded is for you to work
# out.
#
# ✏️ **Exercise** · Write `known_at_dispatch()`: return `True` or `False` for each of the ten columns.

# %%
CANDIDATES = {
    "appliance": "the type of appliance on the ticket",
    "prior_visits": "visits to this customer in the 12 months before the ticket",
    "parts_in_stock": "1 if the likely part is in the van's stock when the technician is sent",
    "warranty_end": "the date the customer's warranty ends",
    "tech_prior_rate": "the technician's second-visit rate on tickets of earlier days",
    "repair_minutes": "the length of the first visit",
    "customer_rating": "the customer's rating of the first visit, sent by text message the next day",
    "invoice_total": "the amount billed when the ticket closes",
    "parts_ordered_after_visit": "1 if the technician ordered a part on leaving",
    "tech_repeat_rate": "the technician's second-visit rate in the 45 days before and after the ticket",
}
print(pd.DataFrame([{"column": k, "meaning": v} for k, v in CANDIDATES.items()]).to_string(index=False))


def known_at_dispatch() -> dict:
    # BEGIN SOLUTION
    return {"appliance": True, "prior_visits": True, "parts_in_stock": True, "warranty_end": True,
            "tech_prior_rate": True, "repair_minutes": False, "customer_rating": False, "invoice_total": False,
            "parts_ordered_after_visit": False, "tech_repeat_rate": False}
    # END SOLUTION


# %%
try:
    marks = known_at_dispatch()
except NotImplementedError:
    marks = U.reference("d2_2_known")
U.keep("d2_2_known", marks)
key = {"appliance": True, "prior_visits": True, "parts_in_stock": True, "warranty_end": True, "tech_prior_rate": True,
       "repair_minutes": False, "customer_rating": False, "invoice_total": False, "parts_ordered_after_visit": False,
       "tech_repeat_rate": False}
right = sum(marks.get(c) == v for c, v in key.items())
print(f"{right} of 10 match the key")
U.check(right >= 9, "at least nine of ten columns marked correctly")
for c in key:
    if marks.get(c) != key[c]:
        print(f"  look again at {c}: {CANDIDATES[c]}")

# %% [markdown]
# **Look at.** Two pairs look alike and differ only in time: `tech_prior_rate` uses earlier days and is known;
# `tech_repeat_rate` reaches 45 days into the future and is not. A rating sent the next day, a bill written at
# closing and the length of a visit all exist only after the visit, and long visits go with second visits.
#
# ## 4 · The score ladder and two sentences (6')
#
# The ladder below is the leakage note: one row per kind, with the score before and after its fix.
#
# ✏️ **Exercise** · Write `two_sentences()`: two sentences for the head of service. Say what the contractor's
# 0.98 measured, and which score the after-sales service can expect in use. Quote the numbers.

# %%
note = pd.DataFrame([
    ("target", "parts_ordered_after_visit is recorded after the first visit", log["as received"],
     log["without the post-outcome column"]),
    ("duplicate", "tickets exported twice sit on both sides of a random split",
     log["without the post-outcome column"], log["without duplicates"]),
    ("temporal", "tech_repeat_rate uses later tickets and the label; the split is random in time",
     log["without duplicates"], log["time split, rate from earlier tickets only"]),
], columns=["kind", "where", "auc_before", "auc_after"])
U.keep("d2_2_note", note)
print(note.to_string(index=False))


def two_sentences() -> str:
    # BEGIN SOLUTION
    return (f"The contractor's {log['as received']} measured an easier problem: the model read a column written after "
            f"the visit, saw copies of its test tickets and used the future. With columns known at dispatch, one row "
            f"per ticket and later tickets held out, the score is {log['time split, rate from earlier tickets only']:.3f}, "
            f"and that is what the after-sales service can expect in use.")
    # END SOLUTION


# %%
try:
    sentences = two_sentences()
except NotImplementedError:
    sentences = "(not written yet)"
print(sentences)
U.check(str(log["time split, rate from earlier tickets only"]) in sentences, "the sentences quote the honest score")
_ = U.save("D2_2_leakage_note.md", "# Leakage note, Lab 2.2\n\n" + note.to_markdown(index=False) + "\n\nEvery step: "
       + "; ".join(f"{k} {v:.3f}" for k, v in log.items()) + ".\n\nColumns known at dispatch: "
       + ", ".join(c for c, v in marks.items() if v) + ".\n\n" + sentences + "\n")

# %% [markdown]
# ## ✱ Stretch · Would the importances have told you?
#
# Fit the forest as received and print `pd.Series(model.feature_importances_, X.columns).sort_values().tail(5)`.
# One feature dominating all others is a common sign of a target leak. Which of the three kinds would this plot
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
