# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 2.3 · Error by appliance and region
#
# Day 2 · Session 3 (Error by subgroup) · 25 min.
#
# The second-visit model of the after-sales service of a home-appliance retailer (the case organisation) was trained
# on tickets opened before 1 March 2026 and has now scored the 1,091 tickets opened after it. The overall error
# rates look acceptable. You break them down by appliance type and by region, find the groups that carry more than
# their share of errors, check one possible cause in the data, and say who is affected.
#
# **AI policy: AI-tutor.** An assistant may explain a `groupby`; the reading of the tables is yours.
#
# **Reference state.** `data/test_predictions.csv` (the later tickets with the second-visit model's probabilities)
# and `data/tickets.csv`. The threshold is 0.20, the one the cost table implied in Lab 1.4. Nothing else is needed.
#
# **Tasks**
# - [ ] 1 · Overall miss and false-alarm rates at the chosen threshold (4')
# - [ ] 2 · Error rates by appliance type, with counts (6')
# - [ ] 3 · Error rates by region (5')
# - [ ] 4 · One possible cause, checked in the data (6')
# - [ ] 5 · Who is affected: two lines for the service (4')
# - [ ] ✱ Stretch · An interval for the smallest group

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

THRESHOLD = 0.20
later = U.csv("test_predictions")
later["flagged"] = later.p_second_visit >= THRESHOLD
tickets = U.tickets()
print(f"{len(later):,} tickets opened from 1 March 2026, {int(later.second_visit.sum())} with a second visit")

# %% [markdown]
# ## 1 · Overall rates (4')
#
# - **Miss rate**: of the tickets that needed a second visit, the share that was not flagged. `FN / (TP + FN)`
# - **False-alarm rate**: of the tickets that did not need one, the share that was flagged. `FP / (FP + TN)`
#
# ✏️ **Exercise** · Write `rates(df)`: a dict with `n`, `second_visits`, `miss_rate` and `false_alarm_rate`.

# %%
def rates(df: pd.DataFrame) -> dict:
    # BEGIN SOLUTION
    c = U.confusion(df.second_visit, df.flagged)
    return {"n": len(df), "second_visits": c["TP"] + c["FN"],
            "miss_rate": c["FN"] / max(1, c["TP"] + c["FN"]),
            "false_alarm_rate": c["FP"] / max(1, c["FP"] + c["TN"])}
    # END SOLUTION


# %%
try:
    overall = rates(later)
except NotImplementedError:
    overall = U.reference("d2_3_overall")
U.keep("d2_3_overall", overall)
print({k: round(v, 3) for k, v in overall.items()})
U.check(overall["n"] == len(later) and 0 < overall["miss_rate"] < 0.4, "overall rates computed on all later tickets")

# %% [markdown]
# ## 2 · By appliance type (6')
#
# ✏️ **Exercise** · Write `rates_by(df, column)`: one row per value of `column` with the four numbers of
# `rates`.

# %%
def rates_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    # BEGIN SOLUTION
    return pd.DataFrame({group: rates(part) for group, part in df.groupby(column)}).T
    # END SOLUTION


# %%
try:
    by_appliance = rates_by(later, "appliance")
except NotImplementedError:
    by_appliance = U.reference("d2_3_by_appliance")
U.keep("d2_3_by_appliance", by_appliance)
print(by_appliance.round(3))
U.check(by_appliance.n.sum() == len(later), "every ticket is in exactly one appliance group")

# %% [markdown]
# 🔍 **Look at** the counts before the rates. A rate from 18 second visits moves a lot when one ticket changes;
# a rate from 90 does not.
#
# ## 3 · By region (5')

# %%
try:
    by_region = rates_by(later, "region")
except NotImplementedError:
    by_region = U.reference("d2_3_by_region")
U.keep("d2_3_by_region", by_region)
print(by_region.round(3))
worst_region = by_region.false_alarm_rate.idxmax()
print("highest false-alarm rate:", worst_region)
U.check(by_region.false_alarm_rate.max() - overall["false_alarm_rate"] > 0.15,
        "one region's false-alarm rate is far above the overall rate")

# %% [markdown]
# ## 4 · One possible cause, checked in the data (6')
#
# A subgroup gap has a cause in the data or in the world. Three usual suspects:
#
# - **few examples**: the model saw too few tickets of that kind;
# - **a feature that means something else there**: recorded differently, or not recorded;
# - **a change over time**: the group behaves differently now than in the training period.
#
# Look at the model's strongest feature, `parts_in_stock`, region by region, in all 5,000 tickets.
#
# ✏️ **Exercise** · Write `stock_by_region()`: the mean of `parts_in_stock` per region.

# %%
def stock_by_region() -> pd.Series:
    # BEGIN SOLUTION
    return tickets.groupby("region").parts_in_stock.mean()
    # END SOLUTION


# %%
try:
    stock = stock_by_region()
except NotImplementedError:
    stock = U.reference("d2_3_stock")
U.keep("d2_3_stock", stock)
print(stock.round(3))
counts = tickets.appliance.value_counts()
print(counts)
U.check(stock[worst_region] == 1.0, f"in {worst_region} every ticket says the part is in stock")

# %% [markdown]
# In Region R1 the flag is 1 on every ticket. No depot has every part: the flag is not being recorded there. The
# model's strongest signal is missing for that region, so it cannot tell Region R1's tickets apart and flags most
# of them. For dishwashers the first suspect fits: they are about one ticket in twenty.
#
# ✏️ **Exercise** · Write `cause()`: a dict with the `group`, the `suspect` (one of `"few examples"`,
# `"feature means something else"`, `"change over time"`) and the `evidence` in one sentence.

# %%
def cause() -> dict:
    # BEGIN SOLUTION
    return {"group": worst_region, "suspect": "feature means something else",
            "evidence": f"parts_in_stock is 1 on every Region {worst_region} ticket, so the stock flag is not "
                        "recorded there and the model has lost its strongest feature for that region."}
    # END SOLUTION


# %%
try:
    finding = cause()
except NotImplementedError:
    finding = U.reference("d2_3_cause")
U.keep("d2_3_cause", finding)
print(finding)
U.check(finding["group"] == "R1" and finding["suspect"] == "feature means something else",
        "Region R1: the stock flag means something else there")

# %% [markdown]
# ## 5 · Who is affected (4')
#
# ✏️ **Exercise** · Write two lines for the head of after-sales: who carries the extra errors in the group you found, and what the
# service should do before it relies on the model there.

# %%
def two_lines() -> str:
    # BEGIN SOLUTION
    fa = by_region.loc[worst_region, "false_alarm_rate"]
    return (f"In Region {worst_region} the model flags {fa:.0%} of the tickets that need no second visit, "
            f"against {overall['false_alarm_rate']:.0%} overall: senior technicians and parts kits are sent where "
            "they are not needed, and are missing for other customers of a region that is already far from the "
            f"depots. Before relying on the model there, record the stock flag in Region {worst_region} and measure "
            "again; until then dispatch in that region should not follow the flag.")
    # END SOLUTION


# %%
try:
    lines = two_lines()
except NotImplementedError:
    lines = U.reference("d2_3_lines")
U.keep("d2_3_lines", lines)
print(lines)
U.check("R1" in lines, "the two lines name the group")
U.save("D2_3_subgroups.md", "# Error by subgroup, Lab 2.3 (threshold 0.20)\n\n" + by_appliance.round(3).to_markdown()
       + "\n\n" + by_region.round(3).to_markdown() + "\n\n" + finding["evidence"] + "\n\n" + lines + "\n")

# %% [markdown]
# ## ✱ Stretch · How sure is the smallest group?
#
# For a rate `r` measured on `n` tickets, a rough 95% interval is `r ± 1.96 × sqrt(r × (1 − r) / n)`. Compute it
# for the miss rate of dishwashers (n is the number of dishwasher tickets that needed a second visit). Does the
# interval include the overall miss rate?

# %% [markdown]
# ## Checkpoint
#
# 1. The overall false-alarm rate looked fine. Why break it down? <details><summary>Answer</summary>An average
#    over 1,091 tickets is dominated by the large groups. A small group can be served much worse and leave the
#    average almost unchanged.</details>
# 2. A group has a miss rate of 6% from 18 second visits. What do you say about it? <details><summary>Answer
#    </summary>That it is one miss in 18, so the rate is very uncertain; report the count with the rate.
#    </details>
# 3. Would more training data fix Region R1? <details><summary>Answer</summary>Not while the flag is unrecorded:
#    more tickets with the same missing signal teach the same thing. The fix is in the data collection.</details>
#
# **Carry forward.** `artifacts/D2_3_subgroups.md`. The capstone's modelling report needs the same table for its
# own data.
