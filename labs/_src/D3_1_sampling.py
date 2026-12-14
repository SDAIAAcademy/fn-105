# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 3.1 · Twenty samples at three temperatures
#
# Day 3 · Session 1 (Sampling and variability) · 25 min.
#
# One question was put sixty times to the warranty assistant of the after-sales service of a home-appliance retailer
# (the case organisation): twenty times at each of three temperatures. A customer's washer was repaired 26 days ago
# and the fault is back; what does the second visit cost? You measure how often the answers agree, word for word and
# in what they tell the customer, and you add five fresh runs of your own.
#
# **AI policy: AI-tutor.** The language model is what you measure. Do not ask an assistant what the model "would"
# answer: read the runs.
#
# **Reference state.** `data/runs/d3_1.jsonl`: sixty logged runs with their seeds. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Read the sixty logged runs (4')
# - [ ] 2 · Agreement of the exact answers at each temperature (6')
# - [ ] 3 · Agreement of the verdicts at each temperature (6')
# - [ ] 4 · Five fresh runs with new seeds, logged (5')
# - [ ] 5 · Two lines for the behaviour sheet, each citing runs (4')
# - [ ] ✱ Stretch · The same seed twice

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

messages = U.repeat_fault_messages()
print(messages[-1]["content"])

# %% [markdown]
# The policy extract in the prompt settles the question: clause 3.1 makes the second visit free, because 26 days
# is within 30.
#
# ## 1 · The sixty runs (4')

# %%
runs = U.runs("d3_1", own=False)
runs = runs[runs.case.str.startswith("repeat-fault/")].reset_index(drop=True)
print(runs.groupby("temperature").size())
for t, part in runs.groupby("temperature"):
    print(f"\ntemperature {t}")
    for _, r in part.head(3).iterrows():
        print(f"  seed {r.seed}: {r.answer}")

# %% [markdown]
# **Temperature** changes how the next token is chosen from the model's probabilities. At 0 the most likely
# token is always taken. Above 0 the model draws at random, and a higher temperature flattens the probabilities
# first, so that unlikely tokens are drawn more often. The **seed** fixes the random draws.
#
# ## 2 · Agreement of the exact answers (6')
#
# ✏️ **Exercise** · Write `agreement(values)`: the share of `values` equal to the most common one.

# %%
def agreement(values) -> float:
    # BEGIN SOLUTION
    counts = pd.Series(list(values)).value_counts()
    return float(counts.iloc[0] / counts.sum())
    # END SOLUTION


# %%
try:
    exact = runs.groupby("temperature").answer.agg(agreement)
    distinct = runs.groupby("temperature").answer.nunique()
except NotImplementedError:
    exact, distinct = U.reference("d3_1_exact"), U.reference("d3_1_distinct")
U.keep("d3_1_exact", exact)
U.keep("d3_1_distinct", distinct)
print(pd.DataFrame({"exact agreement": exact, "distinct answers": distinct}))
U.check(exact.iloc[0] == 1.0 and exact.is_monotonic_decreasing, "at temperature 0 every answer is the same; agreement falls as temperature rises")

# %% [markdown]
# ## 3 · Agreement of the verdicts (6')
#
# Two answers can differ in wording and tell the customer the same thing. `U.verdict(answer)` reduces an answer
# to `free`, `charged` or `unclear`.
#
# ✏️ **Exercise** · Write `verdict_table(runs)`: one row per temperature, one column per verdict, the counts in
# the cells (0 where a verdict does not occur).

# %%
def verdict_table(runs: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    verdicts = runs.answer.map(U.verdict)
    table = pd.crosstab(runs.temperature, verdicts)
    return table.reindex(columns=["free", "charged", "unclear"], fill_value=0)
    # END SOLUTION


# %%
try:
    verdicts = verdict_table(runs)
except NotImplementedError:
    verdicts = U.reference("d3_1_verdicts")
U.keep("d3_1_verdicts", verdicts)
print(verdicts)
U.check((verdicts.sum(axis=1) == 20).all(), "twenty runs per temperature")
not_free = int(20 - verdicts.free.iloc[-1])
print(f"at the highest temperature, {not_free} of 20 answers do not tell the customer the visit is free")

# %% [markdown]
# 🔍 **Look at** the two tables together. Wording varies long before the verdict does. Which of the two matters
# depends on the use: a customer needs the same verdict every time, not the same sentence.
#
# ## 4 · Five fresh runs (5')
#
# Seeds 100 to 104 are not in the supplied log, so these runs go to the hosted model and are written to
# `labs/runs/d3_1.jsonl`. Without a key the cell says so; the sixty logged runs are enough for the lab.

# %%
fresh = []
for seed in range(100, 105):
    run = U.fresh("d3_1", f"repeat-fault/t0.7/s{seed}", messages, temperature=0.7, seed=seed, max_tokens=300)
    if run is None:
        break
    fresh.append(run)
    print(f"seed {seed} [{run['source']}] {U.verdict(run['answer'])}: {run['answer'][:110]}")
print(len(fresh), "fresh runs")

# %% [markdown]
# ## 5 · Two lines for the behaviour sheet (4')
#
# A behaviour sheet states what a model does, and every line cites the runs it rests on.
#
# ✏️ **Exercise** · Write `two_lines()`: one line on wording, one on verdicts, each with its numbers and the runs
# it cites (for example "runs repeat-fault/t1.5/s0 to s19").

# %%
def two_lines() -> list[str]:
    # BEGIN SOLUTION
    hi = verdicts.index[-1]
    return [
        f"Wording: at temperature 0 all 20 answers are identical; at {hi} the most common answer is given in "
        f"{exact.iloc[-1]:.0%} of 20 runs and there are {int(distinct.iloc[-1])} distinct answers "
        f"(runs repeat-fault/t0.0/s0 to s19 and repeat-fault/t{hi}/s0 to s19).",
        f"Verdict: the customer is told the visit is free in {int(verdicts.free.iloc[0])} of 20 runs at temperature 0 "
        f"and in {int(verdicts.free.iloc[-1])} of 20 at {hi} (runs repeat-fault/t{hi}/s0 to s19); one run is one "
        "draw and is not reported alone.",
    ]
    # END SOLUTION


# %%
try:
    lines = two_lines()
except NotImplementedError:
    lines = U.reference("d3_1_lines")
U.keep("d3_1_lines", lines)
for line in lines:
    print("-", line)
U.check(len(lines) == 2 and all("runs" in line for line in lines), "two lines, each citing runs")
U.save("D3_1_behaviour_sheet.md", "# Behaviour sheet, part 2 (Lab 3.1)\n\n" + "\n".join(f"- {x}" for x in lines)
       + f"\n\nSource of the runs: {sorted(set(runs.source))}; fresh runs made here: {len(fresh)}.\n")

# %% [markdown]
# ## ✱ Stretch · The same seed twice
#
# Call `U.call_model(messages, temperature=0.7, seed=100)` twice (this function does not use the log). Are the
# two answers identical? The endpoint's documentation says a seed makes sampling repeatable where the model
# supports it, and that this is not guaranteed for every model. What would you write on the behaviour sheet?

# %% [markdown]
# ## Checkpoint
#
# 1. Why is one run not a finding about a model? <details><summary>Answer</summary>Above temperature 0 the
#    answer is a random draw. One run tells you one draw; the behaviour is the distribution over many.</details>
# 2. Temperature 0 gave twenty identical answers. Does that make the answer right? <details><summary>Answer
#    </summary>No. It makes it repeatable. A model can be consistently wrong; Session 3 counts that.</details>
# 3. Which settings must a logged run record to be checked by someone else? <details><summary>Answer</summary>
#    The prompt, the model, the temperature, the seed, the moment it ran and the output.</details>
#
# **Carry forward.** `artifacts/D3_1_behaviour_sheet.md` is the second part of the behaviour sheet of outcome 5.
