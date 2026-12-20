# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 3.4 · Recompute the claim
#
# Day 3 · Session 4 (Reading AI evidence) · 25 min.
#
# An integrator offers the after-sales service of a home-appliance retailer (the case organisation) an agent built
# on Llama 3.1 405B and quotes its launch announcement: the model "rivals the top AI models" in tool use. Three
# published documents stand behind that sentence: the announcement, the model card, and an independent agent result,
# TheAgentCompany, whose per-task logs are public. You reproduce the published agent result from those logs, count
# it again in two other ways, date the benchmarks against the model's training cut-off, and write a one-page
# evidence brief: what the numbers support and what they do not. The documents are real; the integrator and the
# after-sales service are the course's fiction.
#
# **AI policy: AI-tutor.** An assistant may help with a `groupby`; the brief is yours.
#
# **Reference state.** `data/claim/launch_claim.md`, `model_card.md`, `agent_result.md`, `task_logs.csv`,
# `benchmarks.csv` and `harness_runs.csv`. No model call. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Read the launch claim and the model card (4')
# - [ ] 2 · Reproduce the published score from the per-task logs (5')
# - [ ] 3 · Recompute it as completed tasks (6')
# - [ ] 4 · Date the benchmarks against the training cut-off (4')
# - [ ] 5 · Draft the evidence brief (6')
# - [ ] ✱ Stretch · The same model in another harness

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

claim = U.text("claim/launch_claim.md")
card = U.text("claim/model_card.md")
result = U.text("claim/agent_result.md")
logs = U.csv("claim/task_logs")
print(claim)
print(card)
print(result)

# %% [markdown]
# ## 1 · The claim and the card (4')
#
# ✏️ **Exercise** · Read the three texts and fill `card_facts()`: the month the pretraining data end
# (`"YYYY-MM"`), whether Arabic is among the supported languages (`True` or `False`), the BFCL tool-use score of
# the 405B model, and the two published TheAgentCompany numbers of Llama 3.1 405B (success and score, in %).

# %%
def card_facts() -> dict:
    # BEGIN SOLUTION
    return {"cutoff": "2023-12", "arabic_supported": False, "bfcl": 88.5,
            "published_success": 7.4, "published_score": 14.1}
    # END SOLUTION


# %%
try:
    facts = card_facts()
except NotImplementedError:
    facts = U.reference("d3_4_facts")
U.keep("d3_4_facts", facts)
print(facts)
U.check(facts["cutoff"] == "2023-12" and facts["arabic_supported"] is False and facts["bfcl"] == 88.5,
        "cut-off December 2023, Arabic not supported, BFCL 88.5")
print(f"{len(logs)} tasks")
print(logs.head(6).to_string(index=False))

# %% [markdown]
# ## 2 · Reproduce the published score (5')
#
# The paper's recipe, per task: `0.5 × points_awarded / points_total + 0.5 × full`, where `full` is 1 when every
# point was awarded. The score is the mean over the 175 tasks.
#
# ✏️ **Exercise** · Write `partial_score(logs)`: that number, as a percentage.

# %%
def partial_score(logs: pd.DataFrame) -> float:
    # BEGIN SOLUTION
    share = logs.points_awarded / logs.points_total
    full = (logs.points_awarded == logs.points_total).astype(float)
    return float(100 * (0.5 * share + 0.5 * full).mean())
    # END SOLUTION


# %%
try:
    score = partial_score(logs)
except NotImplementedError:
    score = U.reference("d3_4_score")
U.keep("d3_4_score", score)
print(f"partial completion score from the logs: {score:.2f}%  (published: {facts['published_score']}%)")
U.check(round(score, 1) == facts["published_score"], "the per-task logs reproduce the published score")

# %% [markdown]
# The published number is real: it comes out of the logs exactly. The question is what it measures.
#
# ## 3 · Completed tasks, and checkpoints without the bonus (6')
#
# A desk that hands a task to the agent needs the task done. Count it as a desk would: a task counts only when
# **every** checkpoint passed. Then count the most generous way: the share of points, with no reward for
# finishing.
#
# ✏️ **Exercise** · Write `three_ways(logs)`: a table with one row per way of counting (`"completed tasks"`,
# `"partial completion score"`, `"share of points"`), a column `percent`, and a column `tasks_counted` with the
# number of tasks that count fully in each (the completed tasks for the first row; leave the others empty).

# %%
def three_ways(logs: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    share = logs.points_awarded / logs.points_total
    full = logs.points_awarded == logs.points_total
    return pd.DataFrame({"percent": [100 * full.mean(), partial_score(logs), 100 * share.mean()],
                         "tasks_counted": [int(full.sum()), None, None]},
                        index=["completed tasks", "partial completion score", "share of points"])
    # END SOLUTION


# %%
try:
    ways = three_ways(logs)
except NotImplementedError:
    ways = U.reference("d3_4_ways")
U.keep("d3_4_ways", ways)
print(ways.round(1))
completed = float(ways.loc["completed tasks", "percent"])
U.check(round(completed, 1) == facts["published_success"] and completed < score < ways.loc["share of points", "percent"],
        "completed tasks reproduce the published success rate and are the lowest of the three counts")
print(logs.assign(full=logs.points_awarded == logs.points_total).groupby("category").full.agg(["size", "sum"])
      .rename(columns={"size": "tasks", "sum": "completed"}).sort_values("tasks", ascending=False).to_string())

# %% [markdown]
# 🔍 **Look at** the three rows. Same model, same logs, same tasks: 7.4%, 14.1% or 20.8%, depending only on how a
# half-done task is counted. On the same harness the top model of the paper's first version completed 24.0%
# (`agent_result.md`).
#
# ## 4 · Date the benchmarks against the cut-off (4')
#
# The pretraining text ends in December 2023. A benchmark that was public before then may have been in it, with
# its questions or discussions of them. That is **benchmark contamination**: a test the model may have seen.
#
# ✏️ **Exercise** · Write `dated(bench, cutoff)`: the table of `benchmarks.csv` with a column `before_cutoff`
# (`True` when `first_public` is on or before the cut-off month).

# %%
bench = U.csv("claim/benchmarks")


def dated(bench: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    # BEGIN SOLUTION
    return bench.assign(before_cutoff=bench.first_public <= cutoff)
    # END SOLUTION


# %%
try:
    dates = dated(bench, facts["cutoff"])
except NotImplementedError:
    dates = U.reference("d3_4_dates")
U.keep("d3_4_dates", dates)
print(dates[["benchmark", "where_reported", "first_public", "before_cutoff"]].to_string(index=False))
U.check(bool(dates.loc[dates.where_reported == "model card", "before_cutoff"].all())
        and not bool(dates.loc[dates.benchmark == "TheAgentCompany", "before_cutoff"].iloc[0]),
        "the card's dated benchmarks precede the cut-off; the agent benchmark came a year after it")

# %% [markdown]
# The dates cannot prove that the card's test items were in the training text. They show that they could have
# been, and the card does not say. TheAgentCompany was published a year after the cut-off and after the model's
# release, so the model cannot have trained on it: that is what makes it the fairer test of new work.
#
# ## 5 · The evidence brief (6')
#
# ✏️ **Exercise** · Fill `brief()`: the claim, what the numbers support, three things they do not support (each
# with the number that shows it), and what the after-sales service should ask for before a pilot.

# %%
def brief() -> dict:
    # BEGIN SOLUTION
    return {
        "claim": "Llama 3.1 405B 'rivals the top AI models' in tool use (Meta's launch announcement, July 2024).",
        "supports": f"The card reports {facts['bfcl']} on BFCL and 92.0 on API-Bank, benchmarks of tool calls. "
                    f"On TheAgentCompany's 175 work tasks the per-task logs reproduce the published score of "
                    f"{score:.1f}% (partial completion).",
        "does_not_support": [
            f"'Rivals the top models' as an agent: it completed {completed:.1f}% of the tasks "
            f"({int(ways.loc['completed tasks', 'tasks_counted'])} of {len(logs)}), against 24.0% for the top "
            "model on the same harness.",
            f"The partial score: {score:.1f}% counts half-done tasks; counted as finished work it is "
            f"{completed:.1f}%.",
            "The after-sales service's desk: the card's dated tool-use benchmarks (API-Bank, Gorilla) were public "
            "before the December 2023 cut-off and may have been seen; Arabic is not a supported language; the agent "
            "result used one harness, OpenHands 0.14.2.",
        ],
        "ask_for": "A run on the after-sales service's own desk tasks in Arabic and English, on the harness that "
                   "would be deployed, scored as completed tasks, with the per-task logs.",
    }
    # END SOLUTION


# %%
try:
    b = brief()
except NotImplementedError:
    b = U.reference("d3_4_brief")
U.keep("d3_4_brief", b)
text = (f"# Evidence brief: Llama 3.1 405B as a desk agent\n\n**The claim.** {b['claim']}\n\n"
        f"**What the numbers support.** {b['supports']}\n\n"
        "**What they do not support.**\n\n" + "\n".join(f"- {x}" for x in b["does_not_support"])
        + f"\n\n**What to ask for.** {b['ask_for']}\n\n**Three ways to count TheAgentCompany (%)**\n\n"
        + ways.round(1).to_markdown() + "\n\n"
        + dates[["benchmark", "first_public", "before_cutoff"]].to_markdown(index=False) + "\n")
print(text)
U.check(len(b["does_not_support"]) == 3 and any(ch.isdigit() for ch in b["does_not_support"][0]),
        "three limits, with numbers")
U.save("D3_4_evidence_brief.md", text)

# %% [markdown]
# ## ✱ Stretch · The same model in another harness
#
# `harness_runs.csv` holds two published runs of one model, Claude 3.7 Sonnet, on the same 175 tasks with two
# different agent programs. Compute the completion rate of each. What does the difference say about a sentence
# such as "model X scores Y% on TheAgentCompany"? What would you need to know before comparing two models run
# by two different teams?

# %% [markdown]
# ## Checkpoint
#
# 1. The published score was reproduced exactly. Is the launch sentence therefore supported? <details>
#    <summary>Answer</summary>The number is right for what was measured. The sentence on top ("rivals the top
#    models in tool use") is about something else: the agent completed 7.4% of the tasks against 24.0% for the
#    top model.</details>
# 2. Why is the partial completion score higher than the completion rate? <details><summary>Answer</summary>It
#    gives half credit for the share of checkpoints passed, so a task half done still counts for a quarter.
#    </details>
# 3. Why is TheAgentCompany a fairer test of this model than MMLU? <details><summary>Answer</summary>It was
#    published after the model's training cut-off and release, so its tasks cannot have been in the training
#    text.</details>
#
# **Carry forward.** `artifacts/D3_4_evidence_brief.md` is the evidence brief of outcome 6.
