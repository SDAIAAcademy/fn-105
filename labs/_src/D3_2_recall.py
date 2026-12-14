# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 3.2 · One fact at five positions
#
# Day 3 · Session 2 (Context and recall) · 25 min.
#
# The warranty policy of a home-appliance retailer (the case organisation), with its product appendix, is a long
# document. You count what it takes of the model's context window, hide one fact in it at five positions from the
# first line to the last, and read from eighty logged runs how often the model finds the fact at each position.
#
# **AI policy: AI-tutor.** The language model is what you measure.
#
# **Reference state.** `data/warranty/` (the policy, the appendix, four facts to hide) and the logged runs in
# `data/runs/d3_2.jsonl`. Nothing from another lab.
#
# **Tasks**
# - [ ] 1 · Build the long document and count its tokens (4')
# - [ ] 2 · Place one fact at five positions (5')
# - [ ] 3 · Recall by position from the eighty logged runs (7')
# - [ ] 4 · One live run at the weakest position (5')
# - [ ] 5 · What the table supports: two lines (4')
# - [ ] ✱ Stretch · The short document against the long one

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

needles = U.js("warranty/needles")
print(needles[0])

# %% [markdown]
# ## 1 · The long document (4')
#
# The **context window** is everything the model can read in one request: instructions, documents, the
# question and its own answer so far. It is counted in tokens. What is not in the window does not exist for the
# model in that request.

# %%
short_doc = U.long_document(lines=40)
long_doc = U.long_document(lines=420)
CONTEXT_WINDOW = 262_144        # tokens, as listed for the default hosted model on the day the lab was written
sizes = {"short": U.count_tokens(short_doc), "long": U.count_tokens(long_doc)}
U.keep("d3_2_sizes", sizes)
print(sizes)
print(f"the long document takes {sizes['long'] / CONTEXT_WINDOW:.1%} of a window of {CONTEXT_WINDOW:,} tokens")
print(long_doc[-330:])
U.check(sizes["long"] > 5 * sizes["short"], "the long document is several times the short one")

# %% [markdown]
# The document fits many times over. Fitting in the window is necessary for the model to use a fact. The rest
# of the lab asks whether it is sufficient.
#
# ## 2 · One fact at five positions (5')
#
# `U.long_document(fact, position)` places a line among the appendix lines: position 0 is the first line of
# the appendix, 1 the last.
#
# ✏️ **Exercise** · Write `where(document, fact)`: the share of the document's tokens that come before the fact
# (0 = at the very start, 1 = at the very end).

# %%
def where(document: str, fact: str) -> float:
    # BEGIN SOLUTION
    before = document[:document.index(fact)]
    return U.count_tokens(before) / U.count_tokens(document)
    # END SOLUTION


# %%
fact = needles[0]["fact"].format(k=1)
positions = [0, 0.25, 0.5, 0.75, 1]
try:
    placed = {p: round(where(U.long_document(fact, p), fact), 3) for p in positions}
except NotImplementedError:
    placed = {float(k): v for k, v in U.reference("d3_2_placed").items()}
U.keep("d3_2_placed", placed)
print(fact)
print(placed)
U.check(list(placed.values()) == sorted(placed.values()) and list(placed.values())[-1] > 0.95,
        "the fact moves from near the start of the document to its end")

# %% [markdown]
# Position 0 is not token 0: the sixteen clauses of the policy come before the appendix.
#
# ## 3 · Recall by position (7')
#
# Eighty logged runs: two document lengths, five positions, four facts, two repetitions. A run **recalls** the
# fact when its answer contains the fact's number.
#
# ✏️ **Exercise** · Write `recall_table(runs)`: split each `case` (`recall/<length>/<fact>/p<position>/r<rep>`)
# into its parts, mark each run as a hit when `key` is in `U.numbers(answer)`, and return the hits per length
# (rows) and position (columns).

# %%
keys = {n["id"]: n["key"] for n in needles}
runs = U.runs("d3_2", own=False)


def recall_table(runs: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    parts = runs.case.str.split("/", expand=True)
    df = pd.DataFrame({"length": parts[1], "fact": parts[2], "position": parts[3].str[1:].astype(int)})
    df["hit"] = [keys[f] in U.numbers(a) for f, a in zip(df.fact, runs.answer)]
    return df.pivot_table(index="length", columns="position", values="hit", aggfunc="sum").astype(int)
    # END SOLUTION


# %%
try:
    recall = recall_table(runs)
except NotImplementedError:
    recall = U.reference("d3_2_recall")
    recall.columns = [int(c) for c in recall.columns]
U.keep("d3_2_recall", recall)
print("hits out of 8 runs per cell")
print(recall)
weakest = int(recall.loc["long"].idxmin())
print(f"long document: weakest position {weakest}%, {int(recall.loc['long', weakest])} of 8")
U.check(recall.loc["short"].min() == 8 and recall.loc["long"].min() < 8,
        "in the short document every run finds the fact; in the long one some do not")

# %% [markdown]
# 🔍 **Look at** the denominators. Each cell is 8 runs. The difference between 7 of 8 and 8 of 8 is one run.
#
# ## 4 · One live run at the weakest position (5')
#
# Repetition 9 is not in the supplied log, so this run goes to the hosted model with the long document
# (about 15,000 tokens) and is written to `labs/runs/d3_2.jsonl`.

# %%
n = needles[0]
doc = U.long_document(n["fact"].format(k=1), weakest / 100)
live = U.fresh("d3_2", f"recall/long/{n['id']}/p{weakest}/r9", U.recall_messages(doc, n["question"]),
               temperature=0.0, seed=9, max_tokens=300)
if live is not None:
    print(f"[{live['source']}] {live['answer']}  → recalled: {n['key'] in U.numbers(live['answer'])}")

# %% [markdown]
# ## 5 · What the table supports (4')
#
# ✏️ **Exercise** · Write `two_lines()`: one line the table supports, and one line it does **not** support
# although it is tempting.

# %%
def two_lines() -> list[str]:
    # BEGIN SOLUTION
    row = recall.loc["long"]
    return [
        f"Supported: in a document of about {sizes['long']:,} tokens the fact was recalled in {int(row[weakest])} of 8 "
        f"runs at the {weakest}% position and in {int(row[0])} of 8 at the start (runs recall/long/*), while in the "
        f"{sizes['short']:,}-token document it was recalled in every run.",
        "Not supported: 'the model cannot read the middle of long documents'. Eight runs per position, four "
        "facts, one document and one model do not carry a general statement; the claim is limited to this test.",
    ]
    # END SOLUTION


# %%
try:
    lines = two_lines()
except NotImplementedError:
    lines = U.reference("d3_2_lines")
U.keep("d3_2_lines", lines)
for line in lines:
    print("-", line)
U.check(len(lines) == 2 and "8" in lines[0], "two lines; the first gives its counts")
U.save("D3_2_behaviour_sheet.md", "# Behaviour sheet, part 3 (Lab 3.2)\n\nHits out of 8 runs per cell:\n\n"
       + recall.to_markdown() + "\n\n" + "\n".join(f"- {x}" for x in lines)
       + f"\n\nSource of the runs: {sorted(set(runs.source))}.\n")

# %% [markdown]
# ## ✱ Stretch · Short against long
#
# The short document holds the same policy and 40 appendix lines in place of 420. Its row of the table is 8 of
# 8 everywhere. Name two ways to give the model a short document when the policy is long (the slides call them
# retrieval and tools) and what each would need from the after-sales service.

# %% [markdown]
# ## Checkpoint
#
# 1. The document takes 6% of the context window. Is recall therefore safe? <details><summary>Answer</summary>
#    No. Fitting is necessary, not sufficient: the table measures whether a fact in the window is used.</details>
# 2. Recall at one position is 4 of 8. How would you make the estimate firmer? <details><summary>Answer</summary>
#    More runs per cell: more facts, more repetitions, other documents. Then report the count again.</details>
# 3. A customer's contract is 300 pages. What do you do before asking a model about clause 14?
#    <details><summary>Answer</summary>Find clause 14 first (search, or a tool that looks it up) and give the
#    model that part, with its source, in place of the 300 pages.</details>
#
# **Carry forward.** `artifacts/D3_2_behaviour_sheet.md` is the third part of the behaviour sheet of outcome 5.
