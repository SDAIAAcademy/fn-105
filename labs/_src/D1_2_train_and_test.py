# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 1.2 · Train, test and a baseline
#
# Day 1 · Session 2 (Training and testing) · 25 min.
#
# The after-sales service of a home-appliance retailer (the case organisation) closed 5,000 repair tickets in 18
# months. You train two classifiers that predict, at dispatch, whether a ticket will need a second visit. You
# compare the first one's training score and test score with the score of a rule that knows nothing: "no ticket
# needs a second visit". The second one's test score stays closed: its depth is chosen in Lab 1.3.
#
# **AI policy: AI-tutor.** An assistant may explain an error message or a function; you write and run the code.
#
# **Reference state.** `data/tickets.csv` and the course's fixed split in `data/splits.csv`. Nothing from Lab 1.1.
#
# **Tasks**
# - [ ] 1 · Load the tickets and the split; the share of second visits (4')
# - [ ] 2 · The majority baseline (4')
# - [ ] 3 · A logistic regression: training and test accuracy (7')
# - [ ] 4 · A decision tree of depth 4: its training accuracy only (5')
# - [ ] 5 · The results table and one line for the head of after-sales (5')
# - [ ] ✱ Stretch · Read the tree's first three questions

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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

tickets = U.tickets()
print(tickets.head(4).T)

# %% [markdown]
# ## 1 · The tickets, the split and the share of second visits (4')
#
# Every column except `second_visit` is known when the ticket is dispatched. `U.split` gives the course's fixed
# split: 60% training, 20% validation, 20% test. This lab uses training and test; the validation part waits for
# Lab 1.3.

# %%
train, val, test = U.split(tickets)
X_train, y_train = U.matrix(train), train.second_visit
X_test, y_test = U.matrix(test), test.second_visit
print(f"training {len(train):,} · validation {len(val):,} · test {len(test):,}")
print(f"share of second visits: training {y_train.mean():.1%}, test {y_test.mean():.1%}")
print(X_train.columns.tolist())

# %% [markdown]
# `U.matrix` turned each category (region, appliance, fault) into 0/1 columns, because a model computes with
# numbers.
#
# ## 2 · The majority baseline (4')
#
# About one ticket in four needs a second visit. A rule that always says "no second visit" is right for the other
# three. Any model must beat that number before its score means anything.
#
# ✏️ **Exercise** · Write `baseline_accuracy(y_train, y_test)`: the test accuracy of always predicting the most
# common label of the training data.

# %%
def baseline_accuracy(y_train, y_test) -> float:
    # BEGIN SOLUTION
    majority = y_train.mode()[0]
    return float((y_test == majority).mean())
    # END SOLUTION


# %%
try:
    base = baseline_accuracy(y_train, y_test)
except NotImplementedError:
    base = U.reference("d1_2_base")
U.keep("d1_2_base", base)
print(f"majority baseline, test accuracy: {base:.1%}")
same = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).score(X_test, y_test)
U.check(abs(base - same) < 1e-9, "the same number as scikit-learn's DummyClassifier")

# %% [markdown]
# ## 3 · A logistic regression (7')
#
# A logistic regression is the line of Lab 1.1 with one more step: it adds up the features with a weight each,
# then squeezes the sum into a probability between 0 and 1. Fitting it means changing the weights until the loss
# on the training tickets stops falling.
#
# ✏️ **Exercise** · Write `fit_and_score(model)`: fit the model on the training tickets and return its accuracy on
# the training tickets and on the test tickets.

# %%
def fit_and_score(model) -> tuple[float, float]:
    # BEGIN SOLUTION
    model.fit(X_train, y_train)
    return float(model.score(X_train, y_train)), float(model.score(X_test, y_test))
    # END SOLUTION


# %%
logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
try:
    lr_train, lr_test = fit_and_score(logistic)
except NotImplementedError:
    lr_train, lr_test = U.reference("d1_2_logistic")
U.keep("d1_2_logistic", [lr_train, lr_test])
print(f"logistic regression: training {lr_train:.1%}, test {lr_test:.1%} (baseline {base:.1%})")
U.check(lr_test > base, "the logistic regression beats the baseline on the test tickets")

# %% [markdown]
# 🔍 **Look at** the gap to the baseline, not at the accuracy alone. "79% accurate" sounds strong until you know
# that saying "no" to everything scores 73%.
#
# ## 4 · A decision tree of depth 4 (5')
#
# A tree asks yes/no questions about one feature at a time ("is the part in stock?") and ends in a leaf with a
# share of second visits. `max_depth=4` allows four questions in a row.
#
# The depth is a setting, and 4 is only a first try: Lab 1.3 compares twenty depths. The test set is for the depth
# chosen there, so this tree's test score stays closed today until that choice is made. Fit the tree, look at its
# training accuracy, and write down your guess of its test accuracy.

# %%
tree = DecisionTreeClassifier(max_depth=4, random_state=U.SEED)
tree.fit(X_train, y_train)
tree_train = float(tree.score(X_train, y_train))
print(f"tree, depth 4: training {tree_train:.1%}, test: closed until Lab 1.3")

# %% [markdown]
# ## 5 · The results table and one line for the head of after-sales (5')
#
# ✏️ **Exercise** · Build `results`: a DataFrame with one row per model (`baseline`, `logistic regression`,
# `tree, depth 4`) and the columns `train`, `test` and `gain` (test accuracy minus the baseline's).
# For the tree, put `np.nan` in `test`: the table then shows "closed".

# %%
def results_table() -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = {"baseline": [float((y_train == y_train.mode()[0]).mean()), base],
            "logistic regression": [lr_train, lr_test], "tree, depth 4": [tree_train, np.nan]}
    table = pd.DataFrame(rows, index=["train", "test"]).T
    table["gain"] = table.test - base
    return table
    # END SOLUTION


# %%
try:
    results = results_table()
except NotImplementedError:
    results = U.reference("d1_2_results")
U.keep("d1_2_results", results)
shown = (results * 100).round(1).astype(object).where(results.notna(), "closed")
print(shown)
U.check(abs(results.loc["baseline", "gain"]) < 1e-9 and results.loc["logistic regression", "gain"] > 0,
        "the logistic regression gains over the baseline; the baseline gains nothing")
U.check(pd.isna(results.loc["tree, depth 4", "test"]), "the tree's test score is still closed")
U.save("D1_2_results.md", "# Lab 1.2 results (accuracy, %)\n\n" + shown.to_markdown() + "\n")

# %% [markdown]
# The head of after-sales asks: "Is it good?" One honest line: *the logistic regression is right on about
# 78 tickets in 100, 5 more than a rule that never predicts a second visit; whether those 5 are worth money is
# Session 4's question.*
#
# ## ✱ Stretch · Read the tree's first questions
#
# `print(export_text(tree, feature_names=list(X_train.columns), max_depth=2))` prints the first questions. Which
# feature does the tree ask about first, and does that match what a dispatcher would ask?

# %% [markdown]
# ## Checkpoint
#
# 1. Why is the test score measured on tickets the model never saw? <details><summary>Answer</summary>Because
#    the service will use the model on tickets it has never seen. The training score measures memory as well as
#    learning.</details>
# 2. The baseline scores 73%. A model scores 73.5%. What do you report? <details><summary>Answer</summary>That
#    the model has learnt almost nothing useful yet: half a point over a rule with no model.</details>
# 3. Why is the scaler inside the pipeline with the model? <details><summary>Answer</summary>So that it is fitted
#    on the training tickets only, with the model. Day 2 shows what goes wrong otherwise.</details>
#
# **Carry forward.** `artifacts/D1_2_results.md`. Lab 1.3 loads the same split again; it does not need this lab.
