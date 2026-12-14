# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 2.1 · Three models over five folds
#
# Day 2 · Session 1 (Cross-validation) · 25 min.
#
# Yesterday every score came from one split. You first see how much a score moves when only the split changes,
# then give every ticket a turn as validation data with five folds, and compare a baseline and three models with
# the spread beside each mean. The table you end with is the results table of outcome 2.
#
# **AI policy: AI-tutor.** An assistant may explain a scikit-learn call; the comparison is yours.
#
# **Reference state.** `data/tickets.csv` and the fixed split. The 1,000 test tickets stay closed in this lab.
#
# **Tasks**
# - [ ] 1 · One model, five different splits: how much the score moves (5')
# - [ ] 2 · Five folds by hand for one model (6')
# - [ ] 3 · The baseline and three models over the same five folds (7')
# - [ ] 4 · The results table: mean, spread and the chosen model (4')
# - [ ] 5 · Is the gap larger than the spread? One line (3')
# - [ ] ✱ Stretch · A small neural network in the same pipeline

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

train, val, test = U.split()
work = pd.concat([train, val], ignore_index=True)       # 4,000 tickets to work with; the test set stays closed
X, y = U.matrix(work), work.second_visit
print(f"{len(work):,} tickets to work with, {len(test):,} test tickets left closed")

# %% [markdown]
# **The score of today: AUC.** Take one ticket that needed a second visit and one that did not. AUC is how often
# the model gives the first one the higher probability. 0.5 is a coin; 1.0 is a perfect ranking. It does not
# depend on a threshold, so it compares models before anyone has chosen one.
#
# ## 1 · One model, five splits (5')
#
# ✏️ **Exercise** · Write `one_split_auc(seed)`: split `X, y` into 75% training and 25% validation with
# `train_test_split(..., random_state=seed, stratify=y)`, fit `logistic()` on the training part and return the
# AUC on the validation part.

# %%
def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def one_split_auc(seed: int) -> float:
    # BEGIN SOLUTION
    X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = logistic().fit(X_a, y_a)
    return float(roc_auc_score(y_b, model.predict_proba(X_b)[:, 1]))
    # END SOLUTION


# %%
try:
    five_splits = [one_split_auc(seed) for seed in range(5)]
except NotImplementedError:
    five_splits = U.reference("d2_1_five_splits")
U.keep("d2_1_five_splits", five_splits)
print("AUC of the same model on five splits:", np.round(five_splits, 3))
print(f"lowest {min(five_splits):.3f}, highest {max(five_splits):.3f}")
U.check(max(five_splits) - min(five_splits) > 0.01, "the same model, the same data: the score moves by more than 0.01")

# %% [markdown]
# 🔍 **Look at** the range. Nothing changed but the split. A difference between two models that is smaller than
# this range may be the split talking.
#
# ## 2 · Five folds by hand (6')
#
# Cut the tickets into five parts (**folds**). Train on four, validate on the fifth, and rotate, so every ticket
# is validation data exactly once.
#
# ✏️ **Exercise** · Write `five_fold_auc(make_model)`: loop over `folds.split(X, y)`, fit a fresh model on the
# training rows of each fold and return the list of the five validation AUCs.

# %%
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=U.SEED)


def five_fold_auc(make_model) -> list[float]:
    # BEGIN SOLUTION
    scores = []
    for train_rows, val_rows in folds.split(X, y):
        model = make_model().fit(X.iloc[train_rows], y.iloc[train_rows])
        scores.append(float(roc_auc_score(y.iloc[val_rows], model.predict_proba(X.iloc[val_rows])[:, 1])))
    return scores
    # END SOLUTION


# %%
try:
    by_hand = five_fold_auc(logistic)
except NotImplementedError:
    by_hand = U.reference("d2_1_by_hand")
U.keep("d2_1_by_hand", by_hand)
print("logistic regression, five folds:", np.round(by_hand, 3), "mean", round(float(np.mean(by_hand)), 3))
same = cross_val_score(logistic(), X, y, cv=folds, scoring="roc_auc")
U.check(np.allclose(by_hand, same, atol=1e-6), "the loop gives the same five numbers as cross_val_score")

# %% [markdown]
# `cross_val_score` is the loop you wrote. Because the scaler is inside the pipeline, it is fitted again on the
# four training folds each time: the validation fold never leaks into it.
#
# ## 3 · The baseline and three models (7')
#
# ✏️ **Exercise** · Write `compare(models)`: for a dict `name -> model`, a DataFrame with one row per model and the
# five fold AUCs as columns `fold 1` to `fold 5` (use `cross_val_score` with `cv=folds` and
# `scoring="roc_auc"`).

# %%
models = {
    "baseline": DummyClassifier(strategy="prior"),
    "logistic regression": logistic(),
    "tree, depth 4": DecisionTreeClassifier(max_depth=4, random_state=U.SEED),
    "random forest": RandomForestClassifier(n_estimators=U.pick(200, 60), min_samples_leaf=5, random_state=U.SEED),
}


def compare(models: dict) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = {name: cross_val_score(model, X, y, cv=folds, scoring="roc_auc") for name, model in models.items()}
    return pd.DataFrame(rows, index=[f"fold {i}" for i in range(1, 6)]).T
    # END SOLUTION


# %%
try:
    per_fold = compare(models)
except NotImplementedError:
    per_fold = U.reference("d2_1_per_fold")
U.keep("d2_1_per_fold", per_fold)
print(per_fold.round(3))
U.check(abs(per_fold.loc["baseline"].mean() - 0.5) < 1e-9, "a model that knows nothing has AUC 0.5")

# %% [markdown]
# A random forest is many trees, each trained on a random part of the tickets, voting together. One deep tree
# overfits; the average of two hundred different ones overfits far less.
#
# ## 4 · The results table (4')
#
# ✏️ **Exercise** · Write `summarise(per_fold)`: the columns `mean`, `std`, `min` and `max` over the five folds,
# sorted from the highest mean to the lowest.

# %%
def summarise(per_fold: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    table = pd.DataFrame({"mean": per_fold.mean(axis=1), "std": per_fold.std(axis=1),
                          "min": per_fold.min(axis=1), "max": per_fold.max(axis=1)})
    return table.sort_values("mean", ascending=False)
    # END SOLUTION


# %%
try:
    table = summarise(per_fold)
except NotImplementedError:
    table = U.reference("d2_1_table")
U.keep("d2_1_table", table)
print(table.round(3))
chosen, runner_up = table.index[0], table.index[1]
gap = float(table["mean"].iloc[0] - table["mean"].iloc[1])
wins = int((per_fold.loc[chosen] > per_fold.loc[runner_up]).sum())
U.keep("d2_1_choice", {"chosen": chosen, "runner_up": runner_up, "gap": gap, "wins": wins})
print(f"highest mean: {chosen}; next: {runner_up}; gap {gap:.3f}; {chosen} is ahead in {wins} of 5 folds")
U.check(table.index[-1] == "baseline", "every model beats the baseline in every fold")

# %% [markdown]
# ## 5 · Is the gap larger than the spread? (3')
#
# ✏️ **Exercise** · Write one line for the head of after-sales: the model you would take forward, its mean and spread, and whether
# the gap to the next model is larger than the spread over folds.

# %%
def one_line() -> str:
    # BEGIN SOLUTION
    m, s = table.loc[chosen, "mean"], table.loc[chosen, "std"]
    verdict = "larger than" if gap > s else "no larger than"
    return (f"Take the {chosen} forward: AUC {m:.3f} over five folds (spread {s:.3f}). The gap to the "
            f"{runner_up} is {gap:.3f}, {verdict} the spread, and the {chosen} is ahead in {wins} of 5 folds.")
    # END SOLUTION


# %%
try:
    line = one_line()
except NotImplementedError:
    line = U.reference("d2_1_line")
U.keep("d2_1_line", line)
print(line)
U.check(chosen in line and "fold" in line, "the line names the model and the folds")
U.save("D2_1_results.md", "# Lab 2.1 results (AUC over five folds)\n\n" + per_fold.round(3).to_markdown() + "\n\n"
       + table.round(3).to_markdown() + "\n\n" + line + "\n")

# %% [markdown]
# ## ✱ Stretch · A small neural network
#
# `from sklearn.neural_network import MLPClassifier`. Add
# `make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=U.SEED))` to
# `models` and run the comparison again. A neural network is many weighted sums stacked; it is fitted by the same
# loss reduction as the line of Lab 1.1. Does it beat the logistic regression by more than the spread?

# %% [markdown]
# ## Checkpoint
#
# 1. Why five scores and not one? <details><summary>Answer</summary>One split is one draw. Five folds show how
#    much the score depends on which tickets happened to be held out.</details>
# 2. Model A has mean AUC 0.781 and model B 0.778, each with a spread of 0.015. Which is better?
#    <details><summary>Answer</summary>The data cannot tell. Choose on other grounds: the simpler one, the one
#    that can be explained, the cheaper one to run.</details>
# 3. The test set was not used here. When is it opened? <details><summary>Answer</summary>Once, after the model
#    and the threshold are chosen, for the number that goes into the report.</details>
#
# **Carry forward.** `artifacts/D2_1_results.md` is the results table of outcome 2. Lab 2.2 starts from a
# different file, the leaky export.
