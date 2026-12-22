# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 1.3 · Overfit on purpose
#
# Day 1 · Session 3 (Overfitting on purpose) · 25 min.
#
# You let a decision tree grow deeper one step at a time and watch two scores: on the tickets it trains on and
# on validation tickets it never sees. One curve keeps rising. The other turns. You choose the depth at the
# turn, and only then open the test set, once.
#
# **AI policy: AI-tutor.** An assistant may explain a plot call; the reading of the curves is yours.
#
# **Reference state.** `data/tickets.csv` and the fixed split. Nothing from Labs 1.1 or 1.2.
#
# **Tasks**
# - [ ] 1 · Two trees: one question deep, and as deep as it wants (5')
# - [ ] 2 · Training and validation accuracy for depths 1 to 20 (7')
# - [ ] 3 · Plot the two curves (5')
# - [ ] 4 · Choose the depth on validation, then open the test set once (4')
# - [ ] 5 · A learning curve: more tickets, same depth (4')
# - [ ] ✱ Stretch · Limit the leaf size in place of the depth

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
from sklearn.tree import DecisionTreeClassifier

train, val, test = U.split()
X_train, y_train = U.matrix(train), train.second_visit
X_val, y_val = U.matrix(val), val.second_visit
X_test, y_test = U.matrix(test), test.second_visit
base = float((y_val == 0).mean())
print(f"validation baseline (always 'no second visit'): {base:.1%}")

# %% [markdown]
# ## 1 · Two trees (5')
#
# ✏️ **Exercise** · Write `tree_scores(depth)`: fit a `DecisionTreeClassifier(max_depth=depth,
# random_state=U.SEED)` on the training tickets and return its accuracy on training and on validation.
# `depth=None` lets the tree grow until every training ticket is classified.

# %%
def tree_scores(depth) -> tuple[float, float]:
    # BEGIN SOLUTION
    tree = DecisionTreeClassifier(max_depth=depth, random_state=U.SEED).fit(X_train, y_train)
    return float(tree.score(X_train, y_train)), float(tree.score(X_val, y_val))
    # END SOLUTION


# %%
try:
    shallow, deep = tree_scores(1), tree_scores(None)
except NotImplementedError:
    shallow, deep = U.reference("d1_3_two_trees")
U.keep("d1_3_two_trees", [shallow, deep])
print(f"depth 1:     training {shallow[0]:.1%}, validation {shallow[1]:.1%}")
print(f"no limit:    training {deep[0]:.1%}, validation {deep[1]:.1%}")
U.check(deep[0] > 0.99 and deep[1] < base, "the unlimited tree is perfect on training and below the baseline on validation")

# %% [markdown]
# 🔍 **Look at** the second line. The tree that scores 100% on its own tickets is worse on new tickets than a
# rule with no model. It has learnt the training tickets, noise included. That is **overfitting**.
#
# ## 2 · Depths 1 to 20 (7')
#
# ✏️ **Exercise** · Write `depth_curve(depths)`: a DataFrame indexed by depth with the columns `train` and
# `validation`.

# %%
def depth_curve(depths) -> pd.DataFrame:
    # BEGIN SOLUTION
    rows = [tree_scores(d) for d in depths]
    return pd.DataFrame(rows, index=pd.Index(list(depths), name="depth"), columns=["train", "validation"])
    # END SOLUTION


# %%
depths = range(1, 21)
try:
    curve = depth_curve(depths)
except NotImplementedError:
    curve = U.reference("d1_3_curve")
    curve.index.name = "depth"
U.keep("d1_3_curve", curve)
print((curve * 100).round(1).T.to_string())
U.check(curve.train.is_monotonic_increasing, "training accuracy never falls as the tree gets deeper")

# %% [markdown]
# ## 3 · The two curves (5')

# %%
plt = U.style()
fig, ax = plt.subplots()
ax.plot(curve.index, curve.train, marker="o", label="training")
ax.plot(curve.index, curve.validation, marker="o", label="validation")
ax.axhline(base, linestyle="--", color="grey", label="baseline")
ax.set_xlabel("tree depth"); ax.set_ylabel("accuracy"); ax.set_xticks(list(curve.index)[::2]); ax.legend()
U.ART.mkdir(exist_ok=True)
fig.savefig(U.ART / "D1_3_depth_curves.png", dpi=120, bbox_inches="tight")
print("wrote artifacts/D1_3_depth_curves.png")

# %% [markdown]
# 🔍 **Look at** three zones. On the left both curves are low: the tree is too simple (**underfitting**). In the
# middle validation peaks. On the right the curves separate: the gap between them is the overfitting.
#
# ## 4 · Choose on validation, then open the test set once (4')
#
# ✏️ **Exercise** · Write `choose_depth(curve)`: the depth with the highest validation accuracy (the smallest
# such depth if two tie).

# %%
def choose_depth(curve: pd.DataFrame) -> int:
    # BEGIN SOLUTION
    return int(curve.validation.idxmax())
    # END SOLUTION


# %%
try:
    best_depth = choose_depth(curve)
except NotImplementedError:
    best_depth = U.reference("d1_3_best_depth")
U.keep("d1_3_best_depth", best_depth)
final = DecisionTreeClassifier(max_depth=best_depth, random_state=U.SEED).fit(X_train, y_train)
test_score = float(final.score(X_test, y_test))
U.keep("d1_3_test", test_score)
print(f"chosen depth {best_depth}: validation {curve.validation[best_depth]:.1%}, test {test_score:.1%}")
U.check(2 <= best_depth <= 8, "the chosen depth is a shallow one")

# %% [markdown]
# The validation score of the chosen depth is slightly flattering: you picked the depth *because* its validation
# score was the highest of twenty. The test score has no such advantage, as long as you look at it once and
# change nothing afterwards. If you did Lab 1.2: this is the score it kept closed.
#
# ## 5 · A learning curve (4')
#
# The other way to shrink the gap is more data. Keep the depth at 8 and give the tree 200, 500, 1,000, 2,000 and
# all 3,000 training tickets.

# %%
sizes = [200, 500, 1000, 2000, len(train)]
rows = []
for n in sizes:
    t = DecisionTreeClassifier(max_depth=8, random_state=U.SEED).fit(X_train[:n], y_train[:n])
    rows.append((float(t.score(X_train[:n], y_train[:n])), float(t.score(X_val, y_val))))
learning = pd.DataFrame(rows, index=pd.Index(sizes, name="training tickets"), columns=["train", "validation"])
U.keep("d1_3_learning", learning)
print((learning * 100).round(1))
U.check(learning.train.iloc[0] - learning.validation.iloc[0] > learning.train.iloc[-1] - learning.validation.iloc[-1],
        "the gap between training and validation is smaller with 3,000 tickets than with 200")
U.save("D1_3_curves.md", "# Lab 1.3\n\n" + (curve * 100).round(1).to_markdown() + f"\n\nChosen depth {best_depth}, "
       f"test accuracy {test_score:.1%}.\n\n" + (learning * 100).round(1).to_markdown() + "\n")

# %% [markdown]
# ## ✱ Stretch · Limit the leaf size
#
# Depth is one brake. Another is `min_samples_leaf`: a leaf must hold at least that many training tickets. Fit
# an unlimited-depth tree with `min_samples_leaf` of 1, 5, 20, 50 and 200 and find the validation peak. Is it
# higher than the peak over depths?

# %% [markdown]
# ## Checkpoint
#
# 1. Training accuracy 99.7%, validation 71%. What happened? <details><summary>Answer</summary>The model
#    memorised the training tickets. Its real quality is the validation number, which here is below the
#    baseline.</details>
# 2. Why not choose the depth on the test set? <details><summary>Answer</summary>Then the test score would be
#    the best of twenty tries, an optimistic number, and no clean data would be left to tell you so.</details>
# 3. A colleague reran the lab, saw a low test score and tried five more depths until the test score rose. What
#    is the test score worth now? <details><summary>Answer</summary>It has become a second validation score. An
#    honest estimate needs tickets that took no part in any choice.</details>
#
# **Carry forward.** `artifacts/D1_3_depth_curves.png` and `D1_3_curves.md`. Lab 1.4 starts from supplied
# validation predictions, not from this tree.
