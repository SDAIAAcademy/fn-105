# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 1.1 · Twelve tickets by hand
#
# Day 1 · Session 1 (Learning by hand) · 25 min.
#
# The junior analyst of the after-sales service of a home-appliance retailer (the case organisation) has twelve
# closed repair tickets on one sheet of paper. You make two models from them with a pencil: a nearest-neighbour rule
# that says whether a ticket will need a second visit, and a line that predicts repair minutes. Then you reproduce
# both in code and see why a perfect score on the twelve tickets says little about the next six.
#
# **AI policy: AI-off.** No assistant in this lab. The point is to do every step yourself once.
#
# **Reference state.** `data/twelve_tickets.csv` and `data/six_new_tickets.csv`. The paper part is also printed
# in `sheets/D1_1_worked_sheet.md`.
#
# **Tasks**
# - [ ] 1 · On paper: the nearest neighbour of three new tickets (6')
# - [ ] 2 · On paper: the loss of two lines on six tickets (6')
# - [ ] 3 · The nearest-neighbour rule in code (5')
# - [ ] 4 · The loss in code, and the line with the lowest loss (4')
# - [ ] 5 · Training score against new tickets, in two sentences (4')
# - [ ] ✱ Stretch · Three neighbours in place of one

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

twelve = U.csv("twelve_tickets")
new = U.csv("six_new_tickets")
print(twelve.to_string(index=False))

# %% [markdown]
# Each ticket has two **features** (the appliance's age in years, and the visits it had in the last 12 months),
# one **label** (`second_visit`: 1 when the repair needed a second visit) and one number to predict
# (`repair_minutes`).
#
# ## 1 · On paper: the nearest neighbour (6')
#
# The rule: *a new ticket gets the label of the closest old ticket*. Closeness is the squared distance
# `(age difference)² + (visits difference)²`.
#
# | New ticket | age_years | prior_visits |
# |---|---|---|
# | N1 | 1 | 1 |
# | N2 | 4 | 2 |
# | N3 | 5 | 0 |
#
# ✏️ **Exercise** · With a pencil, find the closest of the twelve tickets for N1, N2 and N3 and write the label
# the rule gives each one.

# %%
def paper_neighbours() -> dict:
    """The label (0 or 1) the nearest-neighbour rule gives N1, N2 and N3, worked on paper."""
    # BEGIN SOLUTION
    # N1 (1,1): T01 (1,0) and T02 (2,1) are both at distance 1, both labelled 0
    # N2 (4,2): T06 (5,2) at distance 1, labelled 1
    # N3 (5,0): T05 (4,0) at distance 1, labelled 0
    return {"N1": 0, "N2": 1, "N3": 0}
    # END SOLUTION


# %%
try:
    paper = paper_neighbours()
except NotImplementedError:
    paper = U.reference("d1_1_paper")
U.keep("d1_1_paper", paper)
U.check(paper == {"N1": 0, "N2": 1, "N3": 0}, "the paper labels are N1 = 0, N2 = 1, N3 = 0")

# %% [markdown]
# ## 2 · On paper: the loss of two lines (6')
#
# The dispatch lead wants repair minutes from the appliance's age. Two candidate lines:
#
# - line A: `minutes = 30 + 5 × age_years`
# - line B: `minutes = 25 + 6 × age_years`
#
# The **loss** of a line is its mean squared error: for each ticket, the prediction minus the real minutes,
# squared; then the average.
#
# ✏️ **Exercise** · Compute the loss of each line on the first six tickets (T01 to T06) with a pencil. Round to
# one decimal.

# %%
def paper_losses() -> dict:
    """The mean squared error of line A and of line B on tickets T01 to T06, worked on paper."""
    # BEGIN SOLUTION
    # A predicts 35, 40, 40, 45, 50, 55: errors 0, 0, 10, 0, 0, -5: squares 0, 0, 100, 0, 0, 25: mean 20.8
    # B predicts 31, 37, 37, 43, 49, 55: errors -4, -3, 7, -2, -1, -5: squares 16, 9, 49, 4, 1, 25: mean 17.3
    return {"A": 20.8, "B": 17.3}
    # END SOLUTION


# %%
try:
    losses_paper = paper_losses()
except NotImplementedError:
    losses_paper = U.reference("d1_1_losses_paper")
U.keep("d1_1_losses_paper", losses_paper)
U.check(abs(losses_paper["A"] - 20.8) < 0.11 and abs(losses_paper["B"] - 17.3) < 0.11,
        "on six tickets line A has loss 20.8 and line B has loss 17.3")

# %% [markdown]
# Line B has the lower loss, so it is the better of the two **on these six tickets**. Fitting a model is this
# comparison done many times: change the numbers of the line, keep the change when the loss goes down.
#
# ## 3 · The nearest-neighbour rule in code (5')
#
# ✏️ **Exercise** · Write `nearest_label(train, age, visits)`: the label of the ticket in `train` with the smallest
# squared distance to `(age, visits)`.

# %%
def nearest_label(train: pd.DataFrame, age: float, visits: float) -> int:
    # BEGIN SOLUTION
    distance = (train.age_years - age) ** 2 + (train.prior_visits - visits) ** 2
    return int(train.second_visit[distance.idxmin()])
    # END SOLUTION


# %%
def predict_all(train, tickets):
    return [nearest_label(train, a, v) for a, v in zip(tickets.age_years, tickets.prior_visits)]


try:
    pred_new = predict_all(twelve, new)
except NotImplementedError:
    pred_new = U.reference("d1_1_pred_new")
U.keep("d1_1_pred_new", pred_new)
print("predicted:", pred_new)
print("truth:    ", new.second_visit.tolist())
U.check(pred_new[:3] == [paper["N1"], paper["N2"], paper["N3"]], "the code agrees with the paper on N1, N2, N3")

# %% [markdown]
# ## 4 · The loss in code, and the line with the lowest loss (4')
#
# ✏️ **Exercise** · Write `mse(a, b, x, y)`: the mean squared error of the line `a + b·x` against `y`.

# %%
def mse(a: float, b: float, x, y) -> float:
    # BEGIN SOLUTION
    return float(np.mean((a + b * np.asarray(x) - np.asarray(y)) ** 2))
    # END SOLUTION


# %%
x, y = twelve.age_years, twelve.repair_minutes
try:
    loss = {"A, six tickets": mse(30, 5, x[:6], y[:6]), "B, six tickets": mse(25, 6, x[:6], y[:6]),
            "A, twelve tickets": mse(30, 5, x, y), "B, twelve tickets": mse(25, 6, x, y)}
except NotImplementedError:
    loss = U.reference("d1_1_loss")
U.keep("d1_1_loss", loss)
for name, value in loss.items():
    print(f"line {name}: loss {value:.1f}")
U.check(abs(loss["A, six tickets"] - losses_paper["A"]) < 0.11, "the code agrees with the paper on line A")

slope, intercept = np.polyfit(x, y, 1)          # the line with the lowest possible loss on the twelve tickets
best = float(np.mean((intercept + slope * x - y) ** 2))
print(f"least squares: minutes = {intercept:.1f} + {slope:.2f} × age_years, loss {best:.1f}")
U.check(best <= min(loss["A, twelve tickets"], loss["B, twelve tickets"]), "no line has a lower loss on the twelve")

# %% [markdown]
# 🔍 **Look at** the two slopes: line B says 6 minutes per year of age, the least-squares line says about the
# same. In FN-103 you reached such a line by gradient descent; `polyfit` jumps to the same place with a formula.
#
# ## 5 · Training score against new tickets (4')
#
# The twelve tickets are the **training data**: the rule was made from them. Score the rule twice: on the twelve
# it was made from, and on the six it has never seen.

# %%
try:
    train_score = float(np.mean(np.array(predict_all(twelve, twelve)) == twelve.second_visit))
    new_score = float(np.mean(np.array(pred_new) == new.second_visit))
except NotImplementedError:
    train_score, new_score = U.reference("d1_1_scores")
U.keep("d1_1_scores", [train_score, new_score])
print(f"correct on the twelve training tickets: {train_score:.0%}")
print(f"correct on the six new tickets:         {new_score:.0%}")
U.check(train_score == 1.0 and new_score < 1.0, "perfect on the training tickets, not on the new ones")

# %% [markdown]
# ✏️ **Exercise** · In two sentences, explain to the dispatch lead why 100% on the twelve tickets was certain before you
# looked, and which of the two scores he should expect on next week's tickets.

# %%
def two_sentences() -> str:
    # BEGIN SOLUTION
    return ("Each training ticket is its own nearest neighbour, so the rule repeats the label it was given and "
            "scores 100% on the twelve whatever the data say. Next week's tickets are new, so expect the score "
            "on the six new tickets, and measure it on many more than six.")
    # END SOLUTION


# %%
try:
    explanation = two_sentences()
except NotImplementedError:
    explanation = U.reference("d1_1_explanation")
U.keep("d1_1_explanation", explanation)
U.check(explanation.count(".") >= 2 and "new" in explanation.lower(), "two sentences that mention new tickets")
U.save("D1_1_worked_sheet.md",
       f"# Worked sheet, Lab 1.1\n\nNearest neighbour on paper: {paper}\n\nLosses on paper: {losses_paper}\n\n"
       f"Training score {train_score:.0%}, new tickets {new_score:.0%}.\n\n{explanation}\n")

# %% [markdown]
# ## ✱ Stretch · Three neighbours in place of one
#
# Change the rule: take the three closest tickets and let them vote. Score it on the twelve and on the six. The
# training score falls below 100% and the score on the new tickets changes: which of the two rules would you
# send to the dispatch lead, and how sure can you be with six tickets?

# %% [markdown]
# ## Checkpoint
#
# 1. What does the nearest-neighbour rule "learn" from the twelve tickets? <details><summary>Answer</summary>
#    Nothing is computed in advance: it keeps the twelve tickets and looks them up. Its knowledge is the
#    examples.</details>
# 2. Line B had the lower loss on six tickets. Is it the best line? <details><summary>Answer</summary>It is the
#    better of two candidates on six tickets. The least-squares line has the lowest loss on the twelve, and none
#    of this says which line is best on new tickets.</details>
# 3. Age runs from 1 to 11 and visits from 0 to 3. Which feature decides most distances? <details><summary>
#    Answer</summary>Age, because its differences are larger. Features on different scales need rescaling before
#    distances mean much; scikit-learn's `StandardScaler` does it.</details>
#
# **Carry forward.** `artifacts/D1_1_worked_sheet.md` is the worked sheet of outcome 1. Lab 1.2 starts from the
# 5,000 tickets, not from this lab.
