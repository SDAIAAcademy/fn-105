# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Pre-work · Dataframes and an entry quiz
#
# Before Day 1 · about 2 hours with the reading · guided self-study.
#
# The course assumes that you can load a table into a dataframe and compute a proportion. This notebook walks
# through exactly that on the data of the course, the repair tickets of the after-sales service of a home-appliance
# retailer (the case organisation), and ends in an entry quiz of six questions that you answer in code. It also
# checks that your setup works.
#
# **AI policy: AI-tutor.** Ask an assistant to explain; write every line yourself.
#
# **Tasks**
# - [ ] 1 · Check the setup
# - [ ] 2 · Load the tickets and look at them
# - [ ] 3 · Select, filter and count
# - [ ] 4 · A proportion, overall and by group
# - [ ] 5 · The entry quiz: six answers in code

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
import importlib
import platform

missing = []
for name in ("numpy", "pandas", "sklearn", "matplotlib", "tabulate", "tokenizers", "tiktoken", "httpx"):
    try:
        mod = importlib.import_module(name)
        print(f"{name:12s} {getattr(mod, '__version__', '?')}")
    except ImportError:
        missing.append(name)
print("Python", platform.python_version(), "| missing:", missing or "nothing")

# %% [markdown]
# ## 2 · Load the tickets (guided)

# %%
import pandas as pd
import appliances as U

tickets = pd.read_csv(U.DATA / "tickets.csv")
print(tickets.shape)
print(tickets.dtypes)
tickets.head()

# %% [markdown]
# One row is one closed repair ticket. `second_visit` is 1 when the repair needed a second visit.
#
# ## 3 · Select, filter and count (guided)

# %%
print(tickets[["region", "appliance", "age_months"]].head(3))
old = tickets[tickets.age_months > 120]
print(len(old), "tickets for appliances older than ten years")
print(tickets.appliance.value_counts())

# %% [markdown]
# ## 4 · A proportion (guided)
#
# The mean of a column of 0s and 1s is the proportion of 1s.

# %%
print(f"{tickets.second_visit.mean():.1%} of tickets needed a second visit")
print(tickets.groupby("appliance").second_visit.mean().round(3))

# %% [markdown]
# ## 5 · The entry quiz
#
# ✏️ **Exercise** · Fill each function. The cell after it checks your six answers and prints your score. Five of
# six or better and you are ready for Day 1; otherwise work through sections 2 to 4 again, or the pandas
# [getting-started tutorials](https://pandas.pydata.org/docs/getting_started/intro_tutorials/).

# %%
def q1_rows() -> int:
    """How many tickets are in the table?"""
    # BEGIN SOLUTION
    return len(tickets)
    # END SOLUTION


def q2_region_r4() -> int:
    """How many tickets are from Region R4?"""
    # BEGIN SOLUTION
    return int((tickets.region == "R4").sum())
    # END SOLUTION


def q3_share_out_of_stock() -> float:
    """What proportion of tickets has parts_in_stock equal to 0?"""
    # BEGIN SOLUTION
    return float((tickets.parts_in_stock == 0).mean())
    # END SOLUTION


def q4_second_visit_without_stock() -> float:
    """Among the tickets with parts_in_stock equal to 0, what proportion needed a second visit?"""
    # BEGIN SOLUTION
    return float(tickets[tickets.parts_in_stock == 0].second_visit.mean())
    # END SOLUTION


def q5_region_with_highest_rate() -> str:
    """Which region has the highest proportion of second visits?"""
    # BEGIN SOLUTION
    return str(tickets.groupby("region").second_visit.mean().idxmax())
    # END SOLUTION


def q6_median_age_of_fridges() -> float:
    """What is the median age in months of the fridges?"""
    # BEGIN SOLUTION
    return float(tickets[tickets.appliance == "fridge"].age_months.median())
    # END SOLUTION


# %%
key = U.reference("prework_quiz") if not U.WRITE_REF else None
answers, score = {}, 0
for f in (q1_rows, q2_region_r4, q3_share_out_of_stock, q4_second_visit_without_stock, q5_region_with_highest_rate,
          q6_median_age_of_fridges):
    try:
        answers[f.__name__] = f()
    except NotImplementedError:
        answers[f.__name__] = None
U.keep("prework_quiz", answers)
key = key or answers
for name, mine in answers.items():
    right = key[name]
    ok = mine is not None and (mine == right if isinstance(right, str) else abs(mine - right) < 1e-3)
    score += ok
    print(("✅" if ok else "❌"), name, "→", mine)
print(f"entry quiz: {score} of 6")
U.check(not missing, "every library of the course is installed")

# %% [markdown]
# **Next.** Read `labs/README.md` (the case study, the hosted model and its key) and run `00_setup_check.ipynb`
# once before Day 2.
