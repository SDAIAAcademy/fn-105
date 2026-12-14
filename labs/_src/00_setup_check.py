# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Setup check
#
# Run this once before Day 2. It imports every library the labs use, reads one data file, fetches the
# tokeniser's vocabulary file, reads one logged run and, if you have set a key, calls the hosted model once.
# Nothing downloads a model.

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

# %%
import appliances as U

tickets = U.tickets()
print(f"{len(tickets):,} tickets, {tickets.second_visit.mean():.1%} with a second visit")
U.check(len(tickets) == 5000, "the ticket data are in place")

# %%
try:
    n = U.count_tokens("The standard warranty lasts 24 months.")
    print("tokeniser", U.TOKENIZER_REPO, "→", n, "tokens")
    tokeniser_ok = True
except Exception as err:        # a blocked network: the labs then use the second tokeniser
    print("the model's tokeniser file could not be fetched:", type(err).__name__)
    print("tiktoken →", U.count_tokens("The standard warranty lasts 24 months.", "o200k"), "tokens")
    tokeniser_ok = False

# %%
run = U.find_run("d2_4", "next/en-1")
print("a supplied logged run:", run["case"], "·", run["source"], "·", run["answer"])
U.check(run is not None, "the supplied logged runs are in place")

# %% [markdown]
# **The hosted model.** Put a free key in `labs/.env` (copy `.env.example`), or in Colab's Secrets panel as
# `LLM_API_KEY`. Without a key the language model labs still run: they read the supplied logged runs and skip
# the few live calls.

# %%
if U.has_key():
    try:
        out = U.call_model([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=200)
        print("hosted model", out["model"], "answered:", out["answer"][:60])
    except RuntimeError as err:
        print("the hosted model did not answer:", err)
else:
    print("no key set: live calls will be skipped")
U.check(not missing, "ready for the labs" + ("" if tokeniser_ok else " (with the second tokeniser)"))
