# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.6", "matplotlib>=3.9", "tabulate>=0.9", "tokenizers>=0.21", "tiktoken>=0.9", "httpx>=0.28"]
# ///
# %% [markdown]
# # Lab 2.4 · Tokens and next-token probabilities
#
# Day 2 · Session 4 (Tokens and next-token prediction) · 25 min.
#
# The after-sales service of a home-appliance retailer (the case organisation) is considering a small open-weight
# language model as its warranty assistant. Before anyone asks it a question, you look at what it reads and what it
# produces: you split the warranty policy into tokens in English and in Arabic, count them, and read the
# probabilities the model gives to the next token.
#
# **AI policy: AI-tutor.** Here the language model is the object you measure, not a source of answers.
#
# **Reference state.** `data/warranty/parallel.json` (sixteen clauses in both languages) and the logged runs in
# `data/runs/d2_4.jsonl`. The tokeniser is the vocabulary file of the hosted model (a few megabytes, fetched
# once); no model is downloaded.
#
# **Tasks**
# - [ ] 1 · Tokenise one English and one Arabic sentence (5')
# - [ ] 2 · Token counts for sixteen parallel clauses (6')
# - [ ] 3 · Diacritics and tokens (4')
# - [ ] 4 · Read next-token probabilities from six logged runs (6')
# - [ ] 5 · One live run of your own sentence, logged (4')
# - [ ] ✱ Stretch · The same clauses with a second tokeniser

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
import re
import numpy as np
import pandas as pd
import appliances as U

clauses = pd.DataFrame(U.js("warranty/parallel"))
print(clauses.head(3).to_string())

# %% [markdown]
# ## 1 · Two sentences as tokens (5')
#
# A language model never sees letters or words. A **tokeniser** cuts the text into pieces from a fixed
# vocabulary, and the model reads the pieces.

# %%
english = clauses.en[2]      # clause 2.2
arabic = clauses.ar[2]
print(english)
print(U.tokens(english))
print(arabic)
print(U.tokens(arabic))

# %% [markdown]
# ✏️ **Exercise** · Write `tokens_per_word(text)`: the number of tokens divided by the number of words (split on
# spaces).

# %%
def tokens_per_word(text: str) -> float:
    # BEGIN SOLUTION
    return U.count_tokens(text) / len(text.split())
    # END SOLUTION


# %%
try:
    tpw = {"en": tokens_per_word(english), "ar": tokens_per_word(arabic)}
except NotImplementedError:
    tpw = U.reference("d2_4_tpw")
U.keep("d2_4_tpw", tpw)
print({k: round(v, 2) for k, v in tpw.items()})
U.check(tpw["ar"] > tpw["en"], "the Arabic sentence needs more tokens per word than the English one")

# %% [markdown]
# 🔍 **Look at** where the Arabic words are cut. An Arabic word often carries an article, a preposition and a
# pronoun in one written word, and this vocabulary holds fewer whole Arabic words than English ones, so Arabic
# words are cut into more pieces.
#
# ## 2 · Sixteen parallel clauses (6')
#
# ✏️ **Exercise** · Write `count_table(clauses)`: for each clause the columns `en_words`, `ar_words`, `en_tokens`
# and `ar_tokens`, indexed by clause number.

# %%
def count_table(clauses: pd.DataFrame) -> pd.DataFrame:
    # BEGIN SOLUTION
    return pd.DataFrame({
        "en_words": clauses.en.map(lambda s: len(s.split())).to_numpy(),
        "ar_words": clauses.ar.map(lambda s: len(s.split())).to_numpy(),
        "en_tokens": clauses.en.map(U.count_tokens).to_numpy(),
        "ar_tokens": clauses.ar.map(U.count_tokens).to_numpy(),
    }, index=pd.Index(clauses.clause, name="clause"))
    # END SOLUTION


# %%
try:
    counts = count_table(clauses)
except NotImplementedError:
    counts = U.reference("d2_4_counts")
U.keep("d2_4_counts", counts)
print(counts.T.to_string())
totals = counts.sum()
summary = {"en_words": int(totals.en_words), "ar_words": int(totals.ar_words), "en_tokens": int(totals.en_tokens),
           "ar_tokens": int(totals.ar_tokens),
           "en_tokens_per_word": round(float(totals.en_tokens / totals.en_words), 2),
           "ar_tokens_per_word": round(float(totals.ar_tokens / totals.ar_words), 2),
           "ar_over_en_tokens": round(float(totals.ar_tokens / totals.en_tokens), 2)}
U.keep("d2_4_summary", summary)
print(summary)
U.check(totals.ar_words < totals.en_words and totals.ar_tokens > totals.en_tokens,
        "the Arabic policy has fewer words and more tokens than the English one")

# %% [markdown]
# The same policy is shorter in Arabic words and longer in tokens. Everything a model is limited by or charged
# for is counted in tokens: the length of its context, its speed, its price.
#
# ## 3 · Diacritics (4')
#
# Clause 2.2 is written with diacritics on one word (يُغطّى). Remove them and count again.
#
# ✏️ **Exercise** · Write `strip_diacritics(text)`: the text without the Arabic diacritic marks (the characters
# from U+064B to U+0652).

# %%
def strip_diacritics(text: str) -> str:
    # BEGIN SOLUTION
    return re.sub("[\u064b-\u0652]", "", text)
    # END SOLUTION


# %%
try:
    plain = strip_diacritics(arabic)
except NotImplementedError:
    plain = re.sub("[\u064b-\u0652]", "", arabic)
diacritics = {"with": U.count_tokens(arabic), "without": U.count_tokens(plain)}
U.keep("d2_4_diacritics", diacritics)
print(diacritics)
print(U.tokens(arabic)[:6], "→", U.tokens(plain)[:6])
U.check(diacritics["without"] < diacritics["with"], "the same sentence without diacritics is fewer tokens")

# %% [markdown]
# To a reader the two spellings are one word. To the model they are different token sequences. Day 3 returns to
# this: small changes in the text are large changes in what the model sees. Normalising Arabic text is taught
# in FN-104.
#
# ## 4 · Next-token probabilities (6')
#
# Given the tokens so far, a language model outputs a probability for **every** token of its vocabulary as the
# next one. The hosted endpoint returns the most likely five when asked (`top_logprobs=5`). Six such requests
# were logged for you.

# %%
runs = U.runs("d2_4")
for _, r in runs.iterrows():
    sentence = r.prompt.split("\n\n")[-1]
    print(f"{r.case:10s} {sentence!r}")
    print("          ", "  ".join(f"{t['token']!r} {t['p']:.2f}" for t in r.top))

# %% [markdown]
# ✏️ **Exercise** · Write `top_probability(run)`: the probability of the most likely next token of one run (a row
# of `runs`; its `top` field is a list of `{"token", "p"}`).

# %%
def top_probability(run) -> float:
    # BEGIN SOLUTION
    return float(max(t["p"] for t in run["top"]))
    # END SOLUTION


# %%
try:
    confidence = {r.case: top_probability(r) for _, r in runs.iterrows() if r.case.startswith("next/") and len(r.top)}
except NotImplementedError:
    confidence = U.reference("d2_4_confidence")
U.keep("d2_4_confidence", confidence)
print(pd.Series(confidence).round(2))
most_open = min(confidence, key=confidence.get)
print("the most open continuation:", most_open)
U.check(max(confidence.values()) > 0.85 and min(confidence.values()) < 0.4,
        "one continuation is nearly certain and one is wide open")

# %% [markdown]
# 🔍 **Look at** the two extremes. After "The standard warranty lasts 24" almost all the probability sits on one
# token. After "The most common fault in a home appliance is" it is spread thin: many continuations are
# plausible, and which one you get is decided by sampling, tomorrow's first session.
#
# ## 5 · One live run of your own (4')
#
# Write the start of a sentence about a repair and ask the hosted model for its next-token probabilities. The
# run is written to `labs/runs/d2_4.jsonl` with its seed and the moment it ran. Without a key the cell says so
# and the lab is complete without it.

# %%
MY_SENTENCE = "The technician replaced the"
own = U.fresh("d2_4", "next/own-1", U.next_token_messages(MY_SENTENCE), temperature=0.0, seed=1, max_tokens=200,
              top_logprobs=5)
if own is not None:
    print(own["source"], own["model"], own["logged_at"])
    print("  ".join(f"{t['token']!r} {t['p']:.2f}" for t in own["top"]) or own["answer"])

sheet = (f"# Behaviour sheet, part 1 (Lab 2.4)\n\n- The Arabic policy has {summary['ar_words']} words and "
         f"{summary['ar_tokens']} tokens; the English one {summary['en_words']} words and {summary['en_tokens']} "
         f"tokens (data/warranty/parallel.json, tokeniser {U.TOKENIZER_REPO}).\n- The most likely next token after "
         f"'The standard warranty lasts 24' has probability {confidence['next/en-1']:.2f} (run next/en-1); after "
         f"'The most common fault in a home appliance is' it has {confidence['next/en-4']:.2f} (run next/en-4).\n")
U.save("D2_4_behaviour_sheet.md", sheet)

# %% [markdown]
# ## ✱ Stretch · A second tokeniser
#
# `U.count_tokens(text, "o200k")` counts with another open vocabulary. Rebuild the table of task 2 with it. The
# counts differ, the direction does not. Why can you not compare the token counts of two models directly?

# %% [markdown]
# ## Checkpoint
#
# 1. A context window of 8,000 tokens holds how many words? <details><summary>Answer</summary>It depends on the
#    language and the tokeniser: with this tokeniser, fewer Arabic words than English words.</details>
# 2. The model gives " months" a probability of 0.91. Does it "know" the warranty is 24 months?
#    <details><summary>Answer</summary>It predicts that " months" is the likely next token after that text. That
#    is a statement about text, not about the retailer's policy; Day 3 measures the difference.</details>
# 3. Why log the run and not just read the screen? <details><summary>Answer</summary>A claim about a model's
#    behaviour must point to a run someone else can read: prompt, seed, settings, output.</details>
#
# **Carry forward.** `artifacts/D2_4_behaviour_sheet.md` is the first part of the behaviour sheet of outcome 5.
