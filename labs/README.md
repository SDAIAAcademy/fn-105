# How Machine Learning and Language Models Work: labs

Hands-on notebooks for the SDAIA Academy course **FN-105 How Machine Learning and Language Models Work (كيف يعمل تعلّم الآلة والنماذج اللغوية)**. Every lab works on the after-sales service of a fictional home-appliance retailer (the case organisation): 5,000 synthetic repair tickets, **the second-visit model** that predicts which tickets need a second visit, and **the warranty assistant**, a small open-weight language model measured on the bilingual warranty policy. Each lab starts from a supplied reference state, so none depends on an earlier one.

A laptop processor or a Colab CPU runtime is enough. Nothing downloads a model.

## Quick start

**Google Colab.** Open a notebook from the course page; its first cell clones this repository and installs `requirements-colab.txt`. For the language model labs add your key in the Secrets panel as `LLM_API_KEY` and turn on notebook access.

**Locally.**
```bash
git clone https://github.com/SDAIAAcademy/fn-105
cd fn-105/labs
cp .env.example .env           # then paste your key into .env (needed from Day 2 session 4 only)
uv sync                        # creates the environment from pyproject.toml (uv.lock pins every version)
uv run jupyter lab
```

**Before Day 1** work through `00_prework_dataframes.ipynb` (about two hours with the reading): it loads the tickets into a dataframe, computes proportions and ends in an entry quiz of six questions. **Before Day 2** run `00_setup_check.ipynb` once.

## The hosted model

The language model labs (2.4, 3.1, 3.2, 3.3) measure a small open-weight model through a free hosted endpoint with a chat-completions API that returns token probabilities.

| Setting (`.env`) | Default | Notes |
|---|---|---|
| `LLM_API_KEY` | none | a free key from the endpoint; `OPENROUTER_API_KEY` is read too |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | any endpoint with the same API shape |
| `LLM_MODEL` | `liquid/lfm-3-1.7b:free` | a small open-weight model listed as free with `logprobs` support; choose another from the endpoint's model list if it is withdrawn or busy |
| `FN105_TOKENIZER` | `LiquidAI/LFM3-1.7B` | the public model page the tokeniser's vocabulary file is fetched from (a few megabytes; not a model) |
| `FN105_QUICK` | `0` | `1` uses smaller forests so every solution runs in seconds |

Free tiers limit requests per minute and per day (see the endpoint's [rate limits](https://openrouter.ai/docs/api-reference/limits)). The labs are built for that: each one **reads logged runs supplied with the course** (`data/runs/`) and adds a handful of live calls, which are written with their seed and the moment they ran to `labs/runs/`. Send only the synthetic texts of the course to the endpoint: its listing says prompts may be retained by the provider. Which real data may be sent to a hosted model is the subject of FN-106.

**The supplied logged runs of this edition are a stand-in.** No working key was available when the course was built, so `data/runs/*.jsonl` was written by a script (`_tools/make_runs.py`), not by a model. Every record says `"source": "stand-in"`, and the notebooks print a notice when they read them. The stand-in shows the method; its numbers are not measurements of any model. A trainer with a key replaces them with `uv run python _tools/make_runs.py --live` (about 190 requests) and then updates the slides and the answer key, as `solutions/answer_key.md` describes.

## Notebooks

| Day | Session | Notebook | AI policy |
|---|---|---|---|
| 0 | Pre-work | [`00_prework_dataframes.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/00_prework_dataframes.ipynb) | AI-tutor |
| 0 | Setup | [`00_setup_check.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/00_setup_check.ipynb) | |
| 1 | Learning by hand | [`D1_1_by_hand.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_1_by_hand.ipynb) | **AI-off** |
| 1 | Training and testing | [`D1_2_train_and_test.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_2_train_and_test.ipynb) | AI-tutor |
| 1 | Overfitting on purpose | [`D1_3_overfit.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_3_overfit.ipynb) | AI-tutor |
| 1 | Thresholds and the cost of errors | [`D1_4_threshold.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_4_threshold.ipynb) | AI-tutor |
| 2 | Cross-validation | [`D2_1_cross_validation.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_1_cross_validation.ipynb) | AI-tutor |
| 2 | Leakage, shown once | [`D2_2_leakage.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_2_leakage.ipynb) | **AI-off** |
| 2 | Error by subgroup | [`D2_3_subgroups.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_3_subgroups.ipynb) | AI-tutor |
| 2 | Tokens and next-token prediction | [`D2_4_tokens.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_4_tokens.ipynb) | AI-tutor |
| 3 | Sampling and variability | [`D3_1_sampling.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_1_sampling.ipynb) | AI-tutor |
| 3 | Context and recall | [`D3_2_recall.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_2_recall.ipynb) | AI-tutor |
| 3 | Fabrication and grounding | [`D3_3_grounding.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_3_grounding.ipynb) | AI-tutor |
| 3 | Reading AI evidence | [`D3_4_evidence.ipynb`](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_4_evidence.ipynb) | AI-tutor |

AI-tutor means an assistant may explain; in the language model labs the model is the object you measure, not a source of answers. The capstone is AI-full and defended live.

Exercises are marked **✏️ Exercise** and raise `NotImplementedError` until you fill them in; the cell after each one falls back on a reference result, so the rest of the notebook always runs. Complete versions are in `solutions/`. Cells marked **✱ Stretch** are optional. Self-checks print ✅ or ❌. Each lab writes its piece of evidence (a worked sheet, a results table, a leakage note, a threshold table, parts of the behaviour sheet, the evidence brief) to `artifacts/`.

Delete `artifacts/` and `runs/` before running the course's `academy check`, which reports files that git ignores under `labs/`.

The notebooks are generated from the percent-format sources in `_src/` by `_tools/py2nb.py` (`uv run python _tools/py2nb.py` from `labs/`). Edit the sources, not the notebooks.

## The case study: a home-appliance retailer's after-sales service

Synthetic and deterministic (`prepare_data.py`, seed 105); no real organisation, customer, technician or place.

| Data | File | Contents |
|---|---|---|
| Twelve tickets | `data/twelve_tickets.csv`, `data/six_new_tickets.csv` | small enough for paper (Lab 1.1); the printed sheet is `sheets/D1_1_worked_sheet.md` |
| Repair tickets | `data/tickets.csv`, `data/splits.csv` | 5,000 tickets from January 2025 to June 2026 in five regions (coded R1 to R5), and the fixed split (3,000 training, 1,000 validation, 1,000 test) |
| Reference predictions | `data/val_predictions.csv`, `data/test_predictions.csv` | the second-visit model's probabilities for the validation tickets (Lab 1.4) and for the tickets opened from 1 March 2026 (Lab 2.3) |
| Cost table | `data/cost_table.json` | SAR 70 for a prepared visit, SAR 340 for a missed second visit |
| The leaky export | `data/tickets_export.csv` | 6,489 rows with three leaks, shown and fixed in Lab 2.2 |
| Warranty policy | `data/warranty/` | sixteen clauses in English and Arabic, twenty questions (five without an answer in the policy), a product appendix of 420 lines and four facts to hide in it |
| Logged runs | `data/runs/` | the runs the language model labs read (a stand-in in this edition, see above) |
| A published claim | `data/claim/` | the launch claim of Llama 3.1 405B, an extract of its model card, the TheAgentCompany result with its 175 per-task records (`task_logs.csv`, from the public experiment logs; `_tools/fetch_claim.py` downloads them again), the dates of the benchmarks and two harness runs (Lab 3.4) |
| Reference results | `data/reference/` | the solution run's result of every exercise, for the safety nets |
| Capstone and follow-up | `capstone/`, `followup/` | installation appointments and product returns, each with one column to question |

The people, by role: the head of after-sales service (decides), the dispatch lead (owns the cost table), the warranty policy officer, the field service supervisor and the junior analyst (your role).

## Helpers: `appliances.py`

| Helper | What it does |
|---|---|
| `tickets()`, `split()`, `matrix(df)` | the tickets, the fixed split, the feature table a model reads |
| `confusion(y, flagged)`, `prior_rate(df)` | the four counts of a decision; a technician's rate from tickets of earlier days only |
| `tokens(text)`, `count_tokens(text)` | the tokens of a text with the hosted model's tokeniser (`"o200k"` for a second one) |
| `ask(lab, case, messages, …)` | a logged run: from your log, from the supplied log, or from the hosted model (then logged) |
| `fresh(…)`, `call_model(…)`, `runs(lab)` | a live run that is skipped politely without a key; one raw request; all logged runs as a table |
| `grade(answer, question)`, `verdict(answer)`, `numbers(answer)` | the grading rules of Labs 3.1 to 3.3 |
| `check`, `reference`, `save`, `pick` | self-checks, safety nets, files in `artifacts/`, quick mode |

**Windows and long folder paths.** If an import fails with "The filename or extension is too long", keep the environment in a short folder: set `UV_PROJECT_ENVIRONMENT` to a short path before `uv sync`.
