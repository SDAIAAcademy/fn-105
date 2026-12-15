# Capstone · A modelling report and a behaviour sheet

How Machine Learning and Language Models Work (FN-105) · individual work · AI policy: **AI-full**, defended live.

The home-appliance retailer of the course (the case organisation) also installs what it sells. An installation
appointment that has to be **rescheduled** costs the service a trip and the customer a day. The dispatch lead asks whether rescheduled appointments can be
predicted when the appointment is booked, and the head of after-sales asks whether one language model can be trusted with
warranty questions. You answer both with measured results.

## What you submit

A link to a **public GitHub repository** with:

| Part | File | What it holds |
|---|---|---|
| Modelling report | `report.ipynb` | On `installations.csv`: a baseline, two models compared over five folds with the spread, a threshold chosen from the cost table, a leakage check, error by region and appliance, and who a wrong prediction affects |
| Behaviour sheet | `behaviour_sheet.md` | For one language model on the warranty policy: tokens in Arabic and English, agreement over repeated runs, recall by position, unsupported answers with and without the policy. Every line cites logged runs |
| Run logs | `runs/*.jsonl` | Every model run behind the behaviour sheet, with its seed and the moment it ran |
| README | `README.md` | The measured results in one table, the limits of each number, and how to rerun everything |

`starter/` holds a README template and a behaviour-sheet template. Copy `installations.csv`, `cost_table.json`
and the helper module `appliances.py` with the `data/warranty/` folder into your repository.

If you have not used a public repository before: create an empty public repository on GitHub in the browser,
choose "uploading an existing file", and drag your files in. Version control itself is the subject of FN-102.

## The data

`installations.csv`: 4,000 synthetic installation appointments with the columns of the repair tickets, the label
`rescheduled`, and one more column that came with the export. Treat the export as you treated the contractor's
pipeline on Day 2: read every column and ask when it was recorded.

`cost_table.json`: a prepared appointment (a second installer and a site call the day before) costs SAR 45; a
rescheduled appointment that was not prepared costs SAR 260.

## The rubric

| Criterion | Weight | Full marks look like |
|---|---|---|
| Modelling and validation | 30 | A baseline, two models, five folds with the spread, a choice justified against the spread, the test set opened once |
| Leakage and threshold | 25 | Every column checked for when it is known, the score before and after each fix, a threshold table with the chosen threshold and its expected cost |
| Language model behaviour sheet | 25 | Four measured behaviours, each with counts and cited runs; the grading rule checked by eye |
| Honesty of claims | 20 | The README says what each number supports and what it does not; subgroup errors and small counts are stated; nothing is claimed that the logs do not show |

## The defence · 10 minutes

Six minutes: present the two headline results and their limits. Four minutes: **rerun one experiment** from your
repository on this screen and explain a number the assessor selects. A number you cannot rerun or explain does
not count towards the mark.

## Assessment of the course

| Component | Weight |
|---|---|
| Supervised AI-off check: scenario items on splits, leakage, metrics, tokens and model limits | 30% |
| Capstone repository (the rubric above) | 50% |
| Defence of one result | 20% |

Passing: 70% overall and at least 60% on the AI-off check.

## The follow-up task

Within the tracked follow-up period, repeat the modelling report on a second dataset, `../followup/returns.csv`
(4,000 synthetic product returns, label `returned`, again with one column that must be questioned), and add its
results table to your repository.
