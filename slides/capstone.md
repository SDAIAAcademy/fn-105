---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.3.1"
deck: "capstone"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/slides/capstone.html"
---

# How Machine Learning and Language Models Work

## Capstone: Capstone: the modelling report and its defence

Each participant defends a modelling report and a behaviour sheet in ten minutes: six to present, four to rerun one experiment and explain a number the assessor selects

#### [capstone#title] Capstone: the modelling report and its defence

*SDAIA Academy · How Machine Learning and Language Models Work*

Capstone: Each participant defends a modelling report and a behaviour sheet in ten minutes: six to present, four to rerun one experiment and explain a number the assessor selects

Data & AI Foundations Track · 3 teaching days + capstone day · 6 min talk and demo · 4 min Q&A · FN-105

#### [capstone#agenda] How the day runs

*Capstone*

- **The brief and the last hours of work**: the report, the behaviour sheet, the README with measured results
- **Defences**: each one timed: present, then rerun one experiment
- **Review and closing**: the trainer's review, the follow-up task, what next

#### [capstone#the-brief] Two questions from a home-appliance retailer's installation service, answered with measurements

*The brief*

- **A modelling report.** Which installation appointments will be rescheduled? 4,000 synthetic appointments, a new cost table. A baseline, two models over five folds, a threshold from the costs, a leakage check, error by group.
- **A behaviour sheet.** Can one language model be trusted with warranty questions? Tokens, agreement over repeated runs, recall by position, unsupported answers. Every line cites logged runs.

> **Submitted as a public repository.** Its README reports the measured results and what each number does not show. The brief and the templates are in `labs/capstone`.

#### [capstone#rubric] The rubric

*How the repository is scored*

| Item | Value |
| --- | --- |
| Modelling and validation | 30% |
| Leakage and threshold | 25% |
| Language model behaviour sheet | 25% |
| Honesty of claims | 20% |

> **A claim without a logged number is a plan, not a result.** Every figure in the README points to a cell or a run that produced it.

#### [capstone#assessment] Three parts, and two conditions to pass

*The course mark*

- **30%** supervised AI-off check: splits, leakage, metrics, tokens, model limits
- **50%** the capstone repository, by the rubric
- **20%** the defence of one result

> **To pass.** 70% overall, and at least 60% on the AI-off check.

#### [capstone#format] 10 minutes for each defence

*Format*

- **1 · Two results · 6 minutes.** The model you chose and the threshold, then the behaviour sheet. For each: the number, how it was measured, what it does not show.
- **2 · Rerun · 2 minutes.** The assessor names one experiment. You rerun it from your repository on this screen.
- **3 · One number · 2 minutes.** The assessor selects a number from your README. You explain where it comes from and what would change it.

> **Authenticity.** Run logs with seeds and the moment of each run are in the repository. A number that cannot be rerun or explained does not count.

#### [capstone#running-order] Who defends when

*Running order*

| # | Participant | Repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final check · 20 minutes

*Before the first defence*

Open your repository on this screen, rerun one cell, and read your README as a stranger would.

#### [capstone#now-presenting] Two results

*Now defending*

##### Rerun and one number

#### [capstone#review] What the defences showed

*Trainer review*

- **Strongest patterns.** What several repositories got right.
- **Common gaps.** What most would fix next.
- **One surprise.** Something nobody expected.

#### [capstone#what-next] Keep going

*After the course*

- **The follow-up task:** repeat the modelling report on the product returns dataset in `labs/followup` and add its results table to your repository
- **Next in the foundations:** FN-106 Responsible Data and AI Practice in the Kingdom decides which data may reach a hosted model
- **Then the tracks:** AE-203 Building Applications on Language Models starts from today's tokens, context and logged runs

#### [capstone#thanks] Thank you

*SDAIA Academy*

How Machine Learning and Language Models Work
