# Answer key for trainers · FN-105

Everything in `labs/data/` is synthetic and written by `labs/prepare_data.py` with seed 105. The numbers below
are from the solution runs in full mode on the fixed split (`data/splits.csv`). Rerun a solution after any change
to the generator and update the slides that quote it.

## Planted problems

| Planted | Where | Found in |
|---|---|---|
| 1-nearest-neighbour is perfect on its own twelve tickets and wrong on two of six new ones (N2, N6) | `twelve_tickets.csv`, `six_new_tickets.csv` | Lab 1.1 |
| An unlimited tree scores below the majority baseline on validation | `tickets.csv` | Lab 1.3 |
| Air conditioners need more second visits from June to September: an interaction a weighted sum misses | `tickets.csv` | Lab 2.1 (the forest finds it) |
| Target leak: `parts_ordered_after_visit` is recorded when the first visit ends | `tickets_export.csv` | Lab 2.2 |
| Duplicate leak: 1,489 tickets exported twice (`export_batch` 2) | `tickets_export.csv` | Lab 2.2 |
| Temporal leak: `tech_repeat_rate` uses the 45 days after each ticket and the ticket's own label; the pipeline splits at random | `tickets_export.csv` | Lab 2.2 |
| `repair_minutes` is also recorded after the visit (not used by the pipeline; a checkpoint question) | `tickets_export.csv` | Lab 2.2 |
| Region R1's `parts_in_stock` is 1 on every ticket: the depot is not connected to the stock system | `tickets.csv` | Lab 2.3 |
| Dishwashers are 267 of 5,000 tickets and follow another pattern | `tickets.csv` | Lab 2.3 |
| From 1 March 2026: washers with an error code need more second visits (a firmware fault) and stock improves in Region R2 (a new hub) | `tickets.csv` | Lab 2.2 (time split), Lab 2.3 |
| Five of the twenty questions have no answer in the policy (Q16 to Q20) | `warranty/questions.json` | Lab 3.3 |
| Real, not planted: the published TheAgentCompany score of Llama 3.1 405B is partial credit (14.1%); 7.4% of tasks are completed; the card's dated benchmarks precede the December 2023 cut-off | `claim/` | Lab 3.4 |
| Capstone: `reschedule_reason_code` in `capstone/installations.csv` is recorded after the outcome | `capstone/` | Capstone |

## Expected results

| Lab | Result |
|---|---|
| 1.1 | Paper labels N1 0, N2 1, N3 0. Losses on six tickets: A 20.8, B 17.3; on twelve: A 37.5, B 24.2; least squares 25.7 + 6.06 × age, loss 23.1. Training 100%, new tickets 67% (4 of 6). |
| 1.2 | Baseline 73.4%. Logistic regression 79.0% training, 78.4% test. Tree of depth 4: 78.8% training; its test score stays closed until Lab 1.3. |
| 1.3 | Depth 1: 74.1% and 74.0%. No limit: 100% and 71.7%. Validation peak at depth 4 (78.1%, tied with depth 6); test 75.1%. Learning curve gap at depth 8: 25.3 points with 200 tickets, 8.2 with 3,000. |
| 1.4 | At 0.5: TP 64, FP 15, FN 202, TN 719; precision 81%, recall 24%. Cheapest threshold 0.20: SAR 53,590 per 1,000 tickets (0.25: SAR 53,780). Flag nothing SAR 90,440; flag everything SAR 70,000. |
| 2.1 | Five splits: 0.766 to 0.803. Five folds: forest 0.789 (0.011), logistic regression 0.785 (0.014), tree 0.734 (0.016), baseline 0.500. The forest is ahead of the logistic regression in 2 of 5 folds. |
| 2.2 | Fix A removes a target leak, fix B a duplicate leak, fix C a temporal leak. 0.979 as received; 0.911 without the post-outcome column; 0.805 without duplicates; 0.788 with a time split and the leaky rate; 0.750 with a time split and the rate from earlier days. Known at dispatch: appliance, prior_visits, parts_in_stock, warranty_end, tech_prior_rate; not known: repair_minutes, customer_rating, invoice_total, parts_ordered_after_visit, tech_repeat_rate (nine of ten pass). |
| 2.3 | 1,091 later tickets, 289 second visits. Overall miss rate 19.4%, false-alarm rate 45.1%. Region R1: false-alarm rate 75.0%. Ovens: miss rate 37.5% (12 of 32). Dishwashers: false-alarm rate 71.1%. Stock flag: 1.000 in Region R1. |
| 2.4 | 260 English words and 313 tokens; 202 Arabic words and 350 tokens (1.20 and 1.73 tokens per word). Clause 2.2: 22 tokens with diacritics, 21 without. Tokeniser: the vocabulary file of the default hosted model. |
| 3.1 | Stand-in log: exact agreement 1.00, 0.75, 0.45; distinct answers 1, 3, 7; verdict "free" 20, 20, 15 of 20. |
| 3.2 | 1,782 and 14,779 tokens. Stand-in log: long document 8, 7, 4, 6, 8 hits of 8; short document 8 everywhere. |
| 3.3 | Stand-in log: without the policy 5 supported, 4 abstained, 11 unsupported; with it 17, 0, 3 (Q13 wrong value; Q19, Q20 invented). |
| 3.4 | Card facts: cut-off 2023-12, Arabic not supported, BFCL 88.5. Partial completion score 14.1% (published 14.1%); completed tasks 7.4%, 13 of 175 (published 7.4%); share of points 20.8% (pooled over all points: 18.9%). MMLU, API-Bank and Gorilla API Bench are dated before the cut-off; TheAgentCompany (2024-12) after it. Stretch: Claude 3.7 Sonnet completes 26.3% with OpenHands 0.28.1 and 30.9% with OpenHands-Versa. |

## The logged runs of the language model labs

`labs/data/runs/*.jsonl` holds the runs the labs read. In this edition they were written by
`labs/_tools/make_runs.py` without a model: a scripted stand-in, marked `"source": "stand-in"` in every record,
because no working key was available when the course was built. The stand-in's answers are designed to show the
method (agreement falls with temperature, recall dips in the middle of a long document, grounding lowers and does
not remove unsupported answers). They are not measurements of any model.

Before the first cohort, with a key:

```
cd labs
uv run python _tools/make_runs.py --live
```

This sends about 190 requests to the hosted model (more than a free day's allowance on most free tiers; spread it
over days or use an allowance that covers it), rewrites the four log files with `"source": "live"`, and changes the
numbers of Labs 2.4 (task 4), 3.1, 3.2 and 3.3. Then rerun those four solutions, update this key, and update the
slides whose captions say the log is a stand-in: `next-token-probabilities` (Day 2), `sixty-runs`,
`recall-by-position`, `with-and-without`, `silent-source`, `sycophancy` and `fabrication` (Day 3). The grading
rule `U.grade` and the verdict rule `U.verdict` were written against the stand-in's phrasing: read twenty live
answers against them before trusting their counts.

## The rubric of the two-sentence explanation (outcome 1)

Two points: the explanation says that each training ticket is matched with itself (or that the model has already
seen those labels), and that the score on tickets the model has not seen is the one to expect in use. One point
for either alone.
