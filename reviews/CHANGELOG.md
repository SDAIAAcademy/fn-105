# Changes

## 2027.5.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Beginners". Who the course is for has not changed.

## 2027.5.0 (2026-12-22)

No course outcome, data file, checkpoint key or practice key changed.

- Passing needs 70% overall, with at least 60% on the capstone repository (it was 70% overall alone). The capstone brief and the capstone slide say so. The 60% is counted on the repository's own marks, not on the defence.
- Lab 2.2: the honest technician rate uses tickets of earlier days only. It used to count tickets opened earlier on the same day, whose outcome may not be known at dispatch. The last score of the ladder is now 0.750 (it was 0.757); the other four scores are the same. The lab prints three decimals, and Day 2, the answer key, the reference results and the practice question `q-leak-04` (0.75 in place of 0.76) follow.
- Lab 1.2 and the slide `two-scores` no longer show the test score of the tree of depth 4 (75.1%). Its depth is chosen in Lab 1.3, so the score stays closed until that choice is made, as the course's own rule says. Participants write down a guess instead. The logistic regression keeps its test score. The third session outcome of Day 1 Session 2 and one lab step in the course plan are reworded to match.
- Review: the notes of the slide `temporal-leak` say what the honest rate counts, tickets of earlier days. They used to say that it needs data of the training period only, which is not what the lab does.

## 2027.4.0 (2026-12-20)

Source: the Director's decision of 20 Dec 2026: the public text promises only what the course has. No outcome, lab, data, checkpoint key or practice question changed.

- The supervised AI-off check is removed from the capstone brief, the capstone slides and the notes of Days 2 and 3: the course holds no items for it. It was held outside the decks, so no day changes.
- Its 30% is shared among the other parts in proportion: the capstone repository counts 70% (was 50%) and the defence 30% (was 20%). The points inside the repository rubric stay.
- Passing needs 70% overall. The condition of 60% on the check went with the check.
- Labs 1.1 and 2.2 stay AI-off.

## 2027.3.2 (2026-12-20)

Source: a facts check of every figure and statement against full-mode runs of the labs and the published sources.

- Fixed: `check-training-score` (day 1, a reason and the notes) no longer says that the nearest-neighbour rule would score 100% on 5,000 tickets; tickets that share their features make it lower.
- Fixed (trainer notes only): `threshold-table` (day 1) compares the thresholds 0.5 and 0.20 with matching numbers, 284 more false alarms and 150 fewer misses; `probability-to-decision` (day 1) names the rows of the predictions file its tickets come from.
- Fixed: `score-ladder` (day 2) says that the 0.789 comes from the random folds of Session 1, not from Day 1's split.
- Fixed: `three-ways` (day 3) calls 14.1% the partial completion score the paper reports, not its headline, and dates "the top model" to the paper's first version; Lab 3.4 and its source extract do the same.
- Fixed: `evidence-brief` (day 3) says that three card benchmarks, not all of them, are older than the cut-off.
- Fixed: Lab 1.2 says about 78 tickets in 100, as the run and the slide do; Lab 2.2 compares the contractor's 0.98 with the AUC of Lab 2.1, about 0.79; Lab 2.4 no longer says that the tokeniser's vocabulary was built from mostly English text; the docstring of `prior_rate` says how tickets of the same day are treated. No lab result changed.
- Fixed: the practice items `q-train-01` (the tickets have distinct features, so only one answer holds) and `q-ctx-02` (six pages, which matches the 2,400 tokens). Keys unchanged.

## 2027.3.1 (2026-12-20)

Source: a check of the questions in the trainer notes against what the room can already read on the slides.

- Fixed (trainer notes only): questions whose answer was already on screen or on the section slide now ask for something the room has not been shown (`reduce-the-loss`, `choose-then-test`, `too-good`, `three-leaks`, `temporal-leak`, `generation-loop`).
- Fixed (trainer notes only): `sycophancy` (day 3) has the trainer read the leading question aloud before asking for the reply, because both appear with the same press.

## 2027.3.0 (2026-12-15)

Source: the editorial pass on pacing (terms introduced before use, recaps, reveals in speaking order).

- Added: `course-map` (day 1), the engine's course map after the agenda, and the course's list of terms (`terms` in `course.json`) for the engine's term checks.
- Added: `course-assumes` (day 1), a refresher slide on the four ideas the course builds on: probability, least squares, gradient descent and the dataframe.
- Changed: every term is now introduced where it is first needed, after the problem it names, with a one-line definition; headings and kickers that used a term before its slide named it were reworded. Results slides ask their question in the heading and show the answer last; kickers name the idea instead of the lab step.
- Changed: `forest-and-network` (day 2) now comes before `cv-results`, whose table includes a forest.
- Changed: `temperature` (day 3) carries a one-line recap of what a temperature does; the slides no longer presume another course.
- Added: reveals (fragments) in speaking order on most content slides, with notes that follow the presses.
- Changed: Lab 1.1 names gradient descent without presuming FN-103 (one sentence, student and solution notebooks).
- Fixed (review): the refresher points to the pre-work notebook for dataframes, and the pre-work notebook points to the pandas getting-started tutorials instead of FN-101; fewer terms are marked as definitions (ordinary words such as leaf, depth, weight, tool, miss rate keep their plain wording); headings no longer give away answers the room is asked to predict (`scale-of-features`, `too-good`, `temperature`, `fabrication`, `sycophancy`), and the first bars of `next-token-probabilities` and the loss code of `line-and-loss` appear with their press.

## 2027.2.0 (2026-12-14)

Source: the alignment of the AI Engineering and Data Science tracks (one owner per concept, exam-style practice items, pace).

- Re-aimed: Day 2 Session 2 is now "How leakage inflates a score", at Awareness depth. Lab 2.2 ("Leakage, shown once") gives the three fixes as written code: participants name the kind of leak each fix removes, watch the score fall from 0.979 to 0.757, and mark which of ten proposed columns exist at dispatch. Hunting leaks in a pipeline one did not write is AE-201's.
- Added: `known-at-dispatch` (day 2), a data dictionary read for the moment of prediction.
- Added: `predictive-generative` (day 2): telling a generative task from a predictive one, and how each is checked.
- Changed: outcome LO3 (recognise and explain leakage, mark what is known at the moment of prediction; Awareness) and LO5 (adds generative against predictive tasks); the session outcomes of Day 2 Sessions 2 and 4.
- Changed: `temperature` (day 3) is a recall of FN-103's softmax with a temperature; this course keeps what temperature does to answers.
- Tightened: on-slide text of Days 2 and 3 (pace), with stand-in caveats moved from captions to the notes where the caption kept a short form.
- Added: sixteen exam-style practice questions, at least one per teaching session (`q-train-03`, `q-baseline-02`, `q-depth-01`, `q-thr-04`, `q-thr-05`, `q-cv-03`, `q-leak-05`, `q-leak-06`, `q-sub-03`, `q-tok-03`, `q-gen-01`, `q-samp-03`, `q-ctx-02`, `q-fab-03`, `q-fab-04`, `q-claim-04`).
- Removed: the reference files `d2_2_leak1.json` and `d2_2_repeated.json` of the former lab; added `d2_2_kinds.json` and `d2_2_known.json`.
- Changed: the case organisation, its after-sales service, the second-visit model, the warranty assistant and the product ranges are described instead of named; the five real city names are coded Regions R1 to R5 (data values `R1` to `R5`, in the old alphabetical order, so every model number is unchanged); the helper module is renamed `labs/appliances.py` (`import appliances as U`) and the day 1 case slide's id is now `case-after-sales`. The reworded warranty policy and appendix change the counts of Lab 2.4 (260 English and 202 Arabic words, 313 and 350 tokens, 1.20 and 1.73 tokens per word) and Lab 3.2 (1,782 and 14,779 tokens), updated in the slides and the answer key.
- Fixed (review): the Arabic token ratio in the `check-tokens` checkpoint and `q-tok-01` reads about 1.7 tokens per word, as Lab 2.4 now prints (1.73).
