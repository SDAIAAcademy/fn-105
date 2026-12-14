# Changes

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
