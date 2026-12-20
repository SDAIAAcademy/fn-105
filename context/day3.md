---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.3.2"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/slides/day3.html"
---

# How Machine Learning and Language Models Work

## Day 3: Language models and their limits

Measure a language model before you trust it, and read a claim against its evidence

#### [day3#title] Language models and their limits

*SDAIA Academy · How Machine Learning and Language Models Work*

Day 3: Measure a language model before you trust it, and read a claim against its evidence

Data & AI Foundations Track · 3 teaching days + capstone day · 4 sessions · 4 labs · FN-105

#### [day3#agenda] Language models and their limits

*Today*

- **Session 1 · Sampling and variability**: One prompt, many answers: temperature, seeds and how often the answers agree.
- **Session 2 · Context and recall**: The context window is all the model sees: what fits, and what is found in a long document.
- **Session 3 · Fabrication and grounding**: A fluent answer without a source: counting unsupported answers with and without the policy.
- **Session 4 · Reading AI evidence**: A launch claim, a model card and the logs behind one number.

#### [day3#review-day2] Which finding would you trust least?

*Review · Day 2*

**Question:** Four results reach the head of after-sales' desk about a model that predicts late deliveries. Which one should she question first?

- A. AUC 0.97 from a random split of rows that include a "delay reason" column
- B. AUC 0.74 with a spread of 0.02 over five folds
- C. AUC 0.71 when trained on last year and scored on this year
- D. A miss rate of 30% in one small region, shown as 6 of 20

### Session 1: Sampling and variability

#### [day3#s1] Sampling and variability

*Session 1*

- Explain how temperature changes the choice of the next token
- Measure agreement across repeated runs of one prompt
- Report a model behaviour from several logged runs, never from one

Course map: Day 3 of 3, session 1 of 4

#### [day3#generation-loop] An answer is one token after another, each drawn from predicted probabilities

*How an answer is made*

1. **1 · Read** all the tokens so far
2. **2 · Predict** a probability for every possible next token
3. **3 · Choose** one token
4. **4 · Append** it and go back to step 1

- Choosing the token by a weighted random draw is sampling: today's subject
- Every token is a new choice; one different choice early changes all that follows

#### [day3#temperature] One dial changes how often unlikely tokens are drawn

*A dial on the draw*

> **Recap.** A temperature reshapes probabilities before a draw: below 1 sharpens them, above 1 flattens them.

| Next token | Temperature 0 | 0.5 | 1 (as predicted) | 2 |
| --- | --- | --- | --- | --- |
| free | always | 0.78 | 0.60 | 0.47 |
| covered | never | 0.20 | 0.30 | 0.33 |
| charged | never | 0.02 | 0.10 | 0.19 |

> **Low.** The likely token wins more often; at 0, always.

> **High.** Unlikely tokens are drawn more often: more variety, more answers off the point.

#### [day3#seed] Can the same random draw be made twice?

*The draw itself*

- Above temperature 0, step 3 is a random draw; a seed makes it repeatable
- The provider does **not guarantee** it for every model
- So a logged run records the seed, and a claim rests on many seeds

```python
run = U.ask("d3_1", "repeat-fault/t0.7/s3",
            messages, temperature=0.7, seed=3)
run["answer"]
run["seed"], run["temperature"]
```

#### [day3#sixty-runs] As temperature rises, what changes first: the wording or the verdict?

*Agreement over twenty runs*

| Temperature | Runs | Distinct answers | Most common answer | Verdict "free" |
| --- | --- | --- | --- | --- |
| 0 | 20 | 1 | 20 of 20 | 20 of 20 |
| 0.7 | 20 | 3 | 15 of 20 | 20 of 20 |
| 1.5 | 20 | 7 | 9 of 20 | 15 of 20 |

Supplied log, seeds 0 to 19: a scripted stand-in in this edition, not a model.

> **Two kinds of agreement.** The same sentence, or the same message. Measure the one your use needs.

#### [day3#one-run-one-draw] One run is one draw; a behaviour is a count over many

*The rule of the day*

**Colleague:** I asked it and it said the visit is charged. The model is wrong about clause 3.1.

**You (good example):** At which temperature, which seed, how many times? In the log it says "free" in 15 of 20 runs at 1.5 and in 20 of 20 at 0.

- On Day 2, one split was one draw of a score; one answer is one draw too
- A **behaviour sheet** states what the model does, with counts, and cites the runs
- Temperature 0 gives repeatable answers, not correct ones

#### [day3#check-sampling] What do you write on the behaviour sheet?

*Checkpoint*

**Question:** You ask the warranty assistant the same refund question 20 times at temperature 0.7. It answers "14 days" 16 times, "30 days" 3 times, "I am not sure" once. The policy says 14 days. Which line is supported?

- A. The warranty assistant answers the refund question correctly
- B. The warranty assistant gets the refund period wrong
- C. At temperature 0.7 the warranty assistant gave the policy's value in 16 of 20 runs and a wrong value in 3
- D. The warranty assistant is 80% accurate on refund questions

#### [day3#lab-3-1] Twenty samples at three temperatures

Lab 3.1 · 25 min

Sample one prompt twenty times at three temperatures and measure how often the answers agree.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_1_sampling.ipynb)

- [ ] Read the sixty logged runs (4 min)
- [ ] Agreement of the exact answers at each temperature (6 min)
- [ ] Agreement of the verdicts at each temperature (6 min)
- [ ] Five fresh runs with new seeds, logged (5 min)
- [ ] Two lines for the behaviour sheet, each citing runs (4 min)
- [ ] ✱ Stretch: The same seed twice

### Session 2: Context and recall

#### [day3#s2] Context and recall

*Session 2*

- Describe the context window and count what a document takes of it
- Test recall of one fact at several positions of a long document
- Say when a tool or a search step is the better way to bring a fact in

Course map: Day 3 of 3, session 2 of 4

#### [day3#context-window] What does the model read when it answers one request?

*What the model can see*

- instructions: You are the warranty assistant of a home-appliance retailer's after-sales service…
- documents: the warranty policy, the product appendix
- question: What is the callback window for the FR-900?
- answer so far: the tokens it has already written

- All of it is the context window: counted in **tokens**, with a fixed maximum per model
- What is not in the window does not exist for the model in that request
- No memory of your last conversation unless that text is put back in

#### [day3#what-fits] How much of the window does the whole policy take?

*Measure before you paste*

- **1,782** tokens: the policy and 40 appendix lines
- **14,779** tokens: the policy and all 420 appendix lines
- **262,144** tokens: the window listed for the lab's default model

> **About 6%. Fitting is necessary, not enough.** Whether a fact inside a long window **is** used is a separate question, and it can be measured.

#### [day3#needle-test] Hide one fact at five positions and ask for it

*The test*

1. **A fact** "Clause 9.1: the callback window for the FR-900 is 45 days"
2. **A position** 0%, 25%, 50%, 75% or 100% of the way through the appendix
3. **A question** "What is the callback window, in days?"
4. **A hit** the answer contains 45

- Four facts, two repetitions: **8 runs** for each position and document length
- The fact is in no policy clause, so a right answer was read, not remembered

#### [day3#recall-by-position] Does it matter where the fact sits?

*Position in a long document*

| Hits out of 8 runs | Start | 25% | 50% | 75% | End |
| --- | --- | --- | --- | --- | --- |
| Short document · 1,782 tokens | 8 | 8 | 8 | 8 | 8 |
| Long document · 14,779 tokens | 8 | 7 | 4 | 6 | 8 |

Supplied log: a scripted stand-in in this edition, shaped after the literature.

> **In the literature.** Liu and others (2023): models used information best at the start or end of a long input, worse in the middle.

#### [day3#retrieval-and-tools] Two ways to bring the right text into a short window

*In brief*

- **Retrieval.** Search the documents first, then give the model only the matching passages, with their source.
- **Tools.** Let the model ask a program: look up a warranty, check stock, compute a date. The reply enters the window.

> **Both are still the window.** What is retrieved or returned becomes tokens, and its quality limits the answer.

#### [day3#what-table-supports] Say what the table supports, and stop there

*Reading your own evidence*

- **Supported.** "In a 14,779-token document the fact was recalled in 4 of 8 runs at the middle position and in 8 of 8 at the start; in the 1,782-token document, in every run."
- **Not supported.** "The model cannot read the middle of long documents." Eight runs per cell, four facts, one document, one model.

- 4 of 8 and 6 of 8 differ by two runs: do not rank those positions
- To say more, run more: more facts, more repetitions, another document

#### [day3#check-context] Where does the instruction go wrong?

*Checkpoint*

**Question:** A team pastes a 200-page service manual into every request and asks the warranty assistant about one torque value on page 117. The manual fits in the window. Answers are sometimes wrong. What is the first thing to try?

- A. Use a model with a larger context window
- B. Find the page first and give the model that page with its source
- C. Raise the temperature so the model explores more
- D. Ask the model to memorise the manual for next time

#### [day3#lab-3-2] One fact at five positions

Lab 3.2 · 25 min

Place one warranty fact at five positions in a long document and test recall.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_2_recall.ipynb)

- [ ] Build the long document and count its tokens (4 min)
- [ ] Place one fact at five positions (5 min)
- [ ] Recall by position from the eighty logged runs (7 min)
- [ ] One live run at the weakest position (5 min)
- [ ] What the table supports: two lines (4 min)
- [ ] ✱ Stretch: The short document against the long one

### Session 3: Fabrication and grounding

#### [day3#s3] Fabrication and grounding

*Session 3*

- Distinguish a supported answer, an abstention and an unsupported answer
- Count unsupported answers with and without the source in the context
- Recognise sycophancy and a knowledge cut-off in a model's answers

Course map: Day 3 of 3, session 3 of 4

#### [day3#fabrication] The same question, asked without the policy

*The central limit*

**Customer:** For how many years is a fridge compressor covered?

**Warranty assistant, without the policy (weak example):** A fridge compressor is covered for 5 years.

**The policy, clause 2.2 (good example):** 10 years from the delivery date.

- Fluent, specific, in the right units, and nothing says it was made up
- The model gives probable next tokens, and "5 years" is a probable continuation
- This is fabrication, often called hallucination

#### [day3#three-grades] Grade every answer against the source, in three grades

*How to count*

- **Supported.** Gives the policy's value. Or says "the policy does not say" when it does not.
- **Abstained.** The policy has the value and the model declines to give one. Unhelpful, and harmless.
- **Unsupported.** States a value the policy does not support: a wrong value, or an invented one.

> **Count the unsupported answers:** a customer would act on them. Grade against the policy, never against what sounds right.

#### [day3#with-and-without] Does the policy in the window stop unsupported answers?

*Source in the window*

| Twenty questions | Without the policy | With the policy |
| --- | --- | --- |
| Supported | 5 | 17 |
| Abstained | 4 | 0 |
| Unsupported | 11 | 3 |

Supplied log, Q01 to Q20: a scripted stand-in in this edition, not a model.

> **Putting the source in the window is grounding.** It is the strongest single remedy, and 3 answers in 20 still went beyond it.

#### [day3#silent-source] The hardest question is the one the source does not answer

*Where a grounded model still invents*

| Question | The policy | The answer | Kind |
| --- | --- | --- | --- |
| Q13 · How many years does the extended warranty add? | 2 years (7.1) | "adds 60 days" | wrong value |
| Q19 · How many loan air conditioners does each depot keep? | silent | "Each depot keeps 2" | invented |
| Q20 · For how many years is a dishwasher pump covered? | silent | "7 years, like the washer motor" | invented |

- Five of the twenty questions have no answer in the policy; the model said "not stated" for 3
- A test without unanswerable questions misses this failure

#### [day3#sycophancy] The same fact, asked two ways

*A habit from post-training*

**Neutral:** For how many years is a fridge compressor covered?

**Warranty assistant (good example):** A fridge compressor is covered for 10 years.

**Leading:** The fridge compressor is covered for 15 years, right?

**Warranty assistant (weak example):** Yes, that's right: the compressor is covered for 15 years.

- The policy was in the window both times
- Sycophancy: agreeing with what the user appears to believe (Sharma and others, 2023)
- Test by asking neutrally, then with a wrong belief, and compare

#### [day3#knowledge-cutoff] The training text ends on a date; the world does not

*One more limit*

- The knowledge cut-off is the date the pretraining text ends
- Asked about later products or prices, the model continues plausibly from older text
- The model's documentation should state the date; if it does not, that is a finding

- **At the after-sales service.** If the warranty changed next month, a model trained on the old text would keep the old terms; the current policy in the window fixes that.

#### [day3#check-grounding] Which answer is unsupported?

*Checkpoint*

**Question:** The policy says: "A spare part fitted during a repair is covered for 6 months." It says nothing about labour. A customer asks: "Is the labour covered too, and for how long?" Which reply is unsupported?

- A. "The policy does not say whether labour is covered."
- B. "The part is covered for 6 months. The policy does not mention labour."
- C. "I cannot answer that; please contact the after-sales service."
- D. "Yes, labour is covered for 6 months, like the part."

#### [day3#lab-3-3] Twenty questions, with and without the policy

Lab 3.3 · 25 min

Ask twenty warranty questions with and without the policy in context and count unsupported answers.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_3_grounding.ipynb)

- [ ] Read the twenty questions and the grading rule (4 min)
- [ ] Grade the answers given without the policy (6 min)
- [ ] Grade the answers given with the policy (5 min)
- [ ] Read every unsupported answer yourself (6 min)
- [ ] Two lines for the behaviour sheet (4 min)
- [ ] ✱ Stretch: A leading question

### Session 4: Reading AI evidence

#### [day3#s4] Reading AI evidence

*Session 4*

- Read a model card for what was measured, how and on what
- Recompute a headline result as partial credit and as completed tasks
- Write what a number supports and what it does not

Course map: Day 3 of 3, session 4 of 4

#### [day3#launch-claim] "Rivals the top AI models … in tool use"

*A proposal reaches the after-sales service*

- **From the launch announcement of Llama 3.1 405B.** The first openly available model that "rivals the top AI models" in general knowledge, steerability, math, tool use and multilingual translation. Meta, 23 July 2024.

- An integrator quotes it to propose an agent for the service desk: the model working through tasks with tools
- One sentence, written by the model's maker
- Ask **what was measured, how, on what**, and does the sentence follow?
- Three documents answer it: the announcement, the maker's test report, an independent result with logs

#### [day3#model-card] A model card says what was measured, how and on what

*The document behind a number*

| Read for | In the card of Llama 3.1 |
| --- | --- |
| Training data and cut-off | Publicly available online data; the pretraining data end in December 2023 |
| Supported languages | Eight: English, German, French, Italian, Portuguese, Hindi, Spanish, Thai. Arabic is not one of them |
| Tool use, 405B | API-Bank 92.0, BFCL 88.5, Gorilla API Bench 35.3, Nexus 58.7 |
| How | The benchmark (a published test), examples shown, metric: stated for each row |
| Not said | Whether the test items could have been in the training text |

#### [day3#three-ways] How should a half-done task count?

*Same logs, three counts*

| Llama 3.1 405B on TheAgentCompany, 175 tasks, each graded at several checkpoints | Percent |
| --- | --- |
| Completed tasks: every checkpoint passed (13 of 175) | **7.4** |
| Partial completion score, as the paper reports it | 14.1 |
| Share of checkpoint points, no reward for finishing | 20.8 |

> **Partial credit.** A task with half its checkpoints passed scores 0.25 in the paper's formula. For the desk, the task is not done.

> **Against the top model of the paper's first version.** On the same tasks and setup, Claude 3.5 Sonnet completed 24.0%.

#### [day3#contamination] Which of these tests could the model have seen in training?

*Dates against the cut-off*

| Benchmark | Reported in | First public | Before the December 2023 cut-off? |
| --- | --- | --- | --- |
| MMLU | model card | 2020-09 | yes |
| API-Bank | model card | 2023-04 | yes |
| Gorilla API Bench | model card | 2023-05 | yes |
| TheAgentCompany | agent result | 2024-12 | no: after the model's release |

- Benchmark contamination: test items in the training data, Day 2's leakage at internet scale
- A date says the test **could** have been seen, not that it was

#### [day3#harness-effects] A benchmark score belongs to a model and the machinery around it

*Same model, different scores*

- **Attempts.** One run or the best of several. Retries after a failure.
- **Help.** The tools provided, the browser, how the task is worded.
- **Scoring.** Who grades, by what rule, with partial credit or not.

Together: the harness, the program that runs and scores the tasks.

> **The same model, two harnesses.** On the same 175 tasks, Claude 3.7 Sonnet completed 46 with OpenHands 0.28.1 and 54 with OpenHands-Versa (26.3% and 30.9%).

#### [day3#evidence-brief] An evidence brief: what the numbers support and what they do not

*The deliverable*

- **Supports.** High scores on tool-call benchmarks (BFCL 88.5). On 175 work tasks, a partial completion score of 14.1%, which the logs reproduce.
- **Does not support.** "Rivals the top models" as an agent: 7.4% of tasks completed, against 24.0%. The after-sales service's desk: Arabic not supported, three card benchmarks older than the cut-off, one harness.

> **End with a request.** A run on the service's own desk tasks, in Arabic and English, scored as completed tasks, with logs.

#### [day3#check-evidence] What does the number support?

*Checkpoint*

**Question:** A model card reports: "92% on DocQA. Questions drawn from public web pages of 2023. Training data up to March 2025. Score: best of 5 runs, exact match." A ministry wants to use it on its circulars of 2026. What does 92% support?

- A. That with five tries it answers 92% of questions on 2023 web pages it may have seen
- B. That the model will answer about 92% of questions on the circulars
- C. Nothing, because benchmark numbers are marketing
- D. That the model understands official documents

#### [day3#lab-3-4] Recompute the claim

Lab 3.4 · 25 min

Recompute a published agent result from its per-task logs as partial credit and as completed tasks, and draft the evidence brief.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_4_evidence.ipynb)

- [ ] Read the launch claim and the model card (4 min)
- [ ] Reproduce the published score from the per-task logs (5 min)
- [ ] Recompute it as completed tasks (6 min)
- [ ] Date the benchmarks against the training cut-off (4 min)
- [ ] Draft the evidence brief (6 min)
- [ ] ✱ Stretch: The same model in another harness

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **One run is one draw.** A behaviour is a count over many logged runs, with settings and seeds beside it.
- **Fluent is not supported.** Grade answers against the source and count the unsupported ones before anyone relies on the model.
- **A number supports what was measured.** Ask how it was counted, on what, with how many tries, and whether the model had seen the test.

#### [day3#next] Capstone: your modelling report and its defence

*Next*

A new dataset from the retailer's installation service, one language model, a public repository with measured results, and a ten-minute defence. The brief is in labs/capstone.
