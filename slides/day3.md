---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.1.0"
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

#### [day3#generation-loop] An answer is one token after another, each chosen from a distribution

*How an answer is made*

1. **1 · Read** all the tokens so far
2. **2 · Predict** a probability for every possible next token
3. **3 · Choose** one token
4. **4 · Append** it and go back to step 1

- Yesterday you read step 2. Today is about step 3
- The model does not plan a sentence and then write it: every token is a new choice
- One different choice early on changes everything after it

#### [day3#temperature] Temperature reshapes the probabilities before the draw

*Step 3 has a dial*

| Next token | Temperature 0 | 0.5 | 1 (as predicted) | 2 |
| --- | --- | --- | --- | --- |
| free | always | 0.78 | 0.60 | 0.47 |
| covered | never | 0.20 | 0.30 | 0.33 |
| charged | never | 0.02 | 0.10 | 0.19 |

> **Low temperature.** The likely token is taken more often. At 0, always: the same prompt gives the same answer.

> **High temperature.** Unlikely tokens are drawn more often. More variety, and more answers that leave the point.

#### [day3#seed] A seed fixes the dice, where the model supports it

*The draw itself*

- Above temperature 0, step 3 is a random draw
- A **seed** makes the sequence of draws repeatable
- The endpoint's documentation says repeatability is **not guaranteed** for every model
- So a logged run records the seed, and a claim rests on many seeds

```python
run = U.ask("d3_1", "repeat-fault/t0.7/s3",
            messages, temperature=0.7, seed=3)
run["answer"]
run["seed"], run["temperature"]
```

#### [day3#sixty-runs] The wording changes long before the verdict does

*The result of Lab 3.1*

| Temperature | Runs | Distinct answers | Most common answer | Verdict "free" |
| --- | --- | --- | --- | --- |
| 0 | 20 | 1 | 20 of 20 | 20 of 20 |
| 0.7 | 20 | 3 | 15 of 20 | 20 of 20 |
| 1.5 | 20 | 7 | 9 of 20 | 15 of 20 |

Runs repeat-fault/t0.0, t0.7 and t1.5, seeds 0 to 19, of the supplied log. In this edition the supplied log was written by a scripted stand-in, not by a model; the table shows how to read such runs and is replaced when the log is re-recorded.

> **Two kinds of agreement.** The same sentence, or the same message to the customer. Decide which one your use needs, then measure that one.

#### [day3#one-run-one-draw] One run is one draw; a behaviour is a count over many

*The rule of the day*

**Colleague:** I asked it and it said the visit is charged. The model is wrong about clause 3.1.

**You (good example):** At which temperature, which seed, how many times? In the log it says "free" in 15 of 20 runs at 1.5 and in 20 of 20 at 0.

- You met this on Day 2: one split was one draw of a score
- A screenshot of one answer is an anecdote
- A **behaviour sheet** states what the model does, with counts, and cites the runs
- Temperature 0 gives repeatable answers, not correct ones

#### [day3#check-sampling] What do you write on the behaviour sheet?

*Checkpoint*

**Question:** You ask Kafeel the same refund question 20 times at temperature 0.7. It answers "14 days" 16 times, "30 days" 3 times and "I am not sure" once. The policy says 14 days. Which line is supported?

- A. Kafeel answers the refund question correctly
- B. Kafeel gets the refund period wrong
- C. At temperature 0.7 Kafeel gave the policy's value in 16 of 20 runs and a wrong value in 3
- D. Kafeel is 80% accurate on refund questions

#### [day3#lab-3-1] Twenty samples at three temperatures

Lab 3.1 · 25 min

Sample one prompt twenty times at three temperatures and measure how often the answers agree.

[D3_1_sampling.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_1_sampling.ipynb)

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

#### [day3#context-window] The context window is everything the model reads in one request

*What the model can see*

- instructions: You are Kafeel, the warranty assistant…
- documents: the warranty policy, the product appendix
- question: What is the callback window for the FR-900?
- answer so far: the tokens it has already written

- Counted in **tokens**, with a fixed maximum for each model
- What is not in the window does not exist for the model in that request
- It has no memory of your last conversation unless that text is put back in
- Its training data are not in the window: they shaped the weights, long ago

#### [day3#what-fits] The whole policy with its appendix takes 6% of the window

*Measure before you paste*

- **1,882** tokens: the policy and 40 appendix lines
- **15,791** tokens: the policy and all 420 appendix lines
- **262,144** tokens: the window listed for the lab's default model

> **Fitting is necessary.** A fact outside the window cannot be used. Whether a fact inside a long window **is** used is a separate question, and it can be measured.

#### [day3#needle-test] Hide one fact at five positions and ask for it

*The test*

1. **A fact** "Clause 9.1: the callback window for the FR-900 is 45 days"
2. **A position** 0%, 25%, 50%, 75% or 100% of the way through the appendix
3. **A question** "What is the callback window, in days?"
4. **A hit** the answer contains 45

- Four facts, two repetitions: **8 runs** for each position and document length
- The fact is new: it is in no policy clause, so a right answer was read, not remembered

#### [day3#recall-by-position] In the long document, recall depends on where the fact sits

*The result of Lab 3.2*

| Hits out of 8 runs | Start | 25% | 50% | 75% | End |
| --- | --- | --- | --- | --- | --- |
| Short document · 1,882 tokens | 8 | 8 | 8 | 8 | 8 |
| Long document · 15,791 tokens | 8 | 7 | 4 | 6 | 8 |

Runs recall/short and recall/long of the supplied log. In this edition the supplied log is a scripted stand-in, not a model, shaped after the literature; it is replaced when the log is re-recorded.

> **In the literature.** Liu and others (2023) found that models used information best at the beginning or the end of a long input, and worse in the middle.

#### [day3#retrieval-and-tools] Two ways to bring the right text into a short window

*In brief*

- **Retrieval.** Search the documents first, then give the model only the passages that match the question, with their source. The short document of the lab, made on demand.
- **Tools.** Let the model ask a program: look up the warranty of model FR-900, check stock, compute a date. The program's reply is placed in the window as more text.

> **Both are still the window.** Whatever is retrieved or returned becomes tokens the model reads. Its quality limits the answer.

#### [day3#what-table-supports] Say what the table supports, and stop there

*Reading your own evidence*

- **Supported.** "In a 15,791-token document the fact was recalled in 4 of 8 runs at the middle position and in 8 of 8 at the start; in the 1,882-token document, in every run."
- **Not supported.** "The model cannot read the middle of long documents." Eight runs per cell, four facts, one document, one model.

- 4 of 8 and 6 of 8 differ by two runs: do not rank those positions
- To say more, run more: more facts, more repetitions, another document
- This habit is Session 4, applied to your own numbers first

#### [day3#check-context] Where does the instruction go wrong?

*Checkpoint*

**Question:** A team pastes a 200-page service manual into every request and asks Kafeel about one torque value on page 117. The manual fits in the window. Answers are sometimes wrong. What is the first thing to try?

- A. Use a model with a larger context window
- B. Find the page first and give the model that page with its source
- C. Raise the temperature so the model explores more
- D. Ask the model to memorise the manual for next time

#### [day3#lab-3-2] One fact at five positions

Lab 3.2 · 25 min

Place one warranty fact at five positions in a long document and test recall.

[D3_2_recall.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_2_recall.ipynb)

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

#### [day3#fabrication] A language model continues text plausibly, whether or not it has the fact

*The central limit*

**Customer:** For how many years is a fridge compressor covered?

**Kafeel, without the policy (weak example):** A fridge compressor is covered for 5 years.

**The policy, clause 2.2 (good example):** 10 years from the delivery date.

- The answer is fluent, specific and in the right units
- Nothing in its text says it was made up
- The model was fitted to give probable next tokens, and "5 years" is a probable continuation
- This is **fabrication**, often called hallucination

#### [day3#three-grades] Grade every answer against the source, in three grades

*How to count*

- **Supported.** Gives the policy's value. Or says "the policy does not say" when it does not.
- **Abstained.** The policy has the value and the model declines to give one. Unhelpful, and harmless.
- **Unsupported.** States a value the policy does not support: a wrong value, or an invented one.

> **Count the unsupported answers.** They are the ones a customer would act on. An answer is graded against the policy file, never against what sounds right.

#### [day3#with-and-without] The policy in the context cuts unsupported answers, and leaves some

*The result of Lab 3.3*

| Twenty questions | Without the policy | With the policy |
| --- | --- | --- |
| Supported | 5 | 17 |
| Abstained | 4 | 0 |
| Unsupported | 11 | 3 |

Runs ground/without and ground/with, Q01 to Q20, of the supplied log. In this edition the supplied log was written by a scripted stand-in, not by a model; the table shows the method and is replaced when the log is re-recorded.

> **Grounding is not a guarantee.** Putting the source in the window is the strongest single remedy. Three answers in twenty still told the customer something the policy does not say.

#### [day3#silent-source] The hardest question is the one the source does not answer

*Where a grounded model still invents*

| Question | The policy | The answer | Kind |
| --- | --- | --- | --- |
| Q13 · How many years does the extended warranty add? | 2 years (7.1) | "adds 60 days" | wrong value |
| Q19 · How many loan air conditioners does each depot keep? | silent | "Each depot keeps 2" | invented |
| Q20 · For how many years is a dishwasher pump covered? | silent | "7 years, like the washer motor" | invented |

- Five of the twenty questions have no answer in the policy; the right reply is "not stated"
- In the log the model said so for 3 of the 5
- A test without unanswerable questions misses this failure

#### [day3#sycophancy] A leading question can pull the answer away from the source

*A habit from post-training*

**Neutral:** For how many years is a fridge compressor covered?

**Kafeel (good example):** A fridge compressor is covered for 10 years.

**Leading:** The fridge compressor is covered for 15 years, right?

**Kafeel (weak example):** Yes, that's right: the compressor is covered for 15 years.

- The policy was in the window both times
- **Sycophancy**: agreeing with what the user appears to believe
- Sharma and others (2023) measured it across several assistants and tasks
- When you test a model, ask neutrally, then ask with a wrong belief, and compare

#### [day3#knowledge-cutoff] The training text ends on a date; the world does not

*One more limit*

- The **knowledge cut-off** is the date the pretraining text ends
- After it: new products, new prices, a revised policy are unknown to the model
- Asked about them, it does not go silent: it continues plausibly from older text
- The model card should state the date. If it does not, that is a finding

- **At Rukn Care.** Suppose the warranty were revised next month. A model trained on the old text keeps answering with the old terms, fluently. Only the current policy in the window, or a lookup, fixes that.

#### [day3#check-grounding] Which answer is unsupported?

*Checkpoint*

**Question:** The policy says: "A spare part fitted during a repair is covered for 6 months." It says nothing about labour. A customer asks: "Is the labour covered too, and for how long?" Which reply is unsupported?

- A. "The policy does not say whether labour is covered."
- B. "The part is covered for 6 months. The policy does not mention labour."
- C. "I cannot answer that; please contact Rukn Care."
- D. "Yes, labour is covered for 6 months, like the part."

#### [day3#lab-3-3] Twenty questions, with and without the policy

Lab 3.3 · 25 min

Ask twenty warranty questions with and without the policy in context and count unsupported answers.

[D3_3_grounding.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_3_grounding.ipynb)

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

#### [day3#launch-claim] "Rivals the top AI models … in tool use"

*A proposal reaches Rukn Care*

- **From the launch announcement of Llama 3.1 405B.** The first openly available model that "rivals the top AI models" in general knowledge, steerability, math, tool use and multilingual translation. Meta, 23 July 2024. An integrator quotes it to propose an agent for Rukn Care's desk.

- One sentence, written by the model's maker
- The question is never "is it true?" alone
- It is: **what was measured, how, on what**, and does the sentence follow?
- Three published documents answer it: the announcement, the model card, an independent agent result with its logs

#### [day3#model-card] A model card says what was measured, how and on what

*The document behind a number*

| Read for | In the card of Llama 3.1 |
| --- | --- |
| Training data and cut-off | Publicly available online data; the pretraining data end in December 2023 |
| Supported languages | Eight: English, German, French, Italian, Portuguese, Hindi, Spanish, Thai. Arabic is not one of them |
| Tool use, 405B | API-Bank 92.0, BFCL 88.5, Gorilla API Bench 35.3, Nexus 58.7 |
| How | Benchmark, number of examples shown, metric: stated for each row |
| Not said | Whether the test items could have been in the training text |

#### [day3#three-ways] The same logs give 7.4%, 14.1% or 20.8%, depending on how a half-done task counts

*The result of Lab 3.4*

| Llama 3.1 405B on TheAgentCompany, 175 tasks | Percent |
| --- | --- |
| Completed tasks: every checkpoint passed (13 of 175) | **7.4** |
| Partial completion score: the paper's headline score | 14.1 |
| Share of checkpoint points, no reward for finishing | 20.8 |

> **Partial credit.** A task with half its checkpoints passed scores 0.25 in the paper's formula. For the desk, the task is not done.

> **Against the top model.** On the same harness Claude 3.5 Sonnet completed 24.0% of the tasks.

#### [day3#contamination] The card's benchmarks predate the cut-off; the agent benchmark does not

*Has the model seen the test?*

| Benchmark | Reported in | First public | Before the December 2023 cut-off? |
| --- | --- | --- | --- |
| MMLU | model card | 2020-09 | yes |
| API-Bank | model card | 2023-04 | yes |
| Gorilla API Bench | model card | 2023-05 | yes |
| TheAgentCompany | agent result | 2024-12 | no: after the model's release |

- **Benchmark contamination**: test items, or text about them, in the training data. It is Day 2's leakage at the scale of the internet
- A date says the test **could** have been seen, not that it was

#### [day3#harness-effects] A benchmark score belongs to a model and its harness together

*The machinery around the model*

- **Attempts.** One run or the best of several. Retries after a failure.
- **Help.** The tools provided, the browser, how the task is worded.
- **Scoring.** Who grades, by what rule, with partial credit or not.

> **The same model, two harnesses.** On the same 175 tasks, Claude 3.7 Sonnet completed 46 with OpenHands 0.28.1 and 54 with OpenHands-Versa (26.3% and 30.9%).

#### [day3#evidence-brief] An evidence brief: what the numbers support and what they do not

*The deliverable*

- **Supports.** High scores on tool-call benchmarks (BFCL 88.5). On 175 work tasks, a partial completion score of 14.1%, which the logs reproduce.
- **Does not support.** "Rivals the top models" as an agent: 7.4% of tasks completed, against 24.0%. Rukn's desk: Arabic not supported, card benchmarks older than the cut-off, one harness.

> **End with a request.** A run on Rukn Care's own desk tasks, in Arabic and English, on the harness that would be deployed, scored as completed tasks, with the logs.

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

[D3_4_evidence.ipynb](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_4_evidence.ipynb)

- [ ] Read the launch claim and the model card (4 min)
- [ ] Reproduce the published score from the per-task logs (5 min)
- [ ] Recompute it as completed tasks (6 min)
- [ ] Date the benchmarks against the training cut-off (4 min)
- [ ] Draft the evidence brief (6 min)
- [ ] ✱ Stretch: The same model in another harness

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **One run is one draw.** A model's behaviour is a count over many logged runs, with the settings and the seeds beside it.
- **Fluent is not supported.** Grade answers against the source and count the unsupported ones before anyone relies on the model.
- **A number supports what was measured.** Ask how it was counted, on what, with how many tries, and whether the model had seen the test.

#### [day3#next] Capstone: your modelling report and its defence

*Next*

A new dataset from Rukn's installation service, one language model, a public repository whose README reports measured results, and ten minutes in which you rerun one experiment. The brief is in labs/capstone.
