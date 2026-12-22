---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.5.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/slides/day2.html"
---

# How Machine Learning and Language Models Work

## Day 2: Evaluation and leakage

Scores you can defend: folds, leaks and subgroups; then the first look inside a language model

#### [day2#title] Evaluation and leakage

*SDAIA Academy · How Machine Learning and Language Models Work*

Day 2: Scores you can defend: folds, leaks and subgroups; then the first look inside a language model

Data & AI Foundations Track · 3 teaching days + capstone day · 4 sessions · 4 labs · FN-105

#### [day2#agenda] Evaluation and leakage

*Today*

- **Session 1 · Cross-validation**: One split is one draw: five folds, the spread, and models compared inside it.
- **Session 2 · How leakage inflates a score**: Three ways the answer reaches the model, each shown once on the tickets, and the one question that stops them: was this known at the moment of prediction?
- **Session 3 · Error by subgroup**: An average hides groups: error rates by appliance type and region, and who pays for them.
- **Session 4 · Tokens and next-token prediction**: What a language model reads and what it produces: tokens in, a probability for every next token out, and new text where a predictive model returns a label.

#### [day2#review-day1] Which number goes to the head of service?

*Review · Day 1*

**Question:** A tree of depth 12 scores 92% on the training tickets, 72% on validation and 73% on the test set. The majority baseline is 73%. What do you tell the head of after-sales?

- A. The model is right on 92 tickets in 100
- B. The model is no better than predicting "no second visit" for every ticket
- C. The model is right on about 79 tickets in 100, the average of the three
- D. The model adds 73 points of accuracy

### Session 1: Cross-validation

#### [day2#s1] Cross-validation

*Session 1*

- Explain why one split gives one draw of a score
- Run five-fold cross-validation and report the mean and the spread
- Compare a baseline and three models and decide whether a gap is larger than the spread

Course map: Day 2 of 3, session 1 of 4

#### [day2#one-split-one-draw] One split is one draw: how much does the score move?

*The problem with yesterday*

| Item | Value |
| --- | --- |
| split 0 | 0.803 |
| split 1 | 0.795 |
| split 2 | 0.780 |
| split 3 | 0.766 |
| split 4 | 0.770 |

- Same logistic regression, same 4,000 tickets
- Only the random split changed
- The score moved by **0.037**
- A difference between two models smaller than that may be the split talking

#### [day2#auc-in-one-line] How often does the model rank a second-visit ticket above another?

*Today's score*

Take one ticket that needed a second visit and one that did not.

- **0.5.** A coin. The model's probabilities carry no information.
- **About 0.79.** The second-visit model: in about 79 of 100 such pairs, the second-visit ticket ranks higher.
- **1.0.** A perfect ranking. On real data, too good to be true.

- That share of pairs is the AUC (area under the curve). It needs **no threshold**: that comes afterwards, as on Day 1

#### [day2#five-folds] Cut the tickets into five parts; each part is validation data once

*Five turns*

Figure: Dark: the validation part of the round. Light: the four training parts. Five rounds, five scores.

- Each part is a fold; the procedure is cross-validation
- Report the **mean** of the five scores and their **spread**
- The test set stays closed: cross-validation replaces the single validation split, not the test

#### [day2#forest-and-network] A forest averages many trees; a neural network stacks weighted sums

*Two more model families*

- **Random forest.** Two hundred trees, each trained on a random part of the tickets and features, voting together. The average of many different trees overfits far less than one deep tree.
- **Small neural network.** Layers of weighted sums with a bend between them, fitted by the same loss reduction as the line of Lab 1.1. On table data it rarely beats a forest; on text and images it leads.

#### [day2#cv-results] Which differences between the models are real?

*Three models, five folds*

| Model | Mean AUC | Spread | Lowest fold | Highest fold |
| --- | --- | --- | --- | --- |
| Random forest | 0.789 | 0.011 | 0.773 | 0.802 |
| Logistic regression | 0.785 | 0.014 | 0.775 | 0.809 |
| Tree, depth 4 | 0.734 | 0.016 | 0.710 | 0.753 |
| Baseline | 0.500 | 0.000 | 0.500 | 0.500 |

> **A real gap.** The single tree is 0.05 behind, several times the spread.

> **Not a gap.** Forest against logistic regression: 0.005, less than the spread.

#### [day2#pipeline-in-folds] Everything that is fitted is fitted again inside each round

*Why the scaler lives in the pipeline*

```python
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
scores = cross_val_score(model, X, y, cv=folds, scoring="roc_auc")
# each round: the scaler and the model are fitted on four folds,
# then the fifth fold is scaled with those four folds' averages and scored
```

> **What goes wrong.** Scaling, filling gaps or computing a rate on all the rows first, then cross-validating. The validation fold has already shaped the features. Session 2 shows what that costs.

#### [day2#check-gap-spread] Is model B better?

*Checkpoint*

**Question:** Over the same five folds, model A scores 0.781, 0.790, 0.768, 0.802, 0.774 and model B scores 0.786, 0.783, 0.775, 0.799, 0.781. Mean of A: 0.783. Mean of B: 0.785. What do you report?

- A. B is better, because its mean is higher
- B. A is better, because its best fold is the highest
- C. The folds cannot separate them; choose on simplicity or cost
- D. Neither; run both on the test set and keep the winner

#### [day2#lab-2-1] Three models over five folds

Lab 2.1 · 25 min

Compare three models over five folds and report the spread beside the baseline.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_1_cross_validation.ipynb)

- [ ] One model, five different splits: how much the score moves (5 min)
- [ ] Five folds by hand for one model (6 min)
- [ ] The baseline and three models over the same five folds (7 min)
- [ ] The results table: mean, spread and the chosen model (4 min)
- [ ] Is the gap larger than the spread? One line (3 min)
- [ ] ✱ Stretch: A small neural network in the same pipeline

### Session 2: How leakage inflates a score

#### [day2#s2] How leakage inflates a score

*Session 2*

- Recognise target, duplicate and temporal leakage from a description of a column or a split
- Explain how each kind of leak inflates a score, from a demonstration on the repair tickets
- Decide whether a column exists at the moment the model must decide

Course map: Day 2 of 3, session 2 of 4

#### [day2#too-good] Is a score of 0.98 on a problem you know good news?

*A contractor's result*

- **0.979** AUC of the pipeline as received
- **0.789** the best honest model of Session 1

- Same tickets, same kind of model
- The score is real. It is the score of a different, easier problem
- Leakage: in training, the model reads information it will not have in use

#### [day2#three-leaks] The answer can reach the model in three ways

*Three side doors*

- **Target leak.** A feature that exists only because the outcome, the target, already happened. "A part was ordered on leaving."
- **Duplicate leak.** The same ticket on both sides of the split. The model has seen the test question with its answer.
- **Temporal leak.** Information from after the moment of prediction, in a feature or in the way the data were split.

> **One question finds all three.** At the moment the model must decide, was this known, and was this row truly new?

#### [day2#target-leak] A column recorded after the visit is almost the label itself

*Target leak*

| `parts_ordered_after_visit` | Share with a second visit |
| --- | --- |
| 1 | 88% |
| 0 | 3% |

- Recorded **when the first visit ends**
- At dispatch the column does not exist yet
- Dropping it: AUC **0.979 → 0.911**

#### [day2#duplicate-leak] A ticket exported twice sits on both sides of the split

*Duplicate leak*

- The export ran twice: **1,489** tickets appear two times in 6,489 rows
- A forest memorises its training rows, so it "predicts" the twin from memory
- One row per ticket: AUC **0.911 → 0.805**

> **No row was wrong.** The split was wrong: two rows of one ticket are not two independent examples.

#### [day2#temporal-leak] A feature and a split that both use the future

*Temporal leak*

- **In a feature.** `tech_repeat_rate`: the technician's second-visit rate in the 45 days **before and after** the ticket. Fix: tickets of earlier days only.
- **In the split.** A random split trains on June 2026 and tests on 2025. Fix: train before 1 March 2026, score the tickets after it.

> **Both fixes:** AUC 0.805 → 0.750. The time split alone gives 0.788.

#### [day2#score-ladder] Each fix takes away score the model never earned

*Score ladder*

| Item | Value |
| --- | --- |
| As received | 0.979 |
| Without the post-outcome column | 0.911 |
| One row per ticket | 0.805 |
| Past predicts future, honest rate | 0.750 |

> **The last number is the first true one.** It is also lower than Session 1's 0.789: those random folds were a little optimistic too.

#### [day2#known-at-dispatch] Ask one question of every column: does it exist at dispatch?

*Stop it before the model*

| Proposed column | Exists at dispatch? |
| --- | --- |
| Technician's rate on tickets closed before this one | Yes: past tickets only |
| Technician's rate in the 45 days before and after | No: it reads the future |
| Customer's rating of the visit, sent the next day | No: written after the outcome |
| Warranty end date | Yes: set at sale |

Two columns can mean almost the same and differ only in time. Mark them before any model is fitted.

#### [day2#check-leak] Which feature must go?

*Checkpoint*

**Question:** A bank predicts, when a loan is granted, whether it will be repaid. Four candidate features. Which one is a target leak?

- A. The applicant's monthly income on the application form
- B. The number of loans the applicant repaid before
- C. The branch where the application was made
- D. The number of reminder letters sent about this loan

#### [day2#lab-2-2] Leakage, shown once

Lab 2.2 · 25 min

With AI off, name the kind of leak each of three written fixes removes and watch the score fall, then mark which of ten proposed columns exist at dispatch.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_2_leakage.ipynb)

- [ ] Run the contractor's pipeline and write down its score (3 min)
- [ ] Three fixes, one kind of leak each: name the kind, then run (8 min)
- [ ] Known at dispatch? Mark ten columns of a data dictionary (8 min)
- [ ] The score ladder and two sentences for the head of service (6 min)
- [ ] ✱ Stretch: Rank the features of the leaky model by importance

### Session 3: Error by subgroup

#### [day2#s3] Error by subgroup

*Session 3*

- Compute miss and false-alarm rates for each subgroup with its count
- Propose a cause for a subgroup gap and check it in the data
- State who a wrong prediction affects

Course map: Day 2 of 3, session 3 of 4

#### [day2#average-hides] The overall error rates look acceptable

*After the launch*

- **19%** miss rate: second visits that were not flagged
- **45%** false-alarm rate: tickets with no second visit that were flagged

- The second-visit model, trained on tickets before 1 March 2026, scored the **1,091 tickets after it**
- Threshold 0.20, from the cost table
- An average over 1,091 tickets is dominated by the large groups
- The question of this session: **for whom is it worse?**

#### [day2#by-appliance] By appliance type the rates are far from even

*Break it down*

| Appliance | Tickets | Second visits | Miss rate | False-alarm rate |
| --- | --- | --- | --- | --- |
| Washer | 327 | 81 | 23.5% | 34.1% |
| Air conditioner | 299 | 94 | 11.7% | 61.0% |
| Fridge | 255 | 64 | 18.8% | 39.3% |
| Oven | 147 | 32 | 37.5% | 40.0% |
| Dishwasher | 63 | 18 | 11.1% | 71.1% |

> **Read the count before the rate.** The dishwasher miss rate is 2 misses in 18. One ticket more or less moves it by 6 points.

#### [day2#by-region] In Region R1 three in four tickets that need no second visit are flagged

*And by region*

| Item | Value |
| --- | --- |
| Region R1 · 110 tickets | 75.0% |
| Region R5 · 76 | 51.0% |
| Region R3 · 314 | 44.3% |
| Region R4 · 378 | 41.8% |
| Region R2 · 213 | 36.4% |

Lab 2.3: false-alarm rate by region at threshold 0.20, tickets opened from 1 March 2026.

#### [day2#three-suspects] Three usual suspects, each checked in the data

*Why a group is served worse*

- **Few examples.** The model saw too few tickets of that kind. Dishwashers: 267 of 5,000.
- **A feature means something else there.** Recorded differently, or not at all. Region R1: `parts_in_stock` is 1 on every ticket.
- **A change over time.** The group behaves differently now than in the training period: distribution shift.

> **A cause is a claim.** Write it with the check that supports it: the stock flag is 1.000 in Region R1.

#### [day2#distribution-shift] A model is fitted to the past and used on the future

*The world moves*

- A new parts hub, a firmware fault, a hot summer: the relation between features and outcome **shifts**
- A random split hides the shift; a time split shows it
- After launch: keep measuring on recent tickets, by group

- **At the after-sales service.** Lab 2.2 measured it: 0.805 with a random split, 0.750 when the past predicts the tickets after 1 March 2026. Part of that drop is the leaky rate; part is the world moving.

#### [day2#who-is-affected] Say who a wrong prediction affects, group by group

*Responsible use*

- **Region R1.** Senior technicians and parts kits are sent where they are not needed, in a region already far from the depots. Other customers there wait longer.
- **Oven owners.** More than one second visit in three is missed: these customers take the second day off that the model was meant to prevent.

- Report error rates **by group, with counts**, beside the overall number
- Name the fix and its owner, and say where the model should not be followed until then

#### [day2#check-subgroup] What do you report about Region R5?

*Checkpoint*

**Question:** In Region R5 the model missed 2 of 25 second visits: a miss rate of 8%, the lowest of the five regions. The overall miss rate is 19%. What goes into the report?

- A. 8%, shown as 2 of 25, with a note that one or two tickets would change the picture
- B. The model works best in Region R5 and can be relied on there first
- C. Nothing: the group is too small to mention
- D. 19%, the overall rate, since Region R5 is part of the whole

#### [day2#lab-2-3] Error by appliance and region

Lab 2.3 · 25 min

Compare error rates by appliance type and region and note one possible cause.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_3_subgroups.ipynb)

- [ ] Overall miss and false-alarm rates at the chosen threshold (4 min)
- [ ] Error rates by appliance type, with counts (6 min)
- [ ] Error rates by region (5 min)
- [ ] One possible cause, checked in the data (6 min)
- [ ] Who is affected: two lines for the service (4 min)
- [ ] ✱ Stretch: An interval for the smallest group

### Session 4: Tokens and next-token prediction

#### [day2#s4] Tokens and next-token prediction

*Session 4*

- Split Arabic and English text into tokens and compare the counts
- Read the most likely next tokens and their probabilities from a logged run
- Tell a generative task from a predictive one, and describe pretraining and post-training as fitting to a loss

Course map: Day 2 of 3, session 4 of 4

#### [day2#same-recipe] A language model is fitted like every model so far, to predict the next piece of text

*The second half of the course*

1. **Examples** text, cut into short pieces called tokens
2. **Label** the token that came next
3. **Loss** how little probability the model gave that token
4. **Adjust** a very large neural network, step by step

- The label is free: every text supplies its own next token
- So the same questions apply: fitted on what, and how good on what it has not seen?

#### [day2#predictive-generative] A predictive model returns a label; a generative model writes something new

*Two kinds of task*

|  | Predictive: the second-visit model | Generative: the warranty assistant |
| --- | --- | --- |
| Returns | A probability of a second visit | A reply, a summary, a draft |
| Right answer | One per ticket, known later | Many acceptable texts |
| Checked by | Comparing with what happened | Grading against a source or a rubric |

> **Choose by what the decision needs.** Dispatch needs a flag; a customer needs a reply.

#### [day2#tokens] The model never sees letters or words, only tokens

*What the model reads*

Clause 2.2 of the warranty policy, cut into tokens for the lab's model:

`The` ` compress` `or` ` of` ` a` ` fridge` ` or` ` an` ` air` ` condition` `er` ` is` ` covered` ` for` ` ` `10` ` years` ` from` ` the` ` delivery` ` date` `.`

- A tokeniser cuts text into pieces from a fixed vocabulary
- Rarer words become several tokens: `compress` + `or`
- Length limits, speed and price are all counted in tokens

#### [day2#arabic-tokens] Does the same policy take more tokens in Arabic or in English?

*Arabic script*

| Sixteen clauses | English | Arabic |
| --- | --- | --- |
| Words | 260 | 202 |
| Tokens | 313 | 350 |
| Tokens per word | 1.20 | 1.73 |

- One written Arabic word often carries an article, a preposition and a pronoun
- This vocabulary holds fewer whole Arabic words, so they are cut into more pieces
- Diacritics change the pieces: clause 2.2 is 22 tokens with its marks, 21 without

> **Counts belong to a tokeniser.** Another model cuts the same text differently. Compare within one tokeniser.

#### [day2#next-token-probabilities] For every position, a probability for each possible next token

*What the model produces*

**"The standard warranty lasts 24"**

| Item | Value |
| --- | --- |
| months | 0.91 |
| month | 0.03 |
| years | 0.02 |

**"The most common fault in a home appliance is"**

| Item | Value |
| --- | --- |
| a | 0.24 |
| the | 0.13 |
| that | 0.08 |

Runs next/en-1 and next/en-4 of the supplied log, written in this edition by a scripted stand-in, not by a model.

> **Two shapes.** One continuation nearly certain, one wide open. Which token you get from the open one is a random draw: tomorrow's first session.

#### [day2#pretraining-posttraining] Fitting happens in two stages: first the language, then the assistant

*Two stages of fitting*

- **Pretraining.** Next-token prediction on a very large amount of text, written up to some date. The result continues any text plausibly.
- **Post-training.** More fitting, on examples of the wanted behaviour: follow instructions, answer in a chat, decline some requests. Habits such as agreeing with the user come from here too.

> **What neither stage gives.** The retailer's warranty policy, unless it is in the training data or in front of the model.

#### [day2#hosted-and-logged] Every claim about the model points to a logged run

*How the labs measure*

```python
text = "The technician replaced the"
run = U.ask("d2_4", "next/own-1",
            U.next_token_messages(text),
            temperature=0.0, seed=1,
            top_logprobs=5)
run["top"]        # five likely next tokens
run["logged_at"]  # when it ran
```

- A small open-weight model, whose fitted numbers are public
- Supplied logged runs, plus a few live ones
- A run records the text sent, the settings and the output
- Only **synthetic** text is sent to the model

#### [day2#check-tokens] Why does the Arabic letter not fit?

*Checkpoint*

**Question:** The after-sales service limits the warranty assistant's replies to 120 tokens. English replies arrive complete. Arabic replies with the same content are cut off before the end. What is the most likely reason?

- A. The model knows less about warranties in Arabic
- B. Arabic sentences need more words to say the same thing
- C. The same content takes more tokens in Arabic, so it reaches the limit sooner
- D. Arabic letters count double against the limit

#### [day2#lab-2-4] Tokens and next-token probabilities

Lab 2.4 · 25 min

Count tokens on parallel Arabic and English texts and read next-token probabilities from a small open-weight model.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_4_tokens.ipynb)

- [ ] Tokenise one English and one Arabic sentence (5 min)
- [ ] Token counts for sixteen parallel clauses (6 min)
- [ ] Diacritics and tokens (4 min)
- [ ] Read next-token probabilities from six logged runs (6 min)
- [ ] One live run of your own sentence, logged (4 min)
- [ ] ✱ Stretch: The same clauses with a second tokeniser

#### [day2#wrap-up] Three things to keep

*Day 2 · wrap-up*

- **A score has a spread.** A gap smaller than the spread over folds is not a result.
- **Ask "known when?" and "new to the model?".** 0.979 became 0.750 in three fixes. Then ask for whom the model is worse, with counts.
- **A language model predicts the next token.** It reads tokens, and Arabic costs more of them. It writes; the second-visit model labels.

#### [day2#next] Day 3: Language models and their limits

*Next*

Tomorrow you measure the warranty assistant the way you measured the second-visit model: many runs, a table, a count. Then you read a published launch claim against its evidence.
