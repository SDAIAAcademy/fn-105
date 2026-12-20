---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.3.2"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/"
---

# How Machine Learning and Language Models Work

Train, validate and question a model on 5,000 repair tickets, then measure a language model before trusting it

Participants find out how models are made and where they fail by doing the work in small steps. The case is the after-sales service of a fictional home-appliance retailer. They fit a nearest-neighbour rule and a line by hand, then train and validate a classifier that predicts which repair tickets need a second visit, overfit it on purpose, see how leakage inflates a score and tell predictive tasks from generative ones. They then count tokens in Arabic and English, sample from a small open-weight model, test recall across a long warranty document, and check a published model claim against its evidence.

- **Audience:** Beginners. Graduates and career changers entering the AI Engineering or Data Science track; computing and data graduates who pass the placement test skip the courses it covers.
- **Prerequisites:** FN-101 Python for Data and AI Work; FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability; Loads a table into a dataframe and computes a proportion; Pre-work: a guided dataframe notebook that ends in an entry quiz (labs/00_prework_dataframes.ipynb); Setup: a laptop processor with uv, or Google Colab. The language model labs read supplied logged runs and add a few live calls to a free hosted model with a free key. Nothing downloads a model. See labs/README.md.
- **Case study:** A home-appliance retailer's after-sales service: The case organisation is a fictional home-appliance retailer and its after-sales service, which repairs appliances at home in five coded regions. Participants work on 5,000 synthetic repair tickets, the second-visit model that predicts which tickets need a second visit, the bilingual warranty policy that a small open-weight language model, the warranty assistant, is measured on, and, in the last session, a real published launch claim read against its model card and an independent agent result recomputed from its public per-task logs. All case data are synthetic and generated with a fixed seed.

## Outcomes

- LO1 (Awareness): Explain how a supervised model fits labelled examples by reducing a loss, and why its score on training data overstates its score on new data, given a nearest-neighbour rule and a line fitted by hand to twelve tickets
- LO2 (Applied): Use a train, validation and test split and cross-validation to compare a baseline with two models, given 5,000 synthetic repair tickets
- LO3 (Awareness): Recognise target, duplicate and temporal leakage and explain how each inflates a score, and mark which columns exist at the moment of prediction, given a demonstration on the repair tickets and a data dictionary
- LO4 (Applied): Compute precision, recall and the cost of errors at several thresholds and choose one for a stated cost, given validation predictions and the service's cost of a missed second visit
- LO5 (Awareness): Describe how a language model splits text into tokens, predicts and samples the next token, and uses its context window, and tell a generative task from a predictive one, given logged runs of a small open-weight model on Arabic and English text
- LO6 (Awareness): Identify the limits of a model claim, including fabrication, knowledge cut-off, benchmark contamination and partial versus complete credit, given a published model card and a launch claim

## Day 1: Models from examples

From twelve tickets on paper to a classifier with a threshold the service can pay for

#### [day1#title] Models from examples

*SDAIA Academy · How Machine Learning and Language Models Work*

Day 1: From twelve tickets on paper to a classifier with a threshold the service can pay for

Data & AI Foundations Track · 3 teaching days + capstone day · 4 sessions · 4 labs · FN-105

#### [day1#agenda] Models from examples

*Today*

- **Session 1 · Learning by hand**: Features, labels and loss, with a nearest-neighbour rule and a line fitted by pencil.
- **Session 2 · Training and testing**: A split, a majority baseline and two classifiers on 5,000 tickets.
- **Session 3 · Overfitting on purpose**: Tree depth as a dial: training and validation curves, and a test set opened once.
- **Session 4 · Thresholds and the cost of errors**: From a probability to a decision: confusion matrix, precision, recall and a cost table.

#### [day1#course-map] The course at a glance

*How Machine Learning and Language Models Work*

#### [day1#case-after-sales] One question from the after-sales service of a home-appliance retailer

*The case*

- **The after-sales service** repairs washers, fridges, air conditioners, ovens and dishwashers at home, in five regions
- About **one repair in four** needs a second visit: the part was missing, or the fault came back
- A second visit costs the service a trip and the customer a day
- The question: **at dispatch, which tickets will need a second visit?**

- **Who asks.** The head of after-sales decides. The dispatch lead owns the costs. You are the junior analyst.
- **The data.** 5,000 closed tickets over 18 months. The retailer is fictional; every ticket is synthetic.

### Session 1: Learning by hand

#### [day1#s1] Learning by hand

*Session 1*

- Name the features, the label and the loss of a small prediction task
- Classify a new ticket with a nearest-neighbour rule and compare two lines by their loss
- Explain why a score on the training tickets overstates the score on new tickets

Course map: Day 1 of 3, session 1 of 4

#### [day1#course-assumes] Four ideas this course builds on

*Refresher*

- A **probability** is a number from 0 to 1 for how likely an outcome is; the probabilities of all possible outcomes add up to 1
- Least squares finds the line whose squared errors, added up, are smallest
- Gradient descent improves a model's numbers in small steps, each one making its error smaller
- A **dataframe** is a table in code: one row per record, one named column per field. The labs use pandas

More on the first three in FN-103; on dataframes, in the pre-work notebook.

#### [day1#features-labels] Old tickets carry the answer; the new one does not

*Learning from examples*

| ticket | age_years | prior_visits | second_visit |
| --- | --- | --- | --- |
| T05 | 4 | 0 | 0 |
| T06 | 5 | 2 | 1 |
| T11 | 10 | 0 | 0 |
| new | 4 | 2 | ? |

- **Features.** What is known before the outcome: age, earlier visits.
- **Label.** The outcome a person recorded afterwards: a second visit, yes or no.
- **Model.** A rule that turns features into a predicted label.

Learning a model from examples that carry the label is supervised learning.

#### [day1#nearest-neighbour] A new ticket gets the label of the closest old one

*The simplest model*

Figure: The twelve tickets of Lab 1.1. Squares needed a second visit; circles did not.

- Distance: `(age difference)² + (visits difference)²`
- The new ticket (4, 2) is 1 away from T06 (5, 2)
- T06 needed a second visit, so the rule says **yes**
- This is the nearest-neighbour rule: the model **is** the twelve tickets, nothing more

#### [day1#line-and-loss] A line has two numbers: how wrong is each choice?

*A second kind of model*

```python
minutes = a + b * age_years
```

```python
# how wrong: the mean of the squared errors
loss = mean((prediction - minutes) ** 2)
```

- Each choice of `a` and `b` is a different line
- A loss turns "how wrong" into **one number**; this one is the mean squared error

| Line | How wrong, six tickets | Twelve tickets |
| --- | --- | --- |
| A: 30 + 5 × age | 20.8 | 37.5 |
| B: 25 + 6 × age | 17.3 | 24.2 |
| Least squares: 25.7 + 6.06 × age |  | 23.1 |

#### [day1#reduce-the-loss] Training means reducing a loss on labelled examples, step by step

*How every model in this course is made*

1. **1 · Start** any numbers for the model
2. **2 · Predict** on the training examples
3. **3 · Measure** the loss against the labels
4. **4 · Adjust** the numbers so the loss falls, and repeat

> **Step 4 is gradient descent.** A line has 2 numbers; the text model of Day 3 has over a billion, fitted the same way.

#### [day1#training-score-flatters] How does the rule score on its own tickets, and on new ones?

*The first trap*

- **100%** on the twelve tickets it was made from
- **67%** the same rule on six new tickets

- Each training ticket is its **own** nearest neighbour, so 100% was certain in advance
- The service will use the model on **new** tickets: the training score flatters it
- Six tickets are too few to trust 67% either: Session 2 uses a thousand

#### [day1#scale-of-features] What happens to a distance when age is written in months?

*What goes wrong*

- Age in **years** runs from 1 to 11; in **months** from 12 to 132
- Change the unit and the nearest neighbour changes
- With age in months, age decides every distance; visits no longer matter

> **The fix.** Scaling puts every feature on a common spread before distances are computed.

#### [day1#check-training-score] What does the score tell the service?

*Checkpoint*

**Question:** The junior analyst reports: "The nearest-neighbour rule is right on 12 of the 12 tickets it was built from." What should the dispatch lead conclude about next week's tickets?

- A. Nothing yet: each ticket was matched with itself, so the score had to be 12 of 12
- B. The rule will be right on almost every new ticket
- C. The score is unreliable only because twelve tickets are few
- D. The rule is broken, because no model should score 100%

#### [day1#lab-1-1] Twelve tickets by hand

Lab 1.1 · 25 min

Classify twelve tickets with a nearest-neighbour rule and fit a line on paper, then reproduce both in code and score them on six new tickets.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_1_by_hand.ipynb)

- [ ] On paper: the nearest neighbour of three new tickets (6 min)
- [ ] On paper: the loss of two lines on six tickets (6 min)
- [ ] The nearest-neighbour rule in code (5 min)
- [ ] The loss in code, and the line with the lowest loss (4 min)
- [ ] Training score against new tickets, in two sentences (4 min)
- [ ] ✱ Stretch: Three neighbours in place of one

### Session 2: Training and testing

#### [day1#s2] Training and testing

*Session 2*

- Split tickets into training, validation and test parts and say what each is for
- Compute a majority baseline and read every score against it
- Train a logistic regression and a small tree and compare training and test scores

Course map: Day 1 of 3, session 2 of 4

#### [day1#three-parts] Split the tickets into three parts before you look at anything

*The discipline*

- **Training · 3,000.** The model is fitted on these. Its score here is not evidence.
- **Validation · 1,000.** You compare models and settings on these. You may look as often as you like.
- **Test · 1,000.** Opened once, at the end, for the number you report.

> **One rule.** Any ticket that helped you make a choice can no longer tell you how good the choice is.

#### [day1#majority-baseline] How often is a rule that knows nothing right?

*Before any model*

**73.4%** accuracy, the share of test tickets it gets right

- 26.6% of tickets need a second visit; the rule says "no" to every ticket
- This rule is the majority baseline
- Every score is read as a **gain over the baseline**
- The baseline finds **none** of the second visits: accuracy hides that until Session 4

#### [day1#logistic-regression] A logistic regression is a weighted sum squeezed into a probability

*Model 1*

1. **Features** age, parts in stock, fault…
2. **Weighted sum** one weight, a fitted number, per feature
3. **Squeeze** into a number between 0 and 1
4. **Probability** of a second visit

- It is the line of Session 1 with one more step
- Training adjusts the weights until the training loss stops falling
- Each weight can be read: a positive weight pushes towards "second visit"

#### [day1#decision-tree] A decision tree asks yes or no questions, one feature at a time

*Model 2*

- question 1: Is the part in stock?
- if no: Is the appliance older than 10 years?
- leaf: high share of second visits
- if yes: Is it an air conditioner in summer?
- leaf: low share of second visits

- A leaf is where the questions stop
- Training chooses the questions that separate the labels best
- Depth is how many questions may follow one another
- A tree can find "air conditioner **and** summer"; a weighted sum cannot without help

#### [day1#two-scores] How much do the two models add to a rule with no model?

*Gain over the baseline*

| Model | Training | Test | Gain over baseline |
| --- | --- | --- | --- |
| Majority baseline | 73.4% | 73.4% | 0.0 |
| Logistic regression | 79.0% | 78.4% | +5.0 |
| Tree, depth 4 | 78.8% | 75.1% | +1.7 |

> **What goes wrong.** "78% accurate" in a report, with no baseline beside it. The reader hears 78 points of skill; the model has 5.

#### [day1#pipeline-first-look] Preparation steps are fitted on the training tickets, with the model

*A habit to start today*

```python
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)        # the scaler learns its averages here, and only here
model.score(X_test, y_test)        # the test tickets are scaled with the training averages
```

- A pipeline keeps the scaler and the model together, so they are fitted as one
- The test tickets never influence anything that is fitted

#### [day1#check-baseline] Which model would you report as better?

*Checkpoint*

**Question:** A depot has 1,000 test tickets; 90 of them needed a second visit. Model P scores 91.0% accuracy. Model Q scores 89.5% and flags 60 of the 90 correctly. What is the first thing to compute?

- A. The difference between P and Q, 1.5 points
- B. The accuracy of P to one more decimal
- C. The majority baseline: always "no" scores 91.0% here
- D. The training accuracy of both models

#### [day1#lab-1-2] Train, test and a baseline

Lab 1.2 · 25 min

Train a classifier on the tickets and compare its training and test scores with a majority baseline.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_2_train_and_test.ipynb)

- [ ] Load the tickets and the split; the share of second visits (4 min)
- [ ] The majority baseline (4 min)
- [ ] A logistic regression: training and test accuracy (7 min)
- [ ] A decision tree of depth 4: the same two scores (5 min)
- [ ] The results table and one line for the head of service (5 min)
- [ ] ✱ Stretch: Read the tree's first three questions

### Session 3: Overfitting on purpose

#### [day1#s3] Overfitting on purpose

*Session 3*

- Produce training and validation curves over a model's capacity
- Recognise underfitting and overfitting from the two curves
- Choose a setting on validation data and report the test score once

Course map: Day 1 of 3, session 3 of 4

#### [day1#capacity-dial] Tree depth sets a model's capacity: how much it can remember

*One dial*

- **Depth 1.** One question. 74.1% in training, 74.0% in validation. Too simple to see the pattern: underfitting.
- **Depth 4.** Four questions in a row. 78.8% in training, 78.1% in validation.
- **No limit.** Questions until every training ticket is right. 100% in training, 71.7% in validation: overfitting, too closely fitted to its own tickets.

> **Below the baseline.** Perfect on its own tickets, 71.7% on new ones; always saying "no" scores 73.4%.

#### [day1#two-curves] As depth grows, what happens to training and validation accuracy?

*The picture to remember*

Figure: Lab 1.3: accuracy (%) for tree depths 1 to 20, 3,000 training and 1,000 validation tickets.

#### [day1#why-it-overfits] A deep tree learns the accidents of its own tickets

*Why*

- Every data set mixes a **pattern** (parts missing, old appliance) with **accidents** (this customer, that day)
- The loss on training tickets rewards learning both
- The pattern returns in new tickets; the accidents do not
- So the training score rises with capacity, always, and proves nothing

- **At the after-sales service.** At depth 20 the tree has leaves that hold one ticket each. "A 37-month-old oven, 41 km away, in March" is not knowledge about ovens.

#### [day1#choose-then-test] Choose on validation, then open the test set once

*The order matters*

1. **1 · Fit** each depth on training
2. **2 · Choose** depth 4, the validation peak: 78.1%
3. **3 · Report** the test score, once: 75.1%

- 78.1% was the **best of twenty** tries, so it is a little lucky
- 75.1% took part in no choice: it is the number for the report
- If you now change the model because 75.1% disappoints, the test set has become a second validation set

#### [day1#learning-curve] Do more training tickets close the gap?

*The other remedy*

| Training tickets | Training | Validation | Gap |
| --- | --- | --- | --- |
| 200 | 99.0% | 73.7% | 25.3 |
| 1,000 | 87.8% | 71.3% | 16.5 |
| 3,000 | 83.8% | 75.6% | 8.2 |

Lab 1.3: a tree of depth 8 trained on a growing number of tickets, a learning curve.

> **More data narrows the gap; it does not remove it.** When the two curves are still far apart at all your data, reduce capacity.

#### [day1#check-depth] Which depth goes into the report?

*Checkpoint*

**Question:** A colleague tried three depths. Depth 3: training 77%, validation 76%. Depth 6: training 81%, validation 78%. Depth 15: training 97%, validation 72%. Which one do you choose, and on what evidence?

- A. Depth 15, because it has learnt the most from the tickets
- B. Depth 6, because it has the highest validation score
- C. Depth 3, because its two scores are closest together
- D. Whichever scores highest when all three are run on the test set

#### [day1#lab-1-3] Overfit on purpose

Lab 1.3 · 25 min

Raise tree depth step by step and plot training and validation curves, then choose a depth and open the test set once.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_3_overfit.ipynb)

- [ ] Two trees: one question deep, and as deep as it wants (5 min)
- [ ] Training and validation accuracy for depths 1 to 20 (7 min)
- [ ] Plot the two curves (5 min)
- [ ] Choose the depth on validation, then open the test set once (4 min)
- [ ] A learning curve: more tickets, same depth (4 min)
- [ ] ✱ Stretch: Limit the leaf size in place of the depth

### Session 4: Thresholds and the cost of errors

#### [day1#s4] Thresholds and the cost of errors

*Session 4*

- Count true and false positives and negatives at a threshold
- Compute precision and recall and say what each costs the service
- Choose the threshold that minimises a stated cost

Course map: Day 1 of 3, session 4 of 4

#### [day1#probability-to-decision] The model gives a probability; dispatch needs a yes or a no

*From a model to a decision*

- The second-visit model scores each ticket between 0 and 1
- A threshold turns the score into a flag: prepare this visit, or not
- 0.5 is a habit, not a law
- The right threshold depends on what each kind of error **costs**

| Ticket | Probability | Flag at 0.5 | Flag at 0.2 |
| --- | --- | --- | --- |
| RC-101094 | 0.49 | no | yes |
| RC-100772 | 0.09 | no | no |
| RC-103220 | 0.25 | no | yes |
| RC-102011 | 0.44 | no | yes |

#### [day1#confusion-matrix] At threshold 0.5, is the model good at finding second visits?

*Four outcomes*

|  | Needed a second visit | Did not |
| --- | --- | --- |
| **Flagged** | **64** true positives (TP) | **15** false alarms: false positives (FP) |
| **Not flagged** | **202** misses: false negatives (FN) | **719** true negatives (TN) |

- **Positive** means flagged; **true** means the flag, or its absence, was right
- Accuracy: (64 + 719) of 1,000 = **78.3%**
- Second visits found: 64 of 266; missed: **202**
- One number hid two kinds of error

#### [day1#precision-recall] Two questions that accuracy cannot answer

*Beyond accuracy*

- **Precision.** Of the tickets I flagged, how many needed a second visit? `TP / (TP + FP)` = 64 / 79 = **81%** at 0.5
- **Recall.** Of the tickets that needed a second visit, how many did I flag? `TP / (TP + FN)` = 64 / 266 = **24%** at 0.5

> **They pull against each other.** Lower the threshold: more flags, higher recall, lower precision. No threshold gives both for free.

#### [day1#cost-table] The dispatch lead prices the two errors

*The service's numbers*

- **Prepared visit · SAR 70.** Paid for every flagged ticket, needed or not: a senior technician and the likely parts.
- **Missed second visit · SAR 340.** The return trip, the customer's lost day, the call-centre follow-up.

```python
cost = 70 * (TP + FP) + 340 * FN
```

> **Who decides.** The costs belong to the service. The analyst computes which threshold those costs imply.

#### [day1#threshold-table] Which threshold costs the service least?

*The cheapest threshold*

| Threshold | Flagged | Misses | Precision | Recall | Cost per 1,000 tickets |
| --- | --- | --- | --- | --- | --- |
| 0.10 | 908 | 5 | 29% | 98% | SAR 65,260 |
| 0.20 | 513 | 52 | 42% | 80% | SAR 53,590 |
| 0.30 | 333 | 99 | 50% | 63% | SAR 56,970 |
| 0.40 | 206 | 142 | 60% | 47% | SAR 62,700 |
| 0.50 | 79 | 202 | 81% | 24% | SAR 74,210 |

> **No model.** Prepare nothing: SAR 90,440. Prepare everything: SAR 70,000.

> **The cheapest: 0.20, far below 0.5.** SAR 53,590: SAR 16,410 less than the better simple policy.

#### [day1#who-pays] Each kind of error lands on a different person

*Responsible use*

- **A miss.** The customer waits for a second visit and takes another day off. The service pays the return trip.
- **A false alarm.** A senior technician and a parts kit go where they were not needed, and are missing elsewhere.

- A threshold is a decision about **who carries the errors**
- State it with its cost table, so that someone can disagree with the costs

#### [day1#check-threshold] What happens to the threshold?

*Checkpoint*

**Question:** The after-sales service signs a new parts contract: a prepared visit now costs SAR 140 in place of SAR 70. A missed second visit still costs SAR 340. The model is unchanged. What should happen to the threshold?

- A. It stays at 0.20, because the model has not changed
- B. It should fall, so that fewer second visits are missed
- C. It should go back to 0.5, the neutral value
- D. It should rise: each flag costs more, so fewer tickets are worth flagging

#### [day1#lab-1-4] A threshold from the cost table

Lab 1.4 · 25 min

Choose a threshold for second-visit predictions from the service's cost table.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_4_threshold.ipynb)

- [ ] The confusion matrix at threshold 0.5 (5 min)
- [ ] Precision and recall at 0.5 (5 min)
- [ ] The threshold table: precision, recall and cost (8 min)
- [ ] Choose the threshold; compare with flagging nothing and everything (4 min)
- [ ] A three-line note for the dispatch lead (3 min)
- [ ] ✱ Stretch: Halve the cost of a miss and choose again

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **A model is fitted to a loss.** On labelled examples, step by step. A low training loss is the method, never the evidence.
- **Score on unseen tickets, against a baseline.** Choose on validation, report the test score once, with its gain over the baseline.
- **A threshold comes from costs.** Precision and recall pull against each other. The service's cost table decides where to stand.

#### [day1#next] Day 2: scores you can defend

*Next*

Tomorrow you attack today's scores: how much do they move from split to split, and what happens when the answer reaches the model by a side door?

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

- **In a feature.** `tech_repeat_rate`: the technician's second-visit rate in the 45 days **before and after** the ticket. Fix: earlier tickets only.
- **In the split.** A random split trains on June 2026 and tests on 2025. Fix: train before 1 March 2026, score the tickets after it.

> **Both fixes:** AUC 0.805 → 0.757. The time split alone gives 0.788.

#### [day2#score-ladder] Each fix takes away score the model never earned

*Score ladder*

| Item | Value |
| --- | --- |
| As received | 0.979 |
| Without the post-outcome column | 0.911 |
| One row per ticket | 0.805 |
| Past predicts future, honest rate | 0.757 |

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

- **At the after-sales service.** Lab 2.2 measured it: 0.805 with a random split, 0.757 when the past predicts the tickets after 1 March 2026. Part of that drop is the leaky rate; part is the world moving.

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
- **Ask "known when?" and "new to the model?".** 0.979 became 0.757 in three fixes. Then ask for whom the model is worse, with counts.
- **A language model predicts the next token.** It reads tokens, and Arabic costs more of them. It writes; the second-visit model labels.

#### [day2#next] Day 3: Language models and their limits

*Next*

Tomorrow you measure the warranty assistant the way you measured the second-visit model: many runs, a table, a count. Then you read a published launch claim against its evidence.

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
