---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.5.0"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/slides/day1.html"
---

# How Machine Learning and Language Models Work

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
- Train a logistic regression and a small tree, and compare a training score with a test score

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

#### [day1#two-scores] How much does a model add to a rule with no model?

*Gain over the baseline*

| Model | Training | Test | Gain over baseline |
| --- | --- | --- | --- |
| Majority baseline | 73.4% | 73.4% | 0.0 |
| Logistic regression | 79.0% | 78.4% | +5.0 |
| Tree, depth 4 | 78.8% | closed until its depth is chosen |  |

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
- [ ] A decision tree of depth 4: its training accuracy only (5 min)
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
