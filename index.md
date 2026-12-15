---
course: "How Machine Learning and Language Models Work"
code: "FN-105"
version: "2027.2.0"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/fn-105/index.html"
---

# How Machine Learning and Language Models Work

كيف يعمل تعلم الآلة والنماذج اللغوية

Data & AI Foundations Track · 3 teaching days + capstone day · 21 hours · Level 100

Train, validate and question a model on 5,000 repair tickets, then measure a language model before trusting it

Participants find out how models are made and where they fail by doing the work in small steps. The case is the after-sales service of a fictional home-appliance retailer. They fit a nearest-neighbour rule and a line by hand, then train and validate a classifier that predicts which repair tickets need a second visit, overfit it on purpose, see how leakage inflates a score and tell predictive tasks from generative ones. They then count tokens in Arabic and English, sample from a small open-weight model, test recall across a long warranty document, and check a published model claim against its evidence.

**Who it is for:** Beginners. Graduates and career changers entering the AI Engineering or Data Science track; computing and data graduates who pass the placement test skip the courses it covers.

**Format:** Intensive: 3 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

## The case study

**A home-appliance retailer's after-sales service.** The case organisation is a fictional home-appliance retailer and its after-sales service, which repairs appliances at home in five coded regions. Participants work on 5,000 synthetic repair tickets, the second-visit model that predicts which tickets need a second visit, the bilingual warranty policy that a small open-weight language model, the warranty assistant, is measured on, and, in the last session, a real published launch claim read against its model card and an independent agent result recomputed from its public per-task logs. All case data are synthetic and generated with a fixed seed.

## The course

### Day 1: Models from examples

Slides: https://sdaiaacademy.github.io/fn-105/slides/day1.md

- **Session 1: Learning by hand**
  - Name the features, the label and the loss of a small prediction task
  - Classify a new ticket with a nearest-neighbour rule and compare two lines by their loss
  - Explain why a score on the training tickets overstates the score on new tickets
  - [Lab 1.1: Twelve tickets by hand (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_1_by_hand.ipynb)
- **Session 2: Training and testing**
  - Split tickets into training, validation and test parts and say what each is for
  - Compute a majority baseline and read every score against it
  - Train a logistic regression and a small tree and compare training and test scores
  - [Lab 1.2: Train, test and a baseline (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_2_train_and_test.ipynb)
- **Session 3: Overfitting on purpose**
  - Produce training and validation curves over a model's capacity
  - Recognise underfitting and overfitting from the two curves
  - Choose a setting on validation data and report the test score once
  - [Lab 1.3: Overfit on purpose (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_3_overfit.ipynb)
- **Session 4: Thresholds and the cost of errors**
  - Count true and false positives and negatives at a threshold
  - Compute precision and recall and say what each costs the service
  - Choose the threshold that minimises a stated cost
  - [Lab 1.4: A threshold from the cost table (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_4_threshold.ipynb)

### Day 2: Evaluation and leakage

Slides: https://sdaiaacademy.github.io/fn-105/slides/day2.md

- **Session 1: Cross-validation**
  - Explain why one split gives one draw of a score
  - Run five-fold cross-validation and report the mean and the spread
  - Compare a baseline and three models and decide whether a gap is larger than the spread
  - [Lab 2.1: Three models over five folds (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_1_cross_validation.ipynb)
- **Session 2: How leakage inflates a score**
  - Recognise target, duplicate and temporal leakage from a description of a column or a split
  - Explain how each kind of leak inflates a score, from a demonstration on the repair tickets
  - Decide whether a column exists at the moment the model must decide
  - [Lab 2.2: Leakage, shown once (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_2_leakage.ipynb)
- **Session 3: Error by subgroup**
  - Compute miss and false-alarm rates for each subgroup with its count
  - Propose a cause for a subgroup gap and check it in the data
  - State who a wrong prediction affects
  - [Lab 2.3: Error by appliance and region (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_3_subgroups.ipynb)
- **Session 4: Tokens and next-token prediction**
  - Split Arabic and English text into tokens and compare the counts
  - Read the most likely next tokens and their probabilities from a logged run
  - Tell a generative task from a predictive one, and describe pretraining and post-training as fitting to a loss
  - [Lab 2.4: Tokens and next-token probabilities (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_4_tokens.ipynb)

### Day 3: Language models and their limits

Slides: https://sdaiaacademy.github.io/fn-105/slides/day3.md

- **Session 1: Sampling and variability**
  - Explain how temperature changes the choice of the next token
  - Measure agreement across repeated runs of one prompt
  - Report a model behaviour from several logged runs, never from one
  - [Lab 3.1: Twenty samples at three temperatures (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_1_sampling.ipynb)
- **Session 2: Context and recall**
  - Describe the context window and count what a document takes of it
  - Test recall of one fact at several positions of a long document
  - Say when a tool or a search step is the better way to bring a fact in
  - [Lab 3.2: One fact at five positions (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_2_recall.ipynb)
- **Session 3: Fabrication and grounding**
  - Distinguish a supported answer, an abstention and an unsupported answer
  - Count unsupported answers with and without the source in the context
  - Recognise sycophancy and a knowledge cut-off in a model's answers
  - [Lab 3.3: Twenty questions, with and without the policy (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_3_grounding.ipynb)
- **Session 4: Reading AI evidence**
  - Read a model card for what was measured, how and on what
  - Recompute a headline result as partial credit and as completed tasks
  - Write what a number supports and what it does not
  - [Lab 3.4: Recompute the claim (25 min)](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_4_evidence.ipynb)

### Capstone: Capstone: the modelling report and its defence

Slides: https://sdaiaacademy.github.io/fn-105/slides/capstone.md

## Capstone

A modelling report on a new synthetic dataset (baseline, two models, threshold, leakage check) and a behaviour sheet for one language model on the same case, submitted as a public repository whose README reports measured results, then a ten-minute defence

**What you submit:** A link to a public GitHub repository: the modelling report notebook on the installation appointments (baseline, two models, threshold, leakage check), the behaviour sheet for one language model, the run logs with seeds, and a README that reports the measured results

**Rubric:**

- Modelling and validation: 30%
- Leakage and threshold: 25%
- Language model behaviour sheet: 25%
- Honesty of claims: 20%

## Outcomes

- **LO1** Explain how a supervised model fits labelled examples by reducing a loss, and why its score on training data overstates its score on new data, given a nearest-neighbour rule and a line fitted by hand to twelve tickets (Awareness) Evidence: a worked sheet and a two-sentence explanation checked against a rubric
- **LO2** Use a train, validation and test split and cross-validation to compare a baseline with two models, given 5,000 synthetic repair tickets (Applied) Evidence: a results table with the baseline, the spread over folds and the chosen model
- **LO3** Recognise target, duplicate and temporal leakage and explain how each inflates a score, and mark which columns exist at the moment of prediction, given a demonstration on the repair tickets and a data dictionary (Awareness) Evidence: a leakage note with the score before and after each fix, and a column sheet marking what is known at dispatch
- **LO4** Compute precision, recall and the cost of errors at several thresholds and choose one for a stated cost, given validation predictions and the service's cost of a missed second visit (Applied) Evidence: a threshold table and the chosen threshold with its expected cost
- **LO5** Describe how a language model splits text into tokens, predicts and samples the next token, and uses its context window, and tell a generative task from a predictive one, given logged runs of a small open-weight model on Arabic and English text (Awareness) Evidence: a behaviour sheet in which every claim cites a logged run
- **LO6** Identify the limits of a model claim, including fabrication, knowledge cut-off, benchmark contamination and partial versus complete credit, given a published model card and a launch claim (Awareness) Evidence: a one-page evidence brief stating what the number supports and what it does not

## Tools

- **Machine learning library:** scikit-learn, tidymodels in R
- **Dataframes and plotting:** pandas with Matplotlib, Polars with seaborn
- **Free hosted endpoint for a small open-weight model:** a free hosted endpoint with a chat-completions style API that returns token probabilities (the labs default to LFM3-1.7B on OpenRouter's free tier), a free hosted notebook with the model already loaded
- **Tokeniser library:** Hugging Face tokenizers, tiktoken
- **Notebook environment:** JupyterLab, a free hosted notebook service such as Google Colab

## Prerequisites

- FN-101 Python for Data and AI Work
- FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability
- Loads a table into a dataframe and computes a proportion
- Pre-work: a guided dataframe notebook that ends in an entry quiz (labs/00_prework_dataframes.ipynb)
- Setup: a laptop processor with uv, or Google Colab. The language model labs read supplied logged runs and add a few live calls to a free hosted model with a free key. Nothing downloads a model. See labs/README.md.

## Sources

### National references

- [AI Ethics Principles (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf)
- [Generative AI Guidelines for Government (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf)
- [Generative AI Guidelines for the Public (SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Files/GenerativeAIPublicEN.pdf)
- [Data Classification Policy (National Data Management Office, SDAIA)](https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf)

### Machine learning practice

- [scikit-learn user guide: Common pitfalls and recommended practices (data leakage, pipelines)](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn user guide: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [scikit-learn user guide: Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html)
- [Kapoor and Narayanan (2022). Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048)

### Language models and evidence

- [Liu and others (2023). Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)
- [Sharma and others (2023). Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548)
- [Mitchell and others (2018). Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993)
- [Yang and others (2023). Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)
- [Kapoor and others (2024). AI Agents That Matter](https://arxiv.org/abs/2407.01502)
- [Meta (2024). Introducing Llama 3.1: Our most capable models to date (the launch claim of Lab 3.4)](https://ai.meta.com/blog/meta-llama-3-1/)
- [Meta. Llama 3.1 model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md)
- [Xu and others (2024). TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks](https://arxiv.org/abs/2412.14161)
- [TheAgentCompany experiment logs: per-task evaluator records of every run](https://github.com/TheAgentCompany/experiments)
- [Hendrycks and others (2020). Measuring Massive Multitask Language Understanding (MMLU)](https://arxiv.org/abs/2009.03300)
- [Li and others (2023). API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs](https://arxiv.org/abs/2304.08244)
- [Patil and others (2023). Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334)

### Tools used in the labs

- [OpenRouter: API parameters (temperature, seed, logprobs, top_logprobs)](https://openrouter.ai/docs/api-reference/parameters)
- [OpenRouter: API rate limits](https://openrouter.ai/docs/api-reference/limits)
- [OpenRouter: LFM3-1.7B (free), the default hosted model of the labs](https://openrouter.ai/liquid/lfm-3-1.7b:free)
- [Hugging Face Tokenizers documentation](https://huggingface.co/docs/tokenizers/index)
- [tiktoken](https://github.com/openai/tiktoken)

---

SDAIA Academy · Data & AI Foundations Track · How Machine Learning and Language Models Work

Course version 2027.2.0 · engine 1.0.4 · built 2026-12-15 · commit 2ccee8b
