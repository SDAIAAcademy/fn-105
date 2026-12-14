<!-- academy:title -->
# How Machine Learning and Language Models Work

كيف يعمل تعلم الآلة والنماذج اللغوية

Data & AI Foundations Track · SDAIA Academy · FN-105 · Level 100

Train, validate and question a model on 5,000 repair tickets, then measure a language model before trusting it

Participants find out how models are made and where they fail by doing the work in small steps. The case is the after-sales service of a fictional home-appliance retailer. They fit a nearest-neighbour rule and a line by hand, then train and validate a classifier that predicts which repair tickets need a second visit, overfit it on purpose, see how leakage inflates a score and tell predictive tasks from generative ones. They then count tokens in Arabic and English, sample from a small open-weight model, test recall across a long warranty document, and check a published model claim against its evidence.

**Format:** Intensive: 3 teaching days of four sessions and a capstone day, with guided pre-work and a tracked follow-up task

**Course page:** https://sdaiaacademy.github.io/fn-105/
<!-- /academy:title -->

## Outcomes

| | Outcomes | Level | Evidence |
|---|---|---|---|
| LO1 | Explain how a supervised model fits labelled examples by reducing a loss, and why its score on training data overstates its score on new data, given a nearest-neighbour rule and a line fitted by hand to twelve tickets | Awareness | a worked sheet and a two-sentence explanation checked against a rubric |
| LO2 | Use a train, validation and test split and cross-validation to compare a baseline with two models, given 5,000 synthetic repair tickets | Applied | a results table with the baseline, the spread over folds and the chosen model |
| LO3 | Recognise target, duplicate and temporal leakage and explain how each inflates a score, and mark which columns exist at the moment of prediction, given a demonstration on the repair tickets and a data dictionary | Awareness | a leakage note with the score before and after each fix, and a column sheet marking what is known at dispatch |
| LO4 | Compute precision, recall and the cost of errors at several thresholds and choose one for a stated cost, given validation predictions and the service's cost of a missed second visit | Applied | a threshold table and the chosen threshold with its expected cost |
| LO5 | Describe how a language model splits text into tokens, predicts and samples the next token, and uses its context window, and tell a generative task from a predictive one, given logged runs of a small open-weight model on Arabic and English text | Awareness | a behaviour sheet in which every claim cites a logged run |
| LO6 | Identify the limits of a model claim, including fabrication, knowledge cut-off, benchmark contamination and partial versus complete credit, given a published model card and a launch claim | Awareness | a one-page evidence brief stating what the number supports and what it does not |

<!-- academy:units -->
## Units

| Unit | Title | Sessions | Slides |
|---|---|---|---|
| Day 1 | Models from examples | Learning by hand; Training and testing; Overfitting on purpose; Thresholds and the cost of errors | [`slides/day1.html`](slides/day1.html) |
| Day 2 | Evaluation and leakage | Cross-validation; How leakage inflates a score; Error by subgroup; Tokens and next-token prediction | [`slides/day2.html`](slides/day2.html) |
| Day 3 | Language models and their limits | Sampling and variability; Context and recall; Fabrication and grounding; Reading AI evidence | [`slides/day3.html`](slides/day3.html) |
| Capstone | Capstone: the modelling report and its defence |  | [`slides/capstone.html`](slides/capstone.html) |
<!-- /academy:units -->

## Case study

**A home-appliance retailer's after-sales service.** The case organisation is a fictional home-appliance retailer and its after-sales service, which repairs appliances at home in five coded regions (R1 to R5). Every lab works on its 5,000 synthetic repair tickets, on the second-visit model (it predicts which tickets need a second visit), on the bilingual warranty policy that a small open-weight language model, the warranty assistant, is measured against, and, in the last session, on a real published claim: the launch announcement of Llama 3.1 405B, its model card, and the TheAgentCompany agent benchmark recomputed from its public per-task logs. All case data are synthetic and generated with a fixed seed; the planted problems (three leaks, two subgroup effects) are listed for trainers in `labs/solutions/answer_key.md`.

The language model labs read logged runs supplied with the course and add a few live calls to a free hosted model. In this edition the supplied logs were written by a scripted stand-in and say so in every record; `labs/README.md` explains how a trainer replaces them with real logged runs.

<!-- academy:labs -->
## Labs

Every lab is a notebook in `labs/`. Open it in Google Colab from the course page, or run it locally with `uv`. Exercises raise `NotImplementedError` until they are done; the reference versions are in `labs/solutions/`.

| | Session | Lab | File |
|---|---|---|---|
| 1.1 | Day 1 · Session 1 | Twelve tickets by hand | [`D1_1_by_hand.ipynb`](labs/D1_1_by_hand.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_1_by_hand.ipynb) |
| 1.2 | Day 1 · Session 2 | Train, test and a baseline | [`D1_2_train_and_test.ipynb`](labs/D1_2_train_and_test.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_2_train_and_test.ipynb) |
| 1.3 | Day 1 · Session 3 | Overfit on purpose | [`D1_3_overfit.ipynb`](labs/D1_3_overfit.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_3_overfit.ipynb) |
| 1.4 | Day 1 · Session 4 | A threshold from the cost table | [`D1_4_threshold.ipynb`](labs/D1_4_threshold.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D1_4_threshold.ipynb) |
| 2.1 | Day 2 · Session 1 | Three models over five folds | [`D2_1_cross_validation.ipynb`](labs/D2_1_cross_validation.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_1_cross_validation.ipynb) |
| 2.2 | Day 2 · Session 2 | Leakage, shown once | [`D2_2_leakage.ipynb`](labs/D2_2_leakage.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_2_leakage.ipynb) |
| 2.3 | Day 2 · Session 3 | Error by appliance and region | [`D2_3_subgroups.ipynb`](labs/D2_3_subgroups.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_3_subgroups.ipynb) |
| 2.4 | Day 2 · Session 4 | Tokens and next-token probabilities | [`D2_4_tokens.ipynb`](labs/D2_4_tokens.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D2_4_tokens.ipynb) |
| 3.1 | Day 3 · Session 1 | Twenty samples at three temperatures | [`D3_1_sampling.ipynb`](labs/D3_1_sampling.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_1_sampling.ipynb) |
| 3.2 | Day 3 · Session 2 | One fact at five positions | [`D3_2_recall.ipynb`](labs/D3_2_recall.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_2_recall.ipynb) |
| 3.3 | Day 3 · Session 3 | Twenty questions, with and without the policy | [`D3_3_grounding.ipynb`](labs/D3_3_grounding.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_3_grounding.ipynb) |
| 3.4 | Day 3 · Session 4 | Recompute the claim | [`D3_4_evidence.ipynb`](labs/D3_4_evidence.ipynb) · [Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/fn-105/blob/main/labs/D3_4_evidence.ipynb) |
<!-- /academy:labs -->

## Capstone

A modelling report on a new synthetic dataset (baseline, two models, threshold, leakage check) and a behaviour sheet for one language model on the same case, submitted as a public repository whose README reports measured results, then a ten-minute defence

**Submission:** A link to a public GitHub repository: the modelling report notebook on the installation appointments (baseline, two models, threshold, leakage check), the behaviour sheet for one language model, the run logs with seeds, and a README that reports the measured results. The brief and the starter files are in `labs/capstone/`.

## Prerequisites

- FN-101 Python for Data and AI Work
- FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability
- Loads a table into a dataframe and computes a proportion

<!-- academy:tools -->
## Tools

Each line is a capability; the examples are interchangeable.

- **Machine learning library:** scikit-learn, tidymodels in R
- **Dataframes and plotting:** pandas with Matplotlib, Polars with seaborn
- **Free hosted endpoint for a small open-weight model:** a free hosted endpoint with a chat-completions style API that returns token probabilities (the labs default to LFM3-1.7B on OpenRouter's free tier), a free hosted notebook with the model already loaded
- **Tokeniser library:** Hugging Face tokenizers, tiktoken
- **Notebook environment:** JupyterLab, a free hosted notebook service such as Google Colab
<!-- /academy:tools -->

<!-- academy:sources -->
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
<!-- /academy:sources -->

### National references

- SDAIA AI Ethics Principles: https://sdaia.gov.sa/en/SDAIA/about/Documents/ai-principles.pdf
- SDAIA Generative AI Guidelines: for government https://sdaia.gov.sa/en/SDAIA/about/Files/GenAIGuidelinesForGovernmentENCompressed.pdf and for the public https://sdaia.gov.sa/en/SDAIA/about/Files/GenerativeAIPublicEN.pdf
- NDMO Data Classification Policy: https://sdaia.gov.sa/en/SDAIA/about/Documents/DataClassificationPolicy.pdf
