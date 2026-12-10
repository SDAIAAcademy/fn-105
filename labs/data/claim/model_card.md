# The model card: Llama 3.1 (extract)

The facts below are taken from the published model card of Llama 3.1. Read the full card at its source:
https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md

| Read for | What the card says |
|---|---|
| Developer and release | Meta. Model release date: 23 July 2024. Sizes 8B, 70B and 405B; open weights under the Llama 3.1 Community License |
| Training data and cut-off | "A new mix of publicly available online data." Data freshness: the pretraining data has a cut-off of December 2023 |
| Supported languages | English, German, French, Italian, Portuguese, Hindi, Spanish and Thai. Use in other languages is listed as out of scope unless the developer fine-tunes and adds controls |
| Headline | The instruction-tuned models "outperform many of the available open source and closed chat models on common industry benchmarks" |

## Benchmarks reported for Llama 3.1 405B Instruct (from the card's table)

| Category | Benchmark | Shots | Metric | Score |
|---|---|---|---|---|
| General | MMLU | 5 | macro_avg/acc | 87.3 |
| Tool use | API-Bank | 0 | acc | 92.0 |
| Tool use | BFCL | 0 | acc | 88.5 |
| Tool use | Gorilla Benchmark API Bench | 0 | acc | 35.3 |
| Tool use | Nexus | 0 | macro_avg/acc | 58.7 |

The card states the benchmark, the number of examples shown (shots) and the metric. It does not say whether
the test items could have been in the pretraining text.
