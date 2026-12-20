# The published agent result: TheAgentCompany

Xu and others (2024), "TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks",
arXiv:2412.14161 (first version December 2024). https://arxiv.org/abs/2412.14161

- **The tasks.** 175 tasks of a simulated small software company: engineering, project management, data
  science, administration, human resources, finance. The agent works through a browser, a terminal and a chat
  with simulated colleagues.
- **The harness.** OpenHands CodeAct agent, release 0.14.2, the same for every model in the main table of
  the paper's first version.
  The simulated colleagues and the grading of written work are run by another model (Claude 3.5 Sonnet).
- **The checkpoints.** Each task is cut into checkpoints, each worth points. The evaluator records the points
  awarded for every checkpoint.
- **Two scores.** The *full completion* score of a task is 1 when every checkpoint is passed, 0 otherwise. The
  *partial completion* score of a task is `0.5 × points awarded / points available + 0.5 × full completion`.
  Both are averaged over the 175 tasks.

| Model (same harness) | Success (full completion) | Score (partial completion) |
|---|---|---|
| Claude 3.5 Sonnet | 24.0% | 34.4% |
| Llama 3.1 405B | 7.4% | 14.1% |

(Table 3 of the paper's first version. The other models of the table are left out here. Later versions add newer
models, run on a newer release of the harness.)

The per-task evaluator records of every run are public:
https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/20241217_OpenHands-0.14.2-llama-3.1-405b

`task_logs.csv` is taken from them, one row per task: `checkpoints`, `points_total` (points available) and
`points_awarded`. `_tools/fetch_claim.py` downloads them again.
