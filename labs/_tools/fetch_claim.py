"""Re-download the per-task results that Lab 3.4 recomputes (trainer tool; the lab itself reads the supplied copy).

    uv run python _tools/fetch_claim.py

Source: the public experiment logs of TheAgentCompany benchmark (Xu and others, 2024), run
20241217_OpenHands-0.14.2-llama-3.1-405b: one evaluator record per task, with the points of each checkpoint.
https://github.com/TheAgentCompany/experiments/tree/main/evaluation/1.0.0/20241217_OpenHands-0.14.2-llama-3.1-405b

Writes data/claim/task_logs.csv: one row per task, the checkpoints it has, the points available and the points
the agent was awarded. Nothing else is taken from the records.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.request
from pathlib import Path

RUN = "20241217_OpenHands-0.14.2-llama-3.1-405b"
LISTING = f"https://api.github.com/repos/TheAgentCompany/experiments/contents/evaluation/1.0.0/{RUN}/results"
OUT = Path(__file__).resolve().parents[1] / "data" / "claim" / "task_logs.csv"


def get(url: str, tries: int = 10) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "course-lab-tool"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def main() -> None:
    files = json.loads(get(LISTING))
    rows = []
    for f in sorted(files, key=lambda x: x["name"]):
        rec = json.loads(get(f["download_url"]))
        task = f["name"].removeprefix("eval_").removesuffix(".json").removesuffix("-image")
        final = rec["final_score"]
        rows.append({"task_id": task, "category": task.split("-")[0], "checkpoints": len(rec["checkpoints"]),
                     "points_total": final["total"], "points_awarded": final["result"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="\n", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} tasks to data/claim/task_logs.csv")


if __name__ == "__main__":
    main()
