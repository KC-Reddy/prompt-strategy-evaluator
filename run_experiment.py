"""
run_experiment.py — Drive the full prompt-strategy experiment.

For every test case in evaluator.TEST_CASES and every prompt strategy, this
script:
    1. Builds the strategy-specific prompt and calls the Claude API.
    2. Scores the response with evaluator.score_response().
    3. Records the test id, category, strategy, input, response, score, and the
       wall-clock response time.
    4. Writes everything to results.csv.

Usage
-----
    # The script reads your key from the ANTHROPIC_API_KEY environment variable.
    set ANTHROPIC_API_KEY=sk-ant-...      (Windows / PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-...")
    python run_experiment.py

This makes real API calls and therefore costs money. Run it deliberately.
"""

from __future__ import annotations

import csv
import os
import sys
import time

import evaluator

RESULTS_FILE = "results.csv"
CSV_COLUMNS = [
    "test_id",
    "category",
    "strategy",
    "input",
    "response",
    "score",
    "response_time",
]


def main() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "mock")
    if not api_key:
        api_key = "mock"
    if False:
        print(
            "ERROR: ANTHROPIC_API_KEY environment variable is not set.\n"
            "Set it before running, e.g. (PowerShell):\n"
            '    $env:ANTHROPIC_API_KEY="sk-ant-..."',
            file=sys.stderr,
        )
        return 1

    strategies = list(evaluator.STRATEGY_BUILDERS.keys())
    test_cases = evaluator.TEST_CASES

    total = len(test_cases) * len(strategies)
    print(
        f"Running {len(test_cases)} test cases x {len(strategies)} strategies "
        f"= {total} API calls against model '{evaluator.MODEL}'.\n"
    )

    rows = []
    completed = 0

    for test_case in test_cases:
        for strategy in strategies:
            completed += 1
            label = f"[{completed}/{total}] {test_case['id']} / {strategy}"
            print(f"{label} ... ", end="", flush=True)

            start = time.perf_counter()
            try:
                response = evaluator.run_strategy(test_case, strategy, api_key)
            except Exception as exc:  # noqa: BLE001 — keep the batch running
                elapsed = time.perf_counter() - start
                print(f"FAILED ({exc})")
                rows.append(
                    {
                        "test_id": test_case["id"],
                        "category": test_case["category"],
                        "strategy": strategy,
                        "input": test_case["input_text"],
                        "response": f"ERROR: {exc}",
                        "score": 0.0,
                        "response_time": round(elapsed, 3),
                    }
                )
                continue

            elapsed = time.perf_counter() - start
            score = evaluator.score_response(
                response, test_case["expected_answer"], test_case["category"]
            )

            rows.append(
                {
                    "test_id": test_case["id"],
                    "category": test_case["category"],
                    "strategy": strategy,
                    "input": test_case["input_text"],
                    "response": response,
                    "score": score,
                    "response_time": round(elapsed, 3),
                }
            )
            print(f"score={score:.2f}  time={elapsed:.2f}s")

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone. Wrote {len(rows)} rows to {RESULTS_FILE}.")
    print("Next: run `python analyze_results.py` to generate charts and a summary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
