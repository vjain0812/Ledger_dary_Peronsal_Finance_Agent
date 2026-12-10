"""Compare independent human rubric scores with judge scores for the same baseline answers."""

import argparse
import json
from pathlib import Path
from statistics import mean

from app.evaluation.__main__ import FIXES, Grade


def compare(report: dict, ratings: dict):
    cases = {row["id"]: row for row in report["runs"]["baseline"]["cases"]}
    if not ratings:
        raise ValueError("Supply human ratings keyed by case ID.")
    differences = {}
    for case_id, raw in ratings.items():
        if case_id not in cases or "grade" not in cases[case_id]:
            raise ValueError(f"No graded baseline answer for {case_id}")
        human = Grade.model_validate(raw)
        judge = Grade.model_validate(cases[case_id]["grade"])
        differences[case_id] = {k: getattr(judge, k) - getattr(human, k) for k in FIXES}
    return {
        "matched_cases": len(differences),
        "judge_minus_human": differences,
        "mean_absolute_difference": {k: mean(abs(d[k]) for d in differences.values()) for k in FIXES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("human_ratings", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(compare(json.loads(args.report.read_text()), json.loads(args.human_ratings.read_text())), indent=2)
    )
