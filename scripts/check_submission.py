import argparse
import sys
from collections import Counter
from pathlib import Path

from jsonschema import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate import validate_rows
from src.validation import index_rows, read_jsonl


PAPER_COUNTS = {"P023": 6, "P050": 6}
FILES = {
    "manual": ("annotation", "manual"),
    "llm_raw": ("prediction", None),
    "llm_corrected": ("annotation", "llm_corrected"),
    "reviews": ("review", None),
    "final_annotations": ("annotation", "final"),
}


def main():
    parser = argparse.ArgumentParser(description="Check the 12-claim manual and baseline submission.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/submission"))
    parser.add_argument("--require-final", action="store_true", help="Require completed independent review")
    parser.add_argument("--require-agent", action="store_true",
                        help="Also require complete agent predictions and confirmed human corrections")
    args = parser.parse_args()
    directory = args.data_dir
    errors = []
    try:
        inputs = validate_rows("input", directory / "inputs.jsonl")
        papers = Counter(row["paper_id"] for row in inputs.values())
        if papers != PAPER_COUNTS:
            errors.append(f"inputs.jsonl: expected {PAPER_COUNTS}, found {dict(papers)}")
        sources = index_rows(read_jsonl(directory / "paper_sources.jsonl"), "paper_id")
        for paper in papers:
            if paper not in sources:
                errors.append(f"{paper}: missing source metadata")

        submissions = {}
        files = FILES.copy()
        if args.require_agent:
            files.update(agent_raw=("prediction", None), agent_corrected=("annotation", "agent_corrected"))
        for name, (kind, expected_method) in files.items():
            path = directory / f"{name}.jsonl"
            rows = validate_rows(kind, path, inputs)
            submissions[name] = rows
            missing = sorted(inputs.keys() - rows.keys())
            if missing:
                errors.append(f"{path}: missing IDs: {', '.join(missing)}")
            if expected_method is not None:
                for ident, row in rows.items():
                    if row["method"] != expected_method:
                        errors.append(f"{path}: {ident}: expected method {expected_method}")
                    if args.require_agent and name in {"llm_corrected", "agent_corrected"} and (
                        row["review_status"] not in {"agreed", "resolved"}
                        or row["annotator_id"] in {"draft", "pending"}
                    ):
                        errors.append(f"{path}: {ident}: human correction not confirmed")

        pending = []
        for ident, review in submissions["reviews"].items():
            manual = submissions["manual"].get(ident)
            final = submissions["final_annotations"].get(ident)
            if manual and review["author_id"] != manual["annotator_id"]:
                errors.append(f"reviews.jsonl: {ident}: author_id differs from the manual annotation")
            independent = review["source_checked"] and review["reviewer_id"] not in {review["author_id"], "pending"}
            if review["source_checked"] and not independent:
                errors.append(f"reviews.jsonl: {ident}: source check must identify an independent reviewer")
            final_ready = final and final["review_status"] in {"agreed", "resolved"}
            if final_ready and not independent:
                errors.append(f"final_annotations.jsonl: {ident}: final status requires independent review")
            if final_ready and independent and (
                final["annotator_id"] != review["author_id"] or final["reviewer_id"] != review["reviewer_id"]
            ):
                errors.append(f"final_annotations.jsonl: {ident}: author or reviewer differs from reviews.jsonl")
            if final_ready and review["agreed"] and manual and (
                final["verdict"] != manual["verdict"]
                or set(final["supporting_eids"]) != set(manual["supporting_eids"])
            ):
                errors.append(f"final_annotations.jsonl: {ident}: agreed review differs from manual labels")
            if not independent or not final_ready:
                pending.append(ident)
        if pending and args.require_final:
            errors.append(f"Independent review or final agreement pending: {', '.join(sorted(pending))}")
    except (OSError, ValueError, ValidationError, KeyError) as error:
        parser.exit(1, f"{error}\n")

    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"Validated {len(inputs)} claims across {len(papers)} papers in {len(files)} submission files.")
    if pending:
        print(f"Independent review or final agreement pending for {len(pending)}/{len(inputs)} claims.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
