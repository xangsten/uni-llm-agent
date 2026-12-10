"""Recompute the current study metrics from stored predictions and ranking logs."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score import ratio, robustness, score
from scripts.validate import validate_rows
from src.paper_loader import paper_for
from src.validation import ROOT, index_rows, read_jsonl

STUDY = ROOT / "data/study"
SUBMISSION = ROOT / "data/submission"


def read_rankings(path, inputs, gold):
    methods = {}
    for row in read_jsonl(path):
        instance = inputs[row["instance_id"]]
        records = methods.setdefault(row["mode"], {})
        ident = row["instance_id"]
        if ident in records or row["paper_id"] != instance["paper_id"]:
            raise ValueError(f"Duplicate or mismatched ranking {row['mode']}/{ident}")
        available = {block["bid"] for block in paper_for(instance)["blocks"]}
        for field in ("top8", "context"):
            bids = [record["bid"] for record in row[field]]
            if len(bids) != len(set(bids)) or set(bids) - available:
                raise ValueError(f"Invalid {field} block IDs for {ident}")
        if len(row["top8"]) > 8:
            raise ValueError(f"Ranking exceeds eight positions: {ident}")
        records[ident] = row
    if methods.keys() != {"bm25", "e5", "hybrid"}:
        raise ValueError("Rankings must cover BM25, E5 and hybrid")
    if any(rows.keys() != gold.keys() for rows in methods.values()):
        raise ValueError("Every search strategy must rank all claims")
    return methods


def retrieval_metrics(rankings, gold):
    results = {}
    total = sum(len(row["supporting_eids"]) for row in gold.values())
    for key, limit in (("recall@1", 1), ("recall@3", 3), ("recall@5", 5),
                       ("recall@8", 8), ("context_recall", None)):
        hits, per_claim = 0, []
        for ident, annotation in gold.items():
            relevant = set(annotation["supporting_eids"])
            ranked = rankings[ident]["context"] if limit is None else rankings[ident]["top8"][:limit]
            count = len(relevant & {record["bid"] for record in ranked})
            hits += count
            if relevant:
                per_claim.append(count / len(relevant))
        results[key] = {"micro": ratio(hits, total), "macro": mean(per_claim) if per_claim else None,
                        "macro_claims": len(per_claim)}
    return results


def correction_metrics(raw, corrected):
    verdicts, selections, adds, removes, rationale = 0, 0, 0, 0, 0
    for ident, row in corrected.items():
        prediction = raw[ident]
        before, after = set(prediction["predicted_eids"]), set(row["supporting_eids"])
        verdicts += prediction["verdict"] != row["verdict"]
        selections += before != after
        adds += len(after - before)
        removes += len(before - after)
        rationale += prediction["rationale_short"] != row["rationale"]
    return {
        "correction_records": len(corrected),
        "confirmed_human_records": sum(row["review_status"] in {"agreed", "resolved"}
                                       and row["annotator_id"] not in {"draft", "pending"}
                                       for row in corrected.values()),
        "verdict_changes": verdicts, "evidence_set_changes": selections,
        "evidence_added": adds, "evidence_removed": removes, "rationale_changes": rationale,
        "confirmed_timed_records": sum(row["review_status"] in {"agreed", "resolved"}
                                       and row["annotator_id"] not in {"draft", "pending"}
                                       and row["human_minutes"] > 0 for row in corrected.values()),
        "recorded_minutes": sum(row["human_minutes"] for row in corrected.values()
                                if row["review_status"] in {"agreed", "resolved"}
                                and row["annotator_id"] not in {"draft", "pending"}
                                and row["human_minutes"] > 0),
    }


def main():
    inputs = validate_rows("input", SUBMISSION / "inputs.jsonl")
    gold = validate_rows("annotation", SUBMISSION / "final_annotations.jsonl", inputs)
    if inputs.keys() != gold.keys() or any(row["review_status"] not in {"agreed", "resolved"}
                                          for row in gold.values()):
        raise SystemExit("The current study requires complete, agreed human reference labels.")
    ablation = ROOT / "data/demo/critic_ablation_deepseek"
    files = {f"baseline_{mode}": STUDY / "retrieval" / f"baseline_{mode}.jsonl"
             for mode in ("bm25", "e5", "hybrid")}
    files.update(agent_without_search=ablation / "without_search.jsonl",
                 agent_with_search=ablation / "with_search.jsonl",
                 legacy_baseline=SUBMISSION / "llm_raw.jsonl")
    predictions = {name: validate_rows("prediction", path, inputs) for name, path in files.items()}
    for name, rows in predictions.items():
        if rows.keys() != gold.keys():
            raise ValueError(f"{name} lacks {sorted(gold.keys() - rows.keys())}")
    rankings = read_rankings(STUDY / "retrieval" / "rankings.jsonl", inputs, gold)
    groups = {"all": gold}
    for paper_id in ("P023", "P050"):
        groups[paper_id] = {i: row for i, row in gold.items() if inputs[i]["paper_id"] == paper_id}
    results = {
        "reference": str((SUBMISSION / "final_annotations.jsonl").relative_to(ROOT)),
        "reference_sha256": hashlib.sha256((SUBMISSION / "final_annotations.jsonl").read_bytes()).hexdigest(),
        "inputs_sha256": hashlib.sha256((SUBMISSION / "inputs.jsonl").read_bytes()).hexdigest(),
        "prediction_quality": {group: {name: score(labels, rows) for name, rows in predictions.items()}
                               for group, labels in groups.items()},
        "retrieval_quality": {group: {name: retrieval_metrics(rows, labels) for name, rows in rankings.items()}
                              for group, labels in groups.items()},
        "human_correction_audit": {
            "baseline": correction_metrics(predictions["legacy_baseline"],
                                           validate_rows("annotation", SUBMISSION / "llm_corrected.jsonl", inputs)),
            "agent": correction_metrics(predictions["agent_with_search"],
                                        validate_rows("annotation", SUBMISSION / "agent_corrected.jsonl", inputs)),
        },
    }
    variants_dir = STUDY / "robustness"
    variant_inputs = validate_rows("input", variants_dir / "inputs.jsonl")
    manifest = index_rows(read_jsonl(variants_dir / "manifest.jsonl"), "variant_instance_id")
    variants = validate_rows("prediction", variants_dir / "predictions.jsonl", variant_inputs)
    if not (variants.keys() == manifest.keys() == variant_inputs.keys()):
        raise ValueError("Every planned variant needs a prediction and a manifest entry")
    expected = {"claim_paraphrase", "article_format"}
    transformations = {}
    for row in manifest.values():
        transformations.setdefault(row["source_instance_id"], set()).add(row["transformation"])
    if len(transformations) < 8 or any(value != expected for value in transformations.values()):
        raise ValueError("The study requires both transformations for at least eight source claims")
    pending = [ident for ident, row in manifest.items()
               if row["semantic_equivalence_checked"] is not True or not row.get("checked_by")]
    results["robustness"] = {
        "status": "provisional" if pending else "human_equivalence_confirmed",
        "unreviewed_variants": pending,
        "metrics": robustness(gold, predictions["agent_with_search"], variants, manifest),
    }
    (STUDY / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    print("Saved study metrics for", len(gold), "claims and", len(variants), "variants")


if __name__ == "__main__":
    main()
