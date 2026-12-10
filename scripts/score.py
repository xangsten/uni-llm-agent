import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation import index_rows, read_jsonl, schema, validate


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def score(gold, predictions):
    confusion = Counter()
    overlaps = predicted_count = gold_count = exact_sets = 0
    for ident, target in gold.items():
        prediction = predictions[ident]
        confusion[target["verdict"], prediction["verdict"]] += 1
        expected = set(target["supporting_eids"])
        actual = set(prediction["predicted_eids"])
        overlaps += len(expected & actual)
        predicted_count += len(actual)
        gold_count += len(expected)
        exact_sets += expected == actual
    labels = schema("prediction")["properties"]["verdict"]["enum"]
    by_class = {}
    for label in labels:
        true_positive = confusion[label, label]
        support = sum(confusion[label, prediction] for prediction in labels)
        predicted = sum(confusion[target, label] for target in labels)
        by_class[label] = {
            "support": support,
            "predicted": predicted,
            "true_positive": true_positive,
            "false_positive": predicted - true_positive,
            "false_negative": support - true_positive,
            "precision": ratio(true_positive, predicted),
            "recall": ratio(true_positive, support),
            "f1": ratio(2 * true_positive, support + predicted),
        }
    class_f1 = [row["f1"]["value"] for row in by_class.values() if row["f1"]["value"] is not None]
    return {
        "verdict_accuracy": ratio(sum(confusion[label, label] for label in labels), len(gold)),
        "verdict_macro_f1": mean(class_f1) if class_f1 else None,
        "verdict_by_class": by_class,
        "confusion_true_by_predicted": {
            true: {predicted: confusion[true, predicted] for predicted in labels} for true in labels
        },
        "evidence_micro_precision": ratio(overlaps, predicted_count),
        "evidence_micro_recall": ratio(overlaps, gold_count),
        "evidence_micro_f1": ratio(2 * overlaps, predicted_count + gold_count),
        "evidence_exact_match": ratio(exact_sets, len(gold)),
    }


def robustness(gold, original, variants, manifest):
    result = {}
    for transformation in sorted({row["transformation"] for row in manifest.values()}):
        pairs = [(row["source_instance_id"], ident) for ident, row in manifest.items()
                 if row["transformation"] == transformation]
        source_rows = {source: original[source] for source, _ in pairs}
        variant_rows = {source: variants[ident] for source, ident in pairs}
        if len(pairs) != len(source_rows):
            raise ValueError(f"Duplicate variants for {transformation}")
        target = {source: gold[source] for source in source_rows}
        original_metrics = score(target, source_rows)
        variant_metrics = score(target, variant_rows)
        pairs_of_eids = [(set(original[s]["predicted_eids"]), set(variants[v]["predicted_eids"]))
                         for s, v in pairs]
        deltas = {}
        for metric in ("verdict_accuracy", "evidence_micro_precision", "evidence_micro_recall",
                       "evidence_micro_f1", "evidence_exact_match"):
            initial = original_metrics[metric]["value"]
            changed = variant_metrics[metric]["value"]
            deltas[metric] = changed - initial if initial is not None and changed is not None else None
        result[transformation] = {
            "original": original_metrics, "variant": variant_metrics, "quality_delta": deltas,
            "verdict_stability": ratio(sum(original[s]["verdict"] == variants[v]["verdict"]
                                           for s, v in pairs), len(pairs)),
            "evidence_stability": ratio(sum(set(original[s]["predicted_eids"]) ==
                                            set(variants[v]["predicted_eids"])
                                            for s, v in pairs), len(pairs)),
            "evidence_mean_jaccard": mean(len(a & b) / len(a | b) if a or b else 1.0
                                          for a, b in pairs_of_eids),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Score exact block IDs and claim verdicts.")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--gold-kind", choices=("annotation", "prediction"), default="annotation",
                        help="Use supporting_eids from annotations or predicted_eids from a model reference")
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--variants", type=Path)
    parser.add_argument("--allow-unreviewed", action="store_true",
                        help="Calculate provisional stability metrics before human equivalence review")
    args = parser.parse_args()
    if bool(args.manifest) != bool(args.variants):
        parser.error("--manifest and --variants must be passed together")
    gold = index_rows(read_jsonl(args.gold))
    pred = index_rows(read_jsonl(args.pred))
    if not gold or gold.keys() != pred.keys():
        parser.error(f"Gold/prediction IDs must match and be nonempty; missing={sorted(gold.keys() - pred.keys())}, extra={sorted(pred.keys() - gold.keys())}")
    for row in gold.values():
        validate(args.gold_kind, row)
    if args.gold_kind == "prediction":
        gold = {ident: {**row, "supporting_eids": row["predicted_eids"]} for ident, row in gold.items()}
    for row in pred.values():
        validate("prediction", row)
    result = score(gold, pred)
    if args.manifest:
        manifest = index_rows(read_jsonl(args.manifest), "variant_instance_id")
        variants = index_rows(read_jsonl(args.variants))
        if not manifest or manifest.keys() != variants.keys():
            parser.error("Variant IDs must match a nonempty manifest")
        pending = sum(row["semantic_equivalence_checked"] is not True or not row.get("checked_by")
                      for row in manifest.values())
        if pending and not args.allow_unreviewed:
            parser.error("Variant equivalence checks are pending")
        for row in variants.values():
            validate("prediction", row)
        result["robustness"] = robustness(gold, pred, variants, manifest)
        result["robustness_unreviewed_variants"] = pending
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
