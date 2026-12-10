"""Measure ranked block recall against reference IDs without calling a verifier."""
import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.retrieval import BM25, E5, E5_MAX_TOKENS, E5_MODEL, E5_REVISION, RRF_K, E5Encoder, Hybrid
from src.validation import ROOT, check_evidence, index_rows, read_jsonl, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-id", required=True, help="Evaluate only claims from this paper")
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/demo/v2_bm25/inputs.jsonl")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/demo/independent_reference.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    inputs = index_rows(row for row in read_jsonl(args.inputs) if row["paper_id"] == args.paper_id)
    if not inputs:
        parser.error(f"No claims for {args.paper_id}")
    reference = index_rows(
        row for row in read_jsonl(args.reference) if row["instance_id"] in inputs
    )
    if reference.keys() != inputs.keys():
        parser.error(f"Missing reference rows: {sorted(inputs.keys() - reference.keys())}")
    paths = {row["article_path"] for row in inputs.values()}
    if len(paths) != 1:
        parser.error("Use inputs for one canonical article version per evaluation")
    for ident, row in inputs.items():
        paper = paper_for(row)
        validate("prediction", reference[ident])
        check_evidence(reference[ident]["predicted_eids"], {block["bid"] for block in paper["blocks"]})

    encoder = E5Encoder()
    blocks = paper["blocks"]
    bm25, e5 = BM25(blocks), E5(blocks, encoder)
    report = {
        "paper_id": args.paper_id,
        "claims": len(inputs),
        "top_k": args.top_k,
        "context_budget_applied": False,
        "paper_sha256": hashlib.sha256((ROOT / next(iter(paths))).read_bytes()).hexdigest(),
        "inputs_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "embedding_model": E5_MODEL,
        "embedding_revision": E5_REVISION,
        "embedding_max_tokens": E5_MAX_TOKENS,
        "device": encoder.device,
        "torch_version": version("torch"),
        "transformers_version": version("transformers"),
        "rrf_k": RRF_K,
        "methods": {},
    }
    for name, retriever in (("bm25", bm25), ("e5", e5), ("hybrid", Hybrid(bm25, e5))):
        claims = []
        for ident, row in inputs.items():
            relevant = set(reference[ident]["predicted_eids"])
            ranked = retriever.rank(row["claim"]["text"])[:args.top_k]
            hits = relevant & {block["bid"] for block, _ in ranked}
            claims.append({
                "instance_id": ident,
                "reference_eids": sorted(relevant),
                "ranking": [{"bid": block["bid"], "score": score} for block, score in ranked],
                "hits": len(hits),
                "recall": len(hits) / len(relevant) if relevant else None,
            })
        total = sum(len(claim["reference_eids"]) for claim in claims)
        hits = sum(claim["hits"] for claim in claims)
        recalls = [claim["recall"] for claim in claims if claim["recall"] is not None]
        report["methods"][name] = {
            "micro_recall": hits / total if total else None,
            "macro_recall": mean(recalls) if recalls else None,
            "hits": hits,
            "reference_blocks": total,
            "claims_with_reference_blocks": len(recalls),
            "claims": claims,
        }
        print(f"{name}: {hits}/{total} reference blocks", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
