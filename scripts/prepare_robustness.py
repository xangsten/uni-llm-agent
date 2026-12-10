"""Generate whitespace and claim variants for human review before scoring."""
import argparse
import json
import re
import sys
from pathlib import Path
from textwrap import fill

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.validation import ROOT, index_rows, read_jsonl, write_jsonl

PARAPHRASES = {
    "P023_v2_c01": (
        "On D-GARA-152, some agents change rank when ordered by robust success rate under "
        "interruptions instead of uninterrupted task performance, which only partly captures robustness."
    ),
    "P023_v2_c03": (
        "The option to dismiss a disruption can hide weaknesses in handling it. For each of the two models "
        "in the interaction-mode comparison, robustness fell when the harder response was the sole option."
    ),
    "P023_v2_c05": (
        "For the five tested models, the mean task success rate was about 17.5 percentage points "
        "lower with interruptions than without them."
    ),
    "P023_v2_c06": (
        "In the GPT-4o case, relaunching the crashed app and restoring the same view could still leave "
        "the task unfinished when the agent relied on earlier actions that no longer reflected the UI state."
    ),
    "P050_v2_c01": (
        "For the same four open-source models on ARC-Challenge, judging with an LLM instead of a heuristic "
        "increased the mean Spearman rank correlation across templates from roughly 0.30 to roughly 0.92."
    ),
    "P050_v2_c02": (
        "Different prompt templates can draw out equivalent correct answers. A strict matcher may score them "
        "differently and overstate sensitivity to wording, while a judge can recognize that their meanings agree."
    ),
    "P050_v2_c03": (
        "On MATH, a heuristic tailored to symbolic equivalence can be about as insensitive to prompt phrasing "
        "as LLM judging, measured by both accuracy variation and consistency of model rankings."
    ),
    "P050_v2_c04": (
        "Across paraphrased prompts in the sample reviewed by people, human correctness judgments were usually "
        "consistent, and the LLM judge showed close overall agreement with the human majority decisions."
    ),
}

STUDY_PARAPHRASES = {
    "P023_c01": "For each of the five models tested on D-GARA-152, task success was higher "
    "without interruptions than with them.",
    "P023_c02": "With screenshots and XML, the task success rates of Gemini2.5-flash were "
    "80.26% in uninterrupted runs and 68.42% in runs with interruptions.",
    "P023_c05": "Averaged over the five tested models, task success with interruptions "
    "was more than 17.5 percentage points lower than task success without interruptions.",
    "P023_c06": "D-GARA-152 provides English and Chinese evaluation and includes "
    "152 tasks spanning seven Android applications.",
    "P050_c01": "For the same four open-source models tested on ARC-Challenge, the mean "
    "Spearman rank correlation across prompt templates increased from roughly 0.30 to "
    "roughly 0.92 when an LLM judge replaced heuristic evaluation.",
    "P050_candidate02": "On MATH, changing the prompt template affected accuracy and model "
    "rankings about as little with the symbolic-equivalence heuristic as with the LLM judge.",
    "P050_candidate03": "The results of LLM-as-a-Judge evaluations remain robust when a different "
    "model acts as the judge.",
    "P050_candidate07": "For NarrativeQA scored by the heuristic, the Spearman correlations "
    "between model rankings under different prompt templates averaged roughly 0.40.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", action="store_true", help="Use the current submission claims")
    args = parser.parse_args()
    directory = ROOT / ("data/study/robustness" if args.study else "data/demo/v2_bm25/robustness")
    manifest_path = directory / "manifest.jsonl"
    existing = index_rows(read_jsonl(manifest_path), "variant_instance_id") if manifest_path.exists() else {}
    reviewed = {ident: row for ident, row in existing.items() if row["semantic_equivalence_checked"]}
    inputs = index_rows(read_jsonl(ROOT / ("data/submission/inputs.jsonl" if args.study
                                         else "data/demo/v2_bm25/inputs.jsonl")))
    paraphrases = STUDY_PARAPHRASES if args.study else PARAPHRASES
    variants, manifest = [], []
    formatted = {}
    for ident, text in paraphrases.items():
        row = inputs[ident]
        paper_id = row["paper_id"]
        if paper_id not in formatted:
            paper = paper_for(row)
            target = ROOT / "data/robustness/papers" / f"{paper_id}_study_formatted.json" if args.study else (
                ROOT / "data/robustness/papers" / f"{paper_id}_formatted.json"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            blocks = [{**block, "text": re.sub(r"[ \t]+", "  ", block["text"])}
                      for block in paper["blocks"]]
            if args.study:
                # Wrap prose without touching table rows or any non-whitespace character.
                blocks = [
                    {**block, "text": "\n".join(fill(line, width=76, break_long_words=False,
                        break_on_hyphens=False) for line in block["text"].split("\n"))}
                    if block["kind"] == "text" else block
                    for block in blocks
                ]
            target.write_text(json.dumps({**paper, "blocks": blocks}, ensure_ascii=False, indent=2)
                              + "\n", encoding="utf-8")
            formatted[paper_id] = str(target.relative_to(ROOT))
        for transformation, update in (
            ("claim_paraphrase", {"claim": {**row["claim"], "text": text}}),
            ("article_format", {"article_path": formatted[paper_id]}),
        ):
            variant_id = f"{ident}__{transformation}"
            variants.append({**row, **update, "instance_id": variant_id})
            manifest.append({"source_instance_id": ident, "variant_instance_id": variant_id,
                             "transformation": transformation, "semantic_equivalence_checked": False,
                             "checked_by": None})
    if reviewed:
        saved = index_rows(read_jsonl(directory / "inputs.jsonl"))
        generated = index_rows(manifest, "variant_instance_id")
        for variant in variants:
            ident = variant["instance_id"]
            if ident in reviewed and (
                saved.get(ident) != variant
                or any(reviewed[ident][field] != generated[ident][field]
                       for field in ("source_instance_id", "variant_instance_id", "transformation"))
            ):
                raise SystemExit(f"Reviewed variant would change: {ident}")
        if reviewed.keys() - generated.keys():
            raise SystemExit("Regeneration would remove reviewed variants")
    write_jsonl(directory / "inputs.jsonl", variants)
    write_jsonl(manifest_path, (reviewed.get(row["variant_instance_id"], row) for row in manifest))
    print(f"{len(variants)} variants over {len(paraphrases)} claims, {len(reviewed)} reviews preserved")


if __name__ == "__main__":
    main()
