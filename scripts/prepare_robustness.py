"""Regenerate the archived v2 robustness variants for review before scoring."""
import json
import re
import sys
from pathlib import Path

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


def main():
    directory = ROOT / "data/robustness"
    manifest_path = directory / "manifest.jsonl"
    existing = index_rows(read_jsonl(manifest_path), "variant_instance_id")
    if any(row["semantic_equivalence_checked"] for row in existing.values()):
        raise SystemExit("The manifest contains reviewed variants. Keep those reviewed files for scoring.")
    inputs = index_rows(read_jsonl(ROOT / "data/demo/v2_bm25/inputs.jsonl"))
    variants, manifest = [], []
    formatted = {}
    for ident, text in PARAPHRASES.items():
        row = inputs[ident]
        paper_id = row["paper_id"]
        if paper_id not in formatted:
            paper = paper_for(row)
            target = directory / "papers" / f"{paper_id}_formatted.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            blocks = [{**block, "text": re.sub(r"[ \t]+", "  ", block["text"])}
                      for block in paper["blocks"]]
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
    write_jsonl(directory / "inputs.jsonl", variants)
    write_jsonl(manifest_path, manifest)
    print(f"{len(variants)} draft variants over {len(PARAPHRASES)} claims")


if __name__ == "__main__":
    main()
