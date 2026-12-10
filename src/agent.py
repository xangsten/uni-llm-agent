from src import baseline
from src.model import CRITIQUE, CRITIQUE_WITH_SEARCH, REVISE_AFTER_SEARCH
from src.validation import check_evidence


def check_summary(previous, prediction):
    previous_ids = set(previous["predicted_eids"])
    current_ids = set(prediction["predicted_eids"])
    return {
        "prediction": prediction,
        "removed_eids": sorted(previous_ids - current_ids),
        "added_eids": sorted(current_ids - previous_ids),
        "verdict_changed": previous["verdict"] != prediction["verdict"],
        "reason": prediction["rationale_short"],
    }


def predict(model, instance, blocks, *, retrieve_more=None, trace=None):
    trace = {} if trace is None else trace
    trace["stage"] = "verification"
    draft, verification = baseline.predict(model, instance, blocks)
    trace.update(verification)
    trace["stage"] = "initial_self_check"
    if retrieve_more is None:
        checked, call = model.predict(CRITIQUE, instance, blocks, draft)
    else:
        checked, call = model.predict(CRITIQUE_WITH_SEARCH, instance, blocks, draft, allow_followup=True)
    trace["model_calls"].append(call)
    check_evidence(checked["predicted_eids"], set(draft["predicted_eids"]))
    trace["initial_self_check"] = check_summary(draft, checked)
    final = checked
    query = call.get("followup_query")
    followup = {"status": "disabled" if retrieve_more is None else "not_requested"}
    trace["followup_retrieval"] = followup
    if query is not None and retrieve_more is not None:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            followup["status"] = "invalid_query"
            raise ValueError("Invalid followup_query from critic")
        query = " ".join(query.split())
    if retrieve_more is not None and checked["verdict"] == "insufficient" and not query:
        followup["status"] = "missing_query"
        raise ValueError("Critic returned insufficient without a follow-up query")
    if retrieve_more is not None and query:
        trace["stage"] = "followup_retrieval"
        initial_ids = {block["bid"] for block in blocks}
        followup.update(status="searching", query=query)
        if query.casefold() == " ".join(instance["claim"]["text"].split()).casefold():
            followup["status"] = "invalid_query"
            raise ValueError("Critic follow-up query repeats the original claim")
        candidates = retrieve_more(query, initial_ids)
        new_blocks = [block for block, _ in candidates]
        followup.update(
            status="retrieved" if new_blocks else "no_new_blocks",
            candidates=[{"bid": block["bid"], "score": score} for block, score in candidates],
            context=new_blocks,
        )
        if new_blocks:
            trace["stage"] = "revised_self_check"
            combined = blocks + [{**block, "retrieval_round": 2} for block in new_blocks]
            final, call = model.predict(REVISE_AFTER_SEARCH, instance, combined, checked)
            trace["model_calls"].append(call)
            check_evidence(final["predicted_eids"], {block["bid"] for block in combined})
            trace["revised_self_check"] = check_summary(checked, final)
    trace["self_check"] = check_summary(draft, final)
    trace.pop("stage")
    return final, trace
