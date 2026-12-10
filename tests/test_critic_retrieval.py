"""Integration checks with real P023 retrieval and controlled Ollama responses."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run
from src.validation import ROOT, read_jsonl, write_jsonl


QUERY = (
    "Table 1 overall performance impact Model SR NoInt WithInt RSR "
    "Gemini2.5-flash GPT-4o Qwen2.5-VL-7B UI-TARS AgentCPM-GUI"
)


@unittest.skipUnless((ROOT / "data/papers/P023.json").exists(), "prepare P023 with scripts/prepare_papers.py")
class CriticRetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.input = directory / "input.jsonl"
        self.output = directory / "output.jsonl"
        self.log = directory / "log.jsonl"
        claim = next(row for row in read_jsonl(ROOT / "data/submission/inputs.jsonl")
                     if row["instance_id"] == "P023_c01")
        write_jsonl(self.input, [claim])
        self.requests = []

    def run_agent(self, *flags, query=QUERY, final_evidence="b088", first_verdict="insufficient"):
        def response(request, timeout):
            request_body = json.loads(request.data)
            data = json.loads(request_body["messages"][1]["content"])
            required = request_body["format"]["required"]
            initial_ids = {b["bid"] for b in data["blocks"]}
            prediction = {
                "verdict": first_verdict, "confidence": 0.8, "predicted_eids": ["b086"],
                "issue_tags": ["evidence_missing_or_incomplete"] if first_verdict == "insufficient" else [],
                "rationale_short": "Controlled response for P023 pipeline test.",
            }
            if "followup_query" in required:
                prediction["followup_query"] = query
            if any(block.get("retrieval_round") == 2 for block in data["blocks"]):
                self.assertIn("b088", initial_ids)
                self.assertEqual(data["draft"]["verdict"], "insufficient")
                prediction.update(verdict="warranted", predicted_eids=["b086", final_evidence], issue_tags=[])
            else:
                self.assertNotIn("b088", initial_ids)
            self.requests.append(data)
            return io.BytesIO(json.dumps({"message": {"content": json.dumps(prediction)}}).encode())

        argv = ["run.py", "--method", "agent", "--retriever", "bm25", "--input", str(self.input),
                "--output", str(self.output), "--log", str(self.log), *flags]
        with patch.object(sys, "argv", argv), patch("src.model.urlopen", side_effect=response):
            exit_code = run.main()
        record, = read_jsonl(self.log)
        return exit_code, record

    def test_followup_adds_table_and_revises_then_ablation_bypasses_resume(self):
        exit_code, record = self.run_agent()
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(record["model_calls"]), 3)
        followup = record["followup_retrieval"]
        self.assertEqual(followup["query"], QUERY)
        self.assertEqual(followup["status"], "retrieved")
        first_ids = {r["bid"] for r in record["retrieval"]}
        new_ids = {r["bid"] for r in followup["candidates"]}
        self.assertTrue(first_ids.isdisjoint(new_ids))
        self.assertIn("b088", new_ids)
        self.assertEqual(record["revised_self_check"]["added_eids"], ["b088"])
        self.assertTrue(record["revised_self_check"]["verdict_changed"])
        self.assertEqual(record["result"]["verdict"], "warranted")

        self.requests.clear()
        exit_code, disabled = self.run_agent("--no-critic-retrieval", "--resume")
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(disabled["followup_retrieval"]["status"], "disabled")
        self.assertEqual(disabled["result"]["verdict"], "insufficient")

    def test_no_new_blocks_keeps_provisional_decision(self):
        exit_code, record = self.run_agent(query="zzznomatchingpapertermzzz")
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(record["followup_retrieval"]["status"], "no_new_blocks")
        self.assertEqual(record["result"], record["initial_self_check"]["prediction"])

    def test_critic_can_finish_without_further_search(self):
        exit_code, record = self.run_agent(query=None, first_verdict="warranted")
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(record["followup_retrieval"]["status"], "not_requested")

    def test_insufficient_without_query_is_logged_as_a_technical_error(self):
        exit_code, record = self.run_agent(query=None)
        self.assertEqual(exit_code, 1)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(record["followup_retrieval"]["status"], "missing_query")
        self.assertEqual(list(read_jsonl(self.output)), [])

    def test_revision_rejects_an_id_outside_both_contexts_and_preserves_trace(self):
        exit_code, record = self.run_agent(final_evidence="not-a-paper-block")
        self.assertEqual(exit_code, 1)
        self.assertEqual(record["stage"], "revised_self_check")
        self.assertEqual(len(record["model_calls"]), 3)
        self.assertIn("not-a-paper-block", record["error"])
        self.assertEqual(list(read_jsonl(self.output)), [])


if __name__ == "__main__":
    unittest.main()
