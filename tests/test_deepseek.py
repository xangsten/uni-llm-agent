import io
import json
import unittest
from unittest.mock import patch

from src.model import DeepSeek, VERIFY
from src.retrieval import BM25


class DeepSeekIntegrationTests(unittest.TestCase):
    def test_chat_uses_json_mode_and_keeps_authorization_out_of_trace(self):
        def respond(request, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
            request_body = json.loads(request.data)
            self.assertEqual(request_body["thinking"], {"type": "disabled"})
            self.assertEqual(request_body["response_format"], {"type": "json_object"})
            self.assertNotIn("test-token", request.data.decode())
            return io.BytesIO(json.dumps({
                "id": "test-response",
                "model": "deepseek-flash",
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                    "verdict": "warranted", "confidence": 0.9, "predicted_eids": ["b1"],
                    "issue_tags": [], "rationale_short": "Test response.",
                })}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            }).encode())

        with patch("src.model.deepseek_key", return_value="test-token"), patch(
            "src.model.urlopen", side_effect=respond
        ):
            prediction, trace = DeepSeek("deepseek-flash").predict(
                VERIFY, {"instance_id": "test", "claim": {"text": "Test claim"}},
                [{"bid": "b1", "text": "Test evidence.", "kind": "text"}],
            )
        self.assertEqual(prediction["predicted_eids"], ["b1"])
        self.assertEqual(trace["prompt_tokens"], 40)
        self.assertNotIn("test-token", json.dumps(trace))

    def test_neighbor_expansion_uses_paper_order_and_respects_exclusion_and_budget(self):
        blocks = [{"bid": key, "text": text} for key, text in
                  (("b1", "nearby"), ("b2", "unique outcome"), ("b3", "next"))]
        index = BM25(blocks)
        widened = index.retrieve("unique outcome", 1, 600, neighbor_window=1, exclude={"b1"})
        self.assertEqual([block["bid"] for block, _ in widened], ["b2", "b3"])
        self.assertIsNone(widened[1][1])
        self.assertEqual(len(index.retrieve("unique outcome", 1, 180, neighbor_window=1)), 1)


if __name__ == "__main__":
    unittest.main()
