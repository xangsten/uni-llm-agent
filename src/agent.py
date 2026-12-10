"""
src/agent.py
Многошаговый LLM-агент для проверки научных утверждений через DeepSeek API:
  1. Hybrid Retrieval (BM25 + E5 Embeddings + RRF) + Neighbor Expansion
  2. Verification (предварительный вердикт и выбор predicted_eids)
  3. Adversarial Self-Check (критик пытается опровергнуть вердикт и проверяет ссылки)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from openai import OpenAI

# Опциональные зависимости для E5-эмбеддингов
try:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    HAS_E5 = True
except ImportError:
    HAS_E5 = False


VALID_VERDICTS = {"warranted", "overclaimed", "contradicted", "insufficient"}


# ---------------------------------------------------------------------------
# 1. Загрузка данных и токенизация
# ---------------------------------------------------------------------------

def load_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Zа-яА-Я0-9]+(?:[.,%-][a-zA-Zа-яА-Я0-9]+)*", text.lower())


def format_block(block: dict[str, Any]) -> str:
    meta = [
        f"bid={block['bid']}",
        f"kind={block.get('kind', 'text')}",
        f"section={block.get('section', 'N/A')}",
        f"page={block.get('page', 'N/A')}",
    ]
    if block.get("label"):
        meta.append(f"label={block['label']}")
    return f"[{' | '.join(meta)}]\n{block.get('text', '')}"


# ---------------------------------------------------------------------------
# 2. Hybrid Retrieval (BM25 + E5 + RRF) + Neighbor Expansion
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Объединяет BM25 и E5-эмбеддинги через Reciprocal Rank Fusion (RRF)."""

    def __init__(self, e5_model_name: str = "intfloat/multilingual-e5-small", use_e5: bool = True):
        self.use_e5 = use_e5 and HAS_E5
        self.e5_model = SentenceTransformer(e5_model_name) if self.use_e5 else None
        self._paper_cache: dict[str, dict[str, Any]] = {}

    def _index_paper(self, paper: dict[str, Any]) -> dict[str, Any]:
        paper_id = paper["paper_id"]
        if paper_id in self._paper_cache:
            return self._paper_cache[paper_id]

        blocks = paper.get("blocks", [])
        tokenized_docs = [tokenize(b.get("text", "") + " " + str(b.get("label", ""))) for b in blocks]
        doc_freqs: Counter[str] = Counter()
        for tokens in tokenized_docs:
            for t in set(tokens):
                doc_freqs[t] += 1

        avgdl = sum(len(d) for d in tokenized_docs) / max(len(tokenized_docs), 1)

        embeddings = None
        if self.use_e5 and self.e5_model is not None and blocks:
            passages = [f"passage: {b.get('label', '')} {b.get('text', '')}" for b in blocks]
            embeddings = self.e5_model.encode(passages, normalize_embeddings=True, show_progress_bar=False)

        index = {
            "blocks": blocks,
            "tokenized_docs": tokenized_docs,
            "doc_freqs": doc_freqs,
            "avgdl": avgdl,
            "embeddings": embeddings,
        }
        self._paper_cache[paper_id] = index
        return index

    def _bm25_scores(self, query: str, index: dict[str, Any], k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_tokens = tokenize(query)
        docs = index["tokenized_docs"]
        n_docs = len(docs)
        avgdl = index["avgdl"]
        df = index["doc_freqs"]

        scores = []
        for doc in docs:
            tf = Counter(doc)
            dl = len(doc)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf[term] + k1 * (1 - b + b * dl / max(avgdl, 1e-9))
                score += idf * (tf[term] * (k1 + 1)) / max(denom, 1e-9)
            scores.append(score)
        return scores

    def _e5_scores(self, query: str, index: dict[str, Any]) -> list[float] | None:
        if not self.use_e5 or self.e5_model is None or index["embeddings"] is None:
            return None
        q_emb = self.e5_model.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = np.dot(index["embeddings"], q_emb)
        return sims.tolist()

    def retrieve(
        self,
        paper: dict[str, Any],
        claim_text: str,
        top_k: int = 8,
        neighbor_window: int = 1,
        rrf_k: int = 60,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Возвращает:
          - список блоков (с учётом Neighbor Expansion),
          - словарь с логом ранжирования для сохранения в logs/.
        """
        index = self._index_paper(paper)
        blocks = index["blocks"]
        if not blocks:
            return [], {"mode": "empty", "top_bids": [], "expanded_bids": []}

        bm25 = self._bm25_scores(claim_text, index)
        bm25_rank = {idx: rank + 1 for rank, idx in enumerate(sorted(range(len(blocks)), key=lambda i: bm25[i], reverse=True))}

        e5 = self._e5_scores(claim_text, index)
        e5_rank = (
            {idx: rank + 1 for rank, idx in enumerate(sorted(range(len(blocks)), key=lambda i: e5[i], reverse=True))}
            if e5 is not None
            else None
        )

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: dict[int, float] = {}
        for idx in range(len(blocks)):
            score = 1.0 / (rrf_k + bm25_rank[idx])
            if e5_rank is not None:
                score += 1.0 / (rrf_k + e5_rank[idx])
            rrf_scores[idx] = score

        top_indices = sorted(range(len(blocks)), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

        # Neighbor Expansion: подтягиваем соседние блоки (i - window .. i + window)
        expanded_set: set[int] = set()
        for idx in top_indices:
            for offset in range(-neighbor_window, neighbor_window + 1):
                n_idx = idx + offset
                if 0 <= n_idx < len(blocks):
                    expanded_set.add(n_idx)

        expanded_indices = sorted(expanded_set)
        selected_blocks = [blocks[i] for i in expanded_indices]

        retrieval_log = {
            "mode": "hybrid_bm25_e5_rrf" if e5_rank is not None else "bm25_only",
            "top_k": top_k,
            "neighbor_window": neighbor_window,
            "top_bids": [
                {"bid": blocks[i]["bid"], "rrf_score": round(rrf_scores[i], 5), "bm25_rank": bm25_rank[i]}
                for i in top_indices
            ],
            "expanded_bids": [blocks[i]["bid"] for i in expanded_indices],
        }
        return selected_blocks, retrieval_log


# ---------------------------------------------------------------------------
# 3. DeepSeek LLM-агент (Verification + Adversarial Critic Self-Check)
# ---------------------------------------------------------------------------

class DeepSeekClaimAgent:
    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        temperature: float = 0.0,
        use_e5: bool = True,
    ):
        resolved_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not resolved_key:
            raise ValueError("Не задан DEEPSEEK_API_KEY в переменных окружения.")

        self.client = OpenAI(api_key=resolved_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.retriever = HybridRetriever(use_e5=use_e5)

    def _call_json_llm(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content or "{}"
        return json.loads(content)

    def _step_verify(self, claim: dict[str, Any], evidence_blocks: list[dict[str, Any]]) -> dict[str, Any]:
        system_prompt = (
            "You are a strict scientific claim verification assistant. "
            "Verify the claim ONLY using the provided paper blocks. Do not use outside knowledge.\n"
            "Allowed verdicts:\n"
            "- warranted: evidence directly supports the claim.\n"
            "- overclaimed: evidence supports a narrower/weaker conclusion than the claim.\n"
            "- contradicted: evidence directly contradicts the claim.\n"
            "- insufficient: not enough evidence in the provided blocks.\n\n"
            "Return ONLY a JSON object with keys:\n"
            '{"verdict": "...", "confidence": 0.0-1.0, "predicted_eids": ["b001"], '
            '"issue_tags": [], "rationale_short": "1-3 sentences"}'
        )
        context = "\n\n---\n\n".join(format_block(b) for b in evidence_blocks)
        user_prompt = (
            f"CLAIM:\n{claim['text']}\n"
            f"CLAIM TYPE: {claim.get('claim_type', 'unknown')}\n\n"
            f"RETRIEVED PAPER BLOCKS:\n{context}"
        )
        return self._call_json_llm(system_prompt, user_prompt)

    def _step_adversarial_critic(
        self,
        claim: dict[str, Any],
        evidence_blocks: list[dict[str, Any]],
        draft: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Devil's Advocate: пытается опровергнуть предварительный вердикт,
        ищет скрытые оговорки (overclaimed), ошибки в числах и неверные bid.
        """
        system_prompt = (
            "You are an adversarial scientific reviewer (Devil's Advocate) performing a self-check.\n"
            "Your job is to CHALLENGE the draft verdict using ONLY the provided paper blocks:\n"
            "1. If the draft is 'warranted', aggressively look for caveats, scope limits, dataset restrictions, "
            "or mismatched numbers that would make it 'overclaimed' or 'contradicted'.\n"
            "2. If the draft is 'contradicted' or 'insufficient', check if the draft missed a relevant table row, "
            "footnote, or neighboring block.\n"
            "3. Verify that every bid in predicted_eids actually exists in the provided blocks and directly supports the verdict.\n\n"
            "Return ONLY a JSON object with keys:\n"
            '{"critic_objections": "brief critique of the draft", '
            '"verdict_changed": true/false, '
            '"verdict": "warranted|overclaimed|contradicted|insufficient", '
            '"confidence": 0.0-1.0, '
            '"predicted_eids": ["b001"], '
            '"issue_tags": [], '
            '"rationale_short": "final concise justification"}'
        )
        context = "\n\n---\n\n".join(format_block(b) for b in evidence_blocks)
        user_prompt = (
            f"CLAIM:\n{claim['text']}\n\n"
            f"DRAFT VERIFICATION:\n{json.dumps(draft, ensure_ascii=False, indent=2)}\n\n"
            f"AVAILABLE PAPER BLOCKS:\n{context}"
        )
        return self._call_json_llm(system_prompt, user_prompt)

    def _sanitize_output(
        self,
        instance_id: str,
        raw_result: dict[str, Any],
        valid_bids: set[str],
    ) -> dict[str, Any]:
        verdict = str(raw_result.get("verdict", "insufficient")).strip().lower()
        if verdict not in VALID_VERDICTS:
            verdict = "insufficient"

        eids = [eid for eid in raw_result.get("predicted_eids", []) if eid in valid_bids]
        # Убираем дубликаты с сохранением порядка
        eids = list(dict.fromkeys(eids))

        try:
            confidence = float(raw_result.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, round(confidence, 4)))

        issue_tags = raw_result.get("issue_tags", [])
        if not isinstance(issue_tags, list):
            issue_tags = []

        rationale = str(raw_result.get("rationale_short", "")).strip() or "No rationale provided."

        return {
            "instance_id": instance_id,
            "verdict": verdict,
            "confidence": confidence,
            "predicted_eids": eids,
            "issue_tags": [str(t) for t in issue_tags],
            "rationale_short": rationale,
        }

    def run_instance(
        self,
        item: dict[str, Any],
        top_k: int = 8,
        neighbor_window: int = 1,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        paper = load_json(item["article_path"])
        valid_bids = {b["bid"] for b in paper.get("blocks", [])}
        claim = item["claim"]

        # Шаг 1: Hybrid Retrieval + Neighbor Expansion
        evidence_blocks, retrieval_log = self.retriever.retrieve(
            paper=paper,
            claim_text=claim["text"],
            top_k=top_k,
            neighbor_window=neighbor_window,
        )

        # Шаг 2: Verification
        draft = self._step_verify(claim, evidence_blocks)

        # Шаг 3: Adversarial Critic (Self-check)
        checked = self._step_adversarial_critic(claim, evidence_blocks, draft)

        # Финальная валидация схемы и bid
        prediction = self._sanitize_output(item["instance_id"], checked, valid_bids)

        trace_log = {
            "instance_id": item["instance_id"],
            "paper_id": item["paper_id"],
            "model": self.model,
            "retrieval": retrieval_log,
            "draft_verification": draft,
            "adversarial_critic": checked,
            "final_prediction": prediction,
        }
        return prediction, trace_log


# ---------------------------------------------------------------------------
# 4. Точка входа (CLI)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek multi-step scientific claim verification agent")
    parser.add_argument("--input", required=True, help="Путь к inputs.jsonl")
    parser.add_argument("--output", required=True, help="Путь к выходному agent_raw.jsonl")
    parser.add_argument("--logs", default="logs/agent_trace.jsonl", help="Путь к файлу промежуточных логов")
    parser.add_argument("--model", default="deepseek-chat", help="Модель DeepSeek (deepseek-chat / deepseek-reasoner)")
    parser.add_argument("--top-k", type=int, default=8, help="Число топ-блоков до Neighbor Expansion")
    parser.add_argument("--neighbor-window", type=int, default=1, help="Окно соседних блоков (±N)")
    parser.add_argument("--no-e5", action="store_true", help="Отключить E5-эмбеддинги (только BM25)")
    args = parser.parse_args()

    inputs = load_jsonl(args.input)
    agent = DeepSeekClaimAgent(model=args.model, use_e5=not args.no_e5)

    out_path = Path(args.output)
    log_path = Path(args.logs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        open(out_path, "w", encoding="utf-8") as f_out,
        open(log_path, "w", encoding="utf-8") as f_log,
    ):
        for idx, item in enumerate(inputs, 1):
            print(f"[{idx}/{len(inputs)}] Processing {item['instance_id']}...")
            prediction, trace = agent.run_instance(
                item=item,
                top_k=args.top_k,
                neighbor_window=args.neighbor_window,
            )
            f_out.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            f_log.write(json.dumps(trace, ensure_ascii=False) + "\n")

    print(f"Готово. Результаты: {out_path} | Логи: {log_path}")


if __name__ == "__main__":
    main()