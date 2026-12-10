import math
import re
import unicodedata
from collections import Counter

RETRIEVAL_MODES = ("bm25", "e5", "hybrid")
E5_MODEL = "intfloat/e5-base-v2"
E5_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
E5_MAX_TOKENS = 512
RRF_K = 60


def terms(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+(?:[.,][0-9]+)*", text)


class RankedIndex:
    def retrieve(self, query, top_k, max_chars, *, exclude=(), neighbor_window=0):
        selected = []
        remaining = max_chars
        excluded = set(exclude)
        for block, score in self.rank(query):
            if block["bid"] in excluded:
                continue
            size = len(block["text"]) + 160
            if size > remaining:
                continue
            selected.append((block, score))
            remaining -= size
            if len(selected) == top_k:
                break
        if neighbor_window:
            positions = {block["bid"]: position for position, block in enumerate(self.blocks)}
            seen = excluded | {block["bid"] for block, _ in selected}
            for block, _ in selected.copy():
                position = positions[block["bid"]]
                start = max(0, position - neighbor_window)
                end = position + neighbor_window + 1
                for neighbor in self.blocks[start:end]:
                    bid = neighbor["bid"]
                    size = len(neighbor["text"]) + 160
                    if bid not in seen and size <= remaining:
                        selected.append((neighbor, None))
                        seen.add(bid)
                        remaining -= size
        return selected


class BM25(RankedIndex):
    def __init__(self, blocks):
        self.blocks = blocks
        self.counts = [Counter(terms(block["text"])) for block in blocks]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.average = max(1, sum(self.lengths) / len(blocks))
        self.frequency = Counter(term for count in self.counts for term in count)

    def rank(self, query):
        weights = {
            term: math.log1p((len(self.blocks) - df + 0.5) / (df + 0.5))
            for term in dict.fromkeys(terms(query))
            if (df := self.frequency[term])
        }
        scores = []
        for block, count, length in zip(self.blocks, self.counts, self.lengths):
            norm = 1.5 * (0.25 + 0.75 * length / self.average)
            score = sum(weight * 2.5 * count[term] / (count[term] + norm)
                        for term, weight in weights.items() if term in count)
            if score:
                scores.append((block, score))
        scores.sort(key=lambda result: (-result[1], result[0]["bid"]))
        return scores


class E5Encoder:
    def __init__(self):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("E5 requires the optional requirements-e5.txt dependencies") from error

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(E5_MODEL, revision=E5_REVISION)
        self.model = AutoModel.from_pretrained(
            E5_MODEL, revision=E5_REVISION, use_safetensors=True,
        ).to(self.device).eval()

    def encode(self, texts, prefix):
        batches = []
        batch_size = 16
        with self.torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    [f"{prefix}: {text}" for text in texts[start:start + batch_size]],
                    max_length=E5_MAX_TOKENS, padding=True, truncation=True, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"]
                pooled = hidden.masked_fill(~mask.unsqueeze(-1).bool(), 0).sum(dim=1)
                pooled = pooled / mask.sum(dim=1, keepdim=True)
                batches.append(self.torch.nn.functional.normalize(pooled, p=2, dim=1))
            return self.torch.cat(batches)


class E5(RankedIndex):
    def __init__(self, blocks, encoder):
        self.blocks = blocks
        self.encoder = encoder
        self.embeddings = encoder.encode([block["text"] for block in blocks], "passage")

    def rank(self, query):
        query_embedding = self.encoder.encode([query], "query")[0]
        scores = zip(self.blocks, (self.embeddings @ query_embedding).tolist())
        return sorted(scores, key=lambda result: (-result[1], result[0]["bid"]))


class Hybrid(RankedIndex):
    def __init__(self, bm25, e5):
        self.bm25 = bm25
        self.e5 = e5
        self.blocks = bm25.blocks

    def rank(self, query):
        scores = Counter()
        blocks = {}
        for ranking in (self.bm25.rank(query), self.e5.rank(query)):
            for rank, (block, _) in enumerate(ranking, start=1):
                bid = block["bid"]
                blocks[bid] = block
                scores[bid] += 1 / (RRF_K + rank)
        return [(blocks[bid], score) for bid, score in
                sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
