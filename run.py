import argparse
import os
import sys
from pathlib import Path

from jsonschema import ValidationError

from src import agent, baseline
from src.model import DEEPSEEK_MODEL, DeepSeek, Ollama
from src.paper_loader import paper_for
from src.retrieval import BM25, E5, E5_MODEL, E5_REVISION, RETRIEVAL_MODES, RRF_K, E5Encoder, Hybrid
from src.validation import index_rows, read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description="Run scientific claim verification on JSONL inputs.")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--provider", choices=("ollama", "deepseek"), default="ollama")
    parser.add_argument("--model")
    parser.add_argument("--url", help="Ollama server URL")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--retriever", choices=RETRIEVAL_MODES, default="bm25")
    parser.add_argument("--neighbor-window", type=int, default=0,
                        help="Also include up to this many adjacent blocks before and after each ranked block")
    parser.add_argument("--max-context-chars", type=int, default=9000)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--no-critic-retrieval", action="store_true",
                        help="Disable the agent critic's optional second search")
    parser.add_argument("--resume", action="store_true", help="Reuse successful rows in the run log")
    args = parser.parse_args()
    if min(args.top_k, args.max_context_chars, args.num_ctx) <= 0:
        parser.error("context limits and top-k must be positive")
    if args.neighbor_window < 0:
        parser.error("--neighbor-window must be nonnegative")
    log = args.log or Path("logs") / f"{args.output.stem}.jsonl"
    if len({path.resolve() for path in (args.input, args.output, log)}) != 3:
        parser.error("input, output and log must be distinct files")
    if args.provider == "deepseek":
        if args.url:
            parser.error("--url only applies to Ollama")
        try:
            model = DeepSeek(args.model or DEEPSEEK_MODEL)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")
    else:
        url = args.url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        url = url if "://" in url else "http://" + url
        model = Ollama(url, args.model or os.getenv("OLLAMA_MODEL", "qwen3.5:4b"), args.num_ctx)
    settings = {"method": args.method, "model": model.model, "options": model.options,
                "top_k": args.top_k, "max_context_chars": args.max_context_chars,
                "retriever": args.retriever, "provider": args.provider,
                "neighbor_window": args.neighbor_window}
    if args.method == "agent":
        settings["critic_retrieval"] = not args.no_critic_retrieval
        settings["critic_profile"] = "adversarial"
    inputs = index_rows(read_jsonl(args.input))
    if not inputs:
        parser.error("input file is empty")
    encoder = None
    if args.retriever != "bm25":
        try:
            encoder = E5Encoder()
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"Could not load {E5_MODEL}: {error}\n")
        settings["embedding_model"] = E5_MODEL
        settings["embedding_revision"] = E5_REVISION
    if args.retriever == "hybrid":
        settings["rrf_k"] = RRF_K
    indexes = {}
    previous = index_rows(read_jsonl(log)) if args.resume and log.exists() else {}
    for saved in previous.values():
        if "settings" in saved:
            saved["settings"].setdefault("retriever", "bm25")
            saved["settings"].setdefault("provider", "ollama")
            saved["settings"].setdefault("neighbor_window", 0)
            if saved["settings"].get("method") == "agent":
                saved["settings"].setdefault("critic_retrieval", False)
    predictions, logs = [], []
    errors = 0
    for instance_id, row in inputs.items():
        record = {"instance_id": instance_id, "input": row, "settings": settings}
        try:
            paper = paper_for(row)
            path = row["article_path"]
            if path not in indexes:
                blocks = paper["blocks"]
                if args.retriever == "bm25":
                    indexes[path] = BM25(blocks)
                else:
                    semantic = E5(blocks, encoder)
                    indexes[path] = semantic if args.retriever == "e5" else Hybrid(BM25(blocks), semantic)
            index = indexes[path]
            candidates = index.retrieve(row["claim"]["text"], args.top_k, args.max_context_chars,
                                        neighbor_window=args.neighbor_window)
            blocks = [block for block, _ in candidates]
            record["retrieval"] = [{"bid": block["bid"], "score": score} for block, score in candidates]
            record["context"] = blocks
            record["paper_block_count"] = len(paper["blocks"])
            saved = previous.get(instance_id, {})
            if "result" in saved and all(saved.get(key) == value for key, value in record.items()):
                record = saved
            elif args.method == "agent":
                def retrieve_more(query, exclude):
                    return index.retrieve(query, args.top_k, args.max_context_chars, exclude=exclude,
                                          neighbor_window=args.neighbor_window)

                result, _ = agent.predict(
                    model, row, blocks, trace=record,
                    retrieve_more=None if args.no_critic_retrieval else retrieve_more,
                )
                record["result"] = result
            else:
                result, trace = baseline.predict(model, row, blocks)
                record.update(trace, result=result)
            predictions.append(record["result"])
            print(f"{instance_id}: {record['result']['verdict']}", flush=True)
        except (OSError, ValueError, RuntimeError, ValidationError, KeyError) as error:
            record["error"] = str(error)
            print(f"{instance_id}: {error}", file=sys.stderr, flush=True)
            errors += 1
        logs.append(record)
        pending = [saved for key, saved in previous.items() if key in inputs and key not in {
            item["instance_id"] for item in logs
        }]
        write_jsonl(log, logs + pending)
        write_jsonl(args.output, predictions)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
