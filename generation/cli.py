"""CLI.

    python -m generation.cli ask 'question' --lang EN [--client mock|anthropic|ollama] [--dry-run] [--show-context]
        [--json] [--trace] [--retrieval-fixture FILE] [--budget-usd N]
        [--ollama-model NAME] [--num-ctx N] [--keep-alive S] [--local-profile]

--dry-run is an alias of --client mock (MockClient: no network, no API key). --client anthropic REQUIRES --budget-usd.
--client ollama talks to an already running local Ollama server (loopback only, never started by this code, cost $0).
It has only been tested against a fake server so far: no real model has been run.
"""
from __future__ import annotations

import argparse
import json
import sys

from .answer import FixtureRetriever, answer, load_system_prompt
from .config import GenConfig
from .llm import AnthropicClient, BudgetGuard, MockClient, OllamaClient


def default_retriever():
    """Live retriever: needs the retrieval venv (numpy, torch). Imported lazily."""
    from retrieval.embedders import BGEM3Embedder
    from retrieval.search import INDEX, Retriever
    manifest = json.loads((INDEX / "bge-m3" / "manifest.json").read_text())
    return Retriever(BGEM3Embedder(device="cpu", revision=manifest["embedder"]["revision"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="generation.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--lang", required=True, choices=["EN", "FR"])
    a.add_argument("--dry-run", action="store_true", help="alias of --client mock")
    a.add_argument("--client", choices=["mock", "anthropic", "ollama"], default=None)
    a.add_argument("--ollama-model", default=None)
    a.add_argument("--num-ctx", type=int, default=4096)
    a.add_argument("--keep-alive", default="30s")
    a.add_argument("--local-profile", action="store_true", help="top_k 3, context budget ~3500 tokens")
    a.add_argument("--show-context", action="store_true")
    a.add_argument("--json", action="store_true")
    a.add_argument("--trace", action="store_true")
    a.add_argument("--retrieval-fixture")
    a.add_argument("--budget-usd", type=float, default=None)
    a.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)

    cfg = GenConfig()
    if args.no_cache:
        cfg.use_cache = False
    kind = args.client or ("mock" if args.dry_run else "anthropic")
    if args.dry_run and args.client not in (None, "mock"):
        print("error: --dry-run conflicts with --client " + args.client, file=sys.stderr)
        return 2
    args.dry_run = kind == "mock"
    if args.local_profile:
        cfg.apply_local_profile()
    if kind == "mock":
        client = MockClient()
    elif kind == "ollama":
        if not args.ollama_model:
            print("error: --client ollama requires --ollama-model NAME", file=sys.stderr)
            return 2
        cfg.model = args.ollama_model
        try:
            client = OllamaClient(args.ollama_model, num_ctx=args.num_ctx, keep_alive=args.keep_alive)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    else:
        if args.budget_usd is None:
            print("error: live runs require an explicit --budget-usd (no default). Use --dry-run for no spend.",
                  file=sys.stderr)
            return 2
        cfg.budget_usd = args.budget_usd
        client = AnthropicClient(BudgetGuard(args.budget_usd), cfg)
    retriever = FixtureRetriever(args.retrieval_fixture) if args.retrieval_fixture else default_retriever()

    res = answer(args.question, args.lang, config=cfg, client=client, retriever=retriever)

    if cfg.local_profile or kind == "ollama":
        print(f"[LOCAL RUN: client={kind} local_profile={cfg.local_profile} top_k={cfg.top_k} "
              f"context_budget={cfg.context_token_budget} tokens; cost $0.0000 (local model); "
              f"NOT validated against a real model]", file=sys.stderr if args.json else sys.stdout)
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.dry_run:
        system, sys_hash = load_system_prompt(cfg)
        print("=== DRY RUN (MockClient, nothing sent) ===")
        if res.abstained_by == "gate":
            print("Gate refused before any LLM call: no prompt is built, estimated cost $0.0000.")
        else:
            print(f"model={cfg.model} effort={cfg.effort} max_tokens={cfg.max_tokens} "
                  f"system_prompt_sha256={sys_hash[:16]} request_hash={res.request_hash[:16]}")
            print("\n--- SYSTEM ---\n" + system)
            print("--- USER ---\n" + res.rendered_user_message)
            est = cfg.estimate(len(system), len(res.rendered_user_message))
            print("--- ESTIMATE (chars/4) ---")
            print(f"input tokens ~{est['input_tokens_est']}; input cost ${est['cost_input_usd']:.4f}; "
                  f"total typical (~{cfg.typical_output_tokens} out) ${est['cost_total_typical_usd']:.4f}; "
                  f"upper bound (max_tokens out) ${est['cost_total_upper_usd']:.4f}  [{est['price_source']}]")
            print("(output was not generated by a model; the answer below is MockClient canned JSON)")
    elif args.show_context:
        print(res.rendered_user_message)
    print("\n--- RESULT ---")
    print(f"status={res.status} abstained_by={res.abstained_by} abstain_reason={res.abstain_reason}")
    print(f"retrieval: top1_dense_cosine={res.retrieval.get('top1_dense_cosine')} hits={res.retrieval.get('hits')} "
          f"date_intent={res.retrieval.get('date_intent')} date_pass_hits={res.retrieval.get('date_pass_hits')}")
    print(f"context_ids={res.context_ids} dropped={res.context_dropped}")
    print(res.final_text)
    if args.trace:
        print("\n--- TRACE ---")
        for t in res.trace:
            print(json.dumps(t, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
