"""Battle 2 · Step 2 CLI：严格仅在 dev 集（80 条）上运行 Eval-Driven 受控 RSI 演化。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.review_routing.eval_v2 import CachedEmbeddingProvider, DEFAULT_EMBED_CACHE, load_dataset
from src.agent.env_utils import get_env
from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import build_embedding_provider
from src.agent.router_rsi import OpenAICompatAnchorReflector, RSIEvolutionEngine
from src.agent.semantic_router import DEFAULT_POLICY_PATH

DEFAULT_SNAPSHOT_DIR = Path(__file__).resolve().parent / "results" / "policies"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=str, default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--snapshot-dir", type=str, default=str(DEFAULT_SNAPSHOT_DIR))
    parser.add_argument("--max-llm-rounds", type=int, default=2)
    parser.add_argument("--val-families-per-label", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-llm-reflect", action="store_true")
    parser.add_argument("--apply-best", action="store_true")
    args = parser.parse_args()

    # 严禁触碰 test 集：强制只读 dev（80 条）
    dev_samples = load_dataset("dev")
    assert all(s["split"] == "dev" for s in dev_samples), "Refusing to run RSI on non-dev split!"
    assert len(dev_samples) == 80, f"Expected 80 dev samples, got {len(dev_samples)}"

    rag_cfg = RAGConfig.from_env()
    raw_embedder = build_embedding_provider(rag_cfg)
    if not raw_embedder.is_available:
        raise SystemExit("Embedding provider unavailable; check .env EMBEDDING_API_BASE / EMBEDDING_API_KEY")
    embedder = CachedEmbeddingProvider(raw_embedder, cache_path=DEFAULT_EMBED_CACHE)

    reflector = None
    if not args.no_llm_reflect:
        api_base = get_env("ROUTER_CASCADE_API_BASE", rag_cfg.embedding_api_base)
        api_key = get_env("ROUTER_CASCADE_API_KEY", rag_cfg.embedding_api_key)
        model_name = get_env("ROUTER_CASCADE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        reflector = OpenAICompatAnchorReflector(api_base, api_key, model_name=model_name, timeout=30.0)

    initial_policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    engine = RSIEvolutionEngine(
        embedder=embedder,
        snapshot_dir=Path(args.snapshot_dir),
        reflector=reflector,
        min_recall_floor=0.95,
        min_llm_saved_floor=0.70,
        min_objective_gain=0.005,
    )

    print(
        f"=== Starting Controlled RSI on dev (n={len(dev_samples)}, val_fams_per_label={args.val_families_per_label}, "
        f"llm_rounds={0 if args.no_llm_reflect else args.max_llm_rounds}) ==="
    )
    summary = engine.evolve(
        initial_policy,
        dev_samples,
        max_llm_rounds=0 if args.no_llm_reflect else args.max_llm_rounds,
        val_families_per_label=args.val_families_per_label,
        seed=args.seed,
    )

    print(f"Train families ({len(summary['train_families'])}): {summary['train_families']}")
    print(f"Val families   ({len(summary['val_families'])}): {summary['val_families']}")
    print(f"Anti-memorization rejections: {len(summary['anti_memorization_rejections'])}")
    for rej in summary["anti_memorization_rejections"]:
        print(f"  [BLOCKED r{rej['round']} {rej['side']}] {rej['text']} -> {rej['reason']}")

    print("\n--- Evolution History ---")
    print(f"{'Status':<8} {'Version':<28} {'TrainAgr':>9} {'ValAgr':>9} {'Rec(T/V)':>11} {'LLMSave(T/V)':>13}")
    for h in summary["history"]:
        g = h["gate"]
        status = "ACCEPT" if h["accepted"] else "REJECT"
        ta = f"{g['train_before']['agreement']*100:.1f}->{g['train_after']['agreement']*100:.1f}"
        va = f"{g['val_before']['agreement']*100:.1f}->{g['val_after']['agreement']*100:.1f}"
        rec = f"{g['train_after']['recall']*100:.0f}%/{g['val_after']['recall']*100:.0f}%"
        sv = f"{g['train_after']['llm_saved_rate']*100:.0f}%/{g['val_after']['llm_saved_rate']*100:.0f}%"
        print(f"{status:<8} {h['version']:<28} {ta:>9} {va:>9} {rec:>11} {sv:>13}")
        print(f"  reason: {g['reason']}")

    best_oof = summary["oof_cv"]["best"]
    print(
        f"\n5-Fold OOF Margin Calibration best: review_margin={best_oof['review_margin']}, "
        f"skip_margin={best_oof['skip_margin']}, oof_agree={best_oof['oof_agreement']*100:.2f}%, "
        f"oof_recall={best_oof['oof_recall']*100:.2f}%, oof_fpr={best_oof['oof_fpr']*100:.2f}%, "
        f"oof_llm_saved={best_oof['oof_llm_saved_rate']*100:.1f}%, high_skip_fn={best_oof['high_skip_fn']}"
    )
    print(f"Best version: {summary['best_version']}")
    print(f"Gen-0 snapshot preserved at: {summary['gen0_snapshot']}")
    print(f"Audit log written to: {Path(args.snapshot_dir).parent / 'rsi_evolution_log.json'}")

    if args.apply_best and summary["best_version"] != initial_policy.get("version"):
        target = Path(args.policy)
        target.write_text(json.dumps(summary["best_policy"], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Applied best policy ({summary['best_version']}) -> {target}")
    elif args.apply_best:
        print("Best version unchanged from initial policy; nothing overwritten.")


if __name__ == "__main__":
    main()
