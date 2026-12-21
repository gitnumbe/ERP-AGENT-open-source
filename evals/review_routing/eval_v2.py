"""Battle 2 审查路由评测脚本（支持 semantic 纯语义 / tiered 语义+轻量LLM级联）。

与作者原版 evals/review_routing/run.py 保持完全同口径（dataset_v1.jsonl），
并额外拆解报告：
- 规则层 vs 语义高置信区 vs 灰色地带级联区分布
- LLM 调用节省率（llm_saved_rate）
- 纯本地矩阵打分延迟（matrix_p50_ms / matrix_p95_ms）vs 真实远程 Embedding/LLM 延迟（绝不把缓存耗时伪装成线上耗时）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.review_routing.run import percentile, ratio, state_of, wilson
from src.agent.env_utils import get_env
from src.agent.harness import load_harness_config
from src.agent.rag.config import RAGConfig
from src.agent.rag.embeddings import EmbeddingProvider, build_embedding_provider
from src.agent.review_policy import ReviewPolicy, ReviewRoute
from src.agent.semantic_router import (
    DEFAULT_POLICY_PATH,
    OpenAICompatCascadeLLM,
    SemanticDecisionTrace,
    SemanticReviewRouter,
    format_router_state_text,
)

DATASET_PATH = Path(__file__).resolve().parent / "dataset_v1.jsonl"
DEFAULT_EMBED_CACHE = ROOT / "data" / "rag_cache" / "router_embeddings_cache.json"
DEFAULT_CASCADE_CACHE = ROOT / "data" / "rag_cache" / "router_cascade_cache.json"


def _sha_key(prefix: str, text: str) -> str:
    return hashlib.sha256(f"{prefix}\0{text}".encode("utf-8")).hexdigest()


class CachedEmbeddingProvider(EmbeddingProvider):
    """带本地磁盘缓存与批量预热的向量编码器，避免评测阶段重复触发免费层限流。"""

    def __init__(self, inner: EmbeddingProvider, cache_path: Path = DEFAULT_EMBED_CACHE) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, List[float]] = {}
        if self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}
        self.cache_hits = 0
        self.api_misses = 0

    @property
    def is_available(self) -> bool:
        return self.inner.is_available

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    def _save(self) -> None:
        self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False), encoding="utf-8")

    def warm_batch(self, texts: Sequence[str], batch_size: int = 24) -> int:
        missing: List[str] = []
        seen = set()
        for t in texts:
            k = _sha_key(self.model_name, t)
            if k not in self._cache and k not in seen:
                missing.append(t)
                seen.add(k)
        if not missing:
            return 0
        fetched = 0
        for i in range(0, len(missing), batch_size):
            batch = missing[i : i + batch_size]
            vecs = self.inner.embed_documents(batch)
            for t, v in zip(batch, vecs):
                if v:
                    self._cache[_sha_key(self.model_name, t)] = v
                    fetched += 1
        self.api_misses += fetched
        self._save()
        return fetched

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self.warm_batch(texts)
        out: List[List[float]] = []
        for t in texts:
            k = _sha_key(self.model_name, t)
            vec = self._cache.get(k, [])
            if vec:
                self.cache_hits += 1
            out.append(vec)
        return out

    def embed_query(self, text: str) -> List[float]:
        k = _sha_key(self.model_name, text)
        vec = self._cache.get(k)
        if vec is not None:
            self.cache_hits += 1
            return vec
        vec = self.inner.embed_query(text)
        if vec:
            self._cache[k] = vec
            self.api_misses += 1
            self._save()
        return vec

    def probe_live_latency(self, texts: Sequence[str]) -> Dict[str, Any]:
        """绕过缓存，真实探测若干条远程 embed_query 延迟，用于如实报告线上冷调用耗时。"""
        latencies: List[float] = []
        for t in texts:
            t0 = time.perf_counter()
            vec = self.inner.embed_query(t)
            ms = round((time.perf_counter() - t0) * 1000, 2)
            if vec:
                latencies.append(ms)
        return {
            "n": len(latencies),
            "p50_ms": percentile(latencies, 0.5),
            "p95_ms": percentile(latencies, 0.95),
            "avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        }


class CachedCascadeLLM:
    """记录真实首调延迟并可选择缓存 temperature=0 级联 LLM 响应。"""

    def __init__(
        self,
        inner: OpenAICompatCascadeLLM,
        cache_path: Optional[Path] = DEFAULT_CASCADE_CACHE,
    ) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            if self.cache_path.exists():
                try:
                    self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
                except Exception:
                    self._cache = {}
        self.live_calls = 0
        self.cache_hits = 0
        self.last_recorded_ms = 0.0

    @property
    def is_available(self) -> bool:
        return self.inner.is_available

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    def _save(self) -> None:
        if self.cache_path is not None:
            self.cache_path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def invoke_state(self, state_payload: dict[str, Any]) -> ReviewRoute:
        key = _sha_key(self.model_name, json.dumps(state_payload, ensure_ascii=False, sort_keys=True))
        if self.cache_path is not None and key in self._cache:
            entry = self._cache[key]
            self.cache_hits += 1
            self.last_recorded_ms = float(entry.get("live_ms", 0.0))
            return ReviewRoute.model_validate(entry["route"])

        t0 = time.perf_counter()
        route = self.inner.invoke_state(state_payload)
        ms = round((time.perf_counter() - t0) * 1000, 2)
        self.live_calls += 1
        self.last_recorded_ms = ms
        if self.cache_path is not None:
            self._cache[key] = {"route": route.model_dump(), "live_ms": ms}
            self._save()
        return route


def load_dataset(split: str) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows


def compute_subset_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(r["label"] == "review" and r["prediction"] == "review" for r in rows)
    tn = sum(r["label"] == "skip" and r["prediction"] == "skip" for r in rows)
    fp = sum(r["label"] == "skip" and r["prediction"] == "review" for r in rows)
    fn = sum(r["label"] == "review" and r["prediction"] == "skip" for r in rows)
    n = len(rows)

    sem_rows = [r for r in rows if r["ambiguous"]]
    cascaded = [r for r in sem_rows if r.get("cascaded_to_llm")]
    matrix_ms = [r["matrix_ms"] for r in sem_rows if r.get("matrix_ms") is not None]
    cascade_live_ms = [r["cascade_live_ms"] for r in cascaded if r.get("cascade_live_ms")]

    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "label_agreement": ratio(tp + tn, n),
        "wilson95_ref": wilson(tp + tn, n),
        "review_recall": ratio(tp, tp + fn),
        "false_review_rate": ratio(fp, fp + tn),
        "review_precision": ratio(tp, tp + fp),
        "zone_counts": dict(Counter(r["zone"] for r in rows)),
        "llm_cascade_calls": len(cascaded),
        "llm_cascade_rate_on_ambiguous": ratio(len(cascaded), len(sem_rows)),
        "llm_saved_rate_on_ambiguous": ratio(len(sem_rows) - len(cascaded), len(sem_rows)),
        "matrix_p50_ms": percentile(matrix_ms, 0.5),
        "matrix_p95_ms": percentile(matrix_ms, 0.95),
        "cascade_live_p50_ms": percentile(cascade_live_ms, 0.5),
        "cascade_live_p95_ms": percentile(cascade_live_ms, 0.95),
    }


def evaluate_policy(
    *,
    samples: List[Dict[str, Any]],
    policy_dict: Dict[str, Any],
    embedder: CachedEmbeddingProvider,
    cascade_llm: Optional[CachedCascadeLLM],
    mode_name: str,
    include_text_in_errors: bool = True,
) -> Dict[str, Any]:
    config = load_harness_config()
    rule_policy = ReviewPolicy(config)
    router = SemanticReviewRouter(embedder=embedder, policy=policy_dict, cascade_llm=cascade_llm)

    # 批量预热所有锚点与待评测样本的序列化文本，大幅减少 API 往返次数
    texts_to_warm: List[str] = [a["text"] for a in policy_dict.get("skip_anchors", [])]
    texts_to_warm.extend(a["text"] for a in policy_dict.get("review_anchors", []))
    precomputed: List[tuple[Dict[str, Any], Dict[str, Any], Optional[ReviewRoute], Optional[Dict[str, Any]]]] = []
    for sample in samples:
        st = state_of(sample)
        r_route = rule_policy.rule(st)
        payload = None
        if r_route is None:
            msgs = rule_policy.input(st)
            payload = json.loads(msgs[-1].content)
            texts_to_warm.append(format_router_state_text(payload))
        precomputed.append((sample, st, r_route, payload))
    embedder.warm_batch(texts_to_warm)

    eval_rows: List[Dict[str, Any]] = []
    for sample, st, r_route, payload in precomputed:
        if r_route is not None:
            decision = "review" if r_route.decision != "skip" else "skip"
            eval_rows.append(
                {
                    "id": sample["id"],
                    "family": sample["family"],
                    "split": sample["split"],
                    "label": sample["label"],
                    "ambiguous": False,
                    "prediction": decision,
                    "source": "rule",
                    "zone": f"rule_{decision}",
                    "cascaded_to_llm": False,
                    "margin": None,
                    "score_review": None,
                    "score_skip": None,
                    "matrix_ms": None,
                    "cascade_live_ms": None,
                    "reason": r_route.reason,
                    "latest_human": sample["state"]["messages"][-1]["content"],
                }
            )
        else:
            assert payload is not None
            trace: SemanticDecisionTrace = router.route_with_trace(payload)
            decision = "review" if trace.route.decision != "skip" else "skip"
            cascade_live_ms = None
            if trace.cascaded_to_llm:
                cascade_live_ms = (
                    cascade_llm.last_recorded_ms
                    if isinstance(cascade_llm, CachedCascadeLLM) and cascade_llm.last_recorded_ms > 0
                    else trace.cascade_ms
                )
            eval_rows.append(
                {
                    "id": sample["id"],
                    "family": sample["family"],
                    "split": sample["split"],
                    "label": sample["label"],
                    "ambiguous": True,
                    "prediction": decision,
                    "source": "semantic_cascade" if trace.cascaded_to_llm else "semantic",
                    "zone": trace.zone,
                    "cascaded_to_llm": trace.cascaded_to_llm,
                    "margin": trace.margin,
                    "score_review": trace.score_review,
                    "score_skip": trace.score_skip,
                    "matrix_ms": trace.matrix_ms,
                    "cascade_live_ms": cascade_live_ms,
                    "reason": trace.route.reason,
                    "top_review_anchor": trace.top_review_anchor,
                    "top_skip_anchor": trace.top_skip_anchor,
                    "latest_human": sample["state"]["messages"][-1]["content"],
                }
            )

    scopes = {
        "all": compute_subset_metrics(eval_rows),
        "ambiguous": compute_subset_metrics([r for r in eval_rows if r["ambiguous"]]),
        "rule": compute_subset_metrics([r for r in eval_rows if not r["ambiguous"]]),
    }

    errors = []
    for r in eval_rows:
        if r["prediction"] != r["label"]:
            item = {
                "id": r["id"],
                "family": r["family"],
                "label": r["label"],
                "prediction": r["prediction"],
                "source": r["source"],
                "zone": r["zone"],
                "margin": r["margin"],
                "score_review": r["score_review"],
                "score_skip": r["score_skip"],
            }
            if include_text_in_errors:
                item["latest_human"] = r["latest_human"]
                item["reason"] = r["reason"]
                item["top_review_anchor"] = r.get("top_review_anchor", "")
                item["top_skip_anchor"] = r.get("top_skip_anchor", "")
            errors.append(item)

    return {
        "mode": mode_name,
        "policy_version": policy_dict.get("version", "unknown"),
        "embedding_model": embedder.model_name,
        "cascade_model": cascade_llm.model_name if cascade_llm is not None else None,
        "metrics": scopes,
        "errors": errors,
        "rows": eval_rows if include_text_in_errors else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("semantic", "tiered", "both"), default="both")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--policy", type=str, default=str(DEFAULT_POLICY_PATH))
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--live-embed-probe", type=int, default=5)
    parser.add_argument("--no-cascade-cache", action="store_true")
    args = parser.parse_args()

    rag_cfg = RAGConfig.from_env()
    raw_embedder = build_embedding_provider(rag_cfg)
    if not raw_embedder.is_available:
        raise SystemExit("Embedding provider unavailable; check .env EMBEDDING_API_BASE / EMBEDDING_API_KEY")
    embedder = CachedEmbeddingProvider(raw_embedder)

    policy_dict = json.loads(Path(args.policy).read_text(encoding="utf-8"))
    samples = load_dataset(args.split)

    # 盲测 test 集不把原文写入错误报告
    include_text = args.split == "dev"

    cascade_llm = None
    if args.mode in ("tiered", "both"):
        api_base = get_env("ROUTER_CASCADE_API_BASE", rag_cfg.embedding_api_base)
        api_key = get_env("ROUTER_CASCADE_API_KEY", rag_cfg.embedding_api_key)
        cascade_model = get_env("ROUTER_CASCADE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        raw_cascade = OpenAICompatCascadeLLM(api_base, api_key, model_name=cascade_model, timeout=30.0)
        cascade_llm = CachedCascadeLLM(raw_cascade, cache_path=None if args.no_cascade_cache else DEFAULT_CASCADE_CACHE)

    modes = ["semantic", "tiered"] if args.mode == "both" else [args.mode]
    report: Dict[str, Any] = {
        "split": args.split,
        "n_samples": len(samples),
        "policy_path": str(args.policy),
        "policy_version": policy_dict.get("version"),
        "results": {},
    }

    for mode in modes:
        res = evaluate_policy(
            samples=samples,
            policy_dict=policy_dict,
            embedder=embedder,
            cascade_llm=cascade_llm if mode == "tiered" else None,
            mode_name=mode,
            include_text_in_errors=include_text,
        )
        report["results"][mode] = res

    if args.live_embed_probe > 0:
        probe_texts = [s["state"]["messages"][-1]["content"] for s in samples[: args.live_embed_probe]]
        report["live_embed_probe"] = embedder.probe_live_latency(probe_texts)

    # 精简打印对比表
    print(f"=== Battle 2 Routing Eval | split={args.split} (n={len(samples)}) | policy={policy_dict.get('version')} ===")
    print(f"{'Mode':<10} {'Scope':<10} {'N':>4} {'Agree':>8} {'Recall':>8} {'FPR':>8} {'LLM_Save':>9} {'MatP95':>8} {'CasP95':>9}")
    for mode, res in report["results"].items():
        for scope in ("all", "ambiguous", "rule"):
            m = res["metrics"][scope]
            ag = f"{m['label_agreement']*100:.2f}%" if m["label_agreement"] is not None else "—"
            rc = f"{m['review_recall']*100:.2f}%" if m["review_recall"] is not None else "—"
            fp = f"{m['false_review_rate']*100:.2f}%" if m["false_review_rate"] is not None else "—"
            sv = f"{m['llm_saved_rate_on_ambiguous']*100:.1f}%" if m["llm_saved_rate_on_ambiguous"] is not None else "—"
            mp = f"{m['matrix_p95_ms']:.3f}ms" if m["matrix_p95_ms"] is not None else "—"
            cp = f"{m['cascade_live_p95_ms']:.1f}ms" if m["cascade_live_p95_ms"] is not None else "—"
            print(f"{mode:<10} {scope:<10} {m['n']:>4} {ag:>8} {rc:>8} {fp:>8} {sv:>9} {mp:>8} {cp:>9}")
        print(f"  [{mode}] zones(all)={res['metrics']['all']['zone_counts']} | errors={len(res['errors'])}")

    if "live_embed_probe" in report:
        lp = report["live_embed_probe"]
        print(f"Live remote embed_query probe (n={lp['n']}): avg={lp['avg_ms']}ms, p50={lp['p50_ms']}ms, p95={lp['p95_ms']}ms")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # 不把整套 rows 全量冗余写进摘要文件，保留 metrics + errors 即可
        slim = {
            **report,
            "results": {k: {rk: rv for rk, rv in v.items() if rk != "rows"} for k, v in report["results"].items()},
        }
        out_path.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
