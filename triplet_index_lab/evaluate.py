"""recall@k, MRR and per-query hits for each mode."""

from .retrieval import MODES, Config, Retriever


def evaluate(docs, queries, k=5, config=Config()):
    if k < 1:
        raise ValueError("k must be >= 1")
    modes = {}
    for mode in MODES:
        retriever = Retriever(docs, mode, config)
        rows = []
        for q in queries:
            ids = [h.doc_id for h in retriever.search(q.text)]
            ranks = {d: r for r, d in enumerate(ids, 1) if d in q.relevant}
            first = min(ranks.values(), default=None)
            hits = sorted(((d, r) for d, r in ranks.items() if r <= k), key=lambda x: x[1])
            rows.append({
                "query_id": q.id,
                "query": q.text,
                "relevant": sorted(q.relevant),
                "top": ids[:k],
                "hits": hits,
                "recall": len(hits) / len(q.relevant),
                "rr": 1 / first if first else 0.0,  # full ranking, not cut at k
                "first_rank": first,
            })
        modes[mode] = {
            "recall": sum(r["recall"] for r in rows) / len(rows),
            "mrr": sum(r["rr"] for r in rows) / len(rows),
            "queries": rows,
        }
    for mode in MODES[1:]:
        pairs = list(zip(modes[mode]["queries"], modes["text"]["queries"]))
        modes[mode]["vs_text"] = {
            "better": sum(a["rr"] > b["rr"] for a, b in pairs),
            "worse": sum(a["rr"] < b["rr"] for a, b in pairs),
            "same": sum(a["rr"] == b["rr"] for a, b in pairs),
        }
    return {
        "k": k,
        "config": config,
        "n_docs": len(docs),
        "n_queries": len(queries),
        "n_docs_with_triplets": sum(bool(d.triplets) for d in docs),
        "n_triplets": sum(len(d.triplets) for d in docs),
        "modes": modes,
    }


def format_hits(row):
    return ", ".join(f"{d}@{r}" for d, r in row["hits"]) or "-"


def format_text(result):
    k, c = result["k"], result["config"]
    lines = [
        f"{result['n_docs']} docs ({result['n_docs_with_triplets']} with triplets, "
        f"{result['n_triplets']} triplets), {result['n_queries']} queries",
        f"dual: triplet weight {c.triplet_weight:g}, rrf k {c.rrf_k:g}, "
        f"triplet unit {c.triplet_unit}",
        "",
        f"{'mode':<8}{f'recall@{k}':>10}{'MRR':>8}   first-hit rank vs text",
    ]
    for mode, m in result["modes"].items():
        v = m.get("vs_text")
        note = f"{v['better']} better, {v['worse']} worse, {v['same']} same" if v else "baseline"
        lines.append(f"{mode:<8}{m['recall']:>10.3f}{m['mrr']:>8.3f}   {note}")
    lines += ["", f"per-query hits (doc@rank within top {k}; RR uses the full ranking)"]
    for i, row in enumerate(result["modes"]["text"]["queries"]):
        lines.append(f"{row['query_id']}: {row['query']}  [relevant: {', '.join(row['relevant'])}]")
        for mode, m in result["modes"].items():
            r = m["queries"][i]
            lines.append(f"    {mode:<7} recall {r['recall']:.2f}  RR {r['rr']:.2f}  "
                         f"hits {format_hits(r)}")
    return "\n".join(lines)
