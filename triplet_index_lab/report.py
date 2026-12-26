"""Self-contained HTML report (inline CSS and SVG, no scripts, no network)."""

from html import escape

from .evaluate import format_hits

# Series colours: first three dark-surface slots of a colour-blind-checked palette.
# Gold is used for page chrome only, never to identify a series.
COLORS = {"text": "#338ced", "inline": "#e76624", "dual": "#00a888"}

CSS = """
:root{color-scheme:dark}
body{margin:0;background:#0b0b0b;color:#efefef;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:auto;padding:28px 18px}
h1,h2{color:#e8b83e;font-weight:600}h1{margin:0 0 4px}h2{margin-top:32px;font-size:1.15rem}
.muted{color:#a8a8a8}
.demo{border:1px solid #e8b83e;border-radius:6px;padding:10px 14px;color:#f3d585}
.card{background:#191919;border:1px solid #4a3d18;border-radius:8px;padding:14px;margin:12px 0;overflow-x:auto}
svg{display:block;width:100%;height:auto;max-width:720px;margin:auto}
svg text{fill:#a8a8a8;font-size:13px}svg .val{fill:#efefef}
rect.hit{fill:transparent}g.bar:hover path{opacity:.75}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #303030;padding:7px 10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
th{color:#e8b83e;font-weight:600;overflow-wrap:normal}
tbody.q tr:last-child td,tbody.q td[rowspan]{border-bottom:2px solid #6b5720}
td[rowspan]{min-width:220px}
"""


def _bar(x, y, width, height, color):
    """A bar with a rounded data end and a square baseline."""
    r = min(4, height, width / 2)
    return (f'<path fill="{color}" d="M{x},{y + height}V{y + r}Q{x},{y} {x + r},{y}'
            f'H{x + width - r}Q{x + width},{y} {x + width},{y + r}V{y + height}Z"/>')


def chart(result):
    top, base, left = 52, 266, 48
    k = result["k"]
    out = [f'<svg viewBox="0 0 720 300" role="img" '
           f'aria-label="recall@{k} and MRR for text, inline and dual modes">']
    for i, mode in enumerate(result["modes"]):
        x = left + i * 90
        out.append(f'<rect x="{x}" y="8" width="12" height="12" rx="2" fill="{COLORS[mode]}"/>'
                   f'<text x="{x + 18}" y="19">{mode}</text>')
    for tick in (0, 0.25, 0.5, 0.75, 1):
        y = base - tick * (base - top)
        stroke = "#474747" if tick == 0 else "#303030"
        out.append(f'<line x1="{left}" x2="708" y1="{y}" y2="{y}" stroke="{stroke}"/>'
                   f'<text x="{left - 8}" y="{y + 4}" text-anchor="end">{tick:g}</text>')
    for g, (key, label) in enumerate((("recall", f"recall@{k}"), ("mrr", "MRR"))):
        start = left + 60 + g * 330
        for i, (mode, m) in enumerate(result["modes"].items()):
            value, x = m[key], start + i * 66
            height = round(value * (base - top), 2)
            y = base - height
            bar = _bar(x, y, 64, height, COLORS[mode]) if height else ""
            out.append(f'<g class="bar"><title>{mode} {label}: {value:.3f}</title>'
                       f'<rect class="hit" x="{x}" y="{top}" width="64" height="{base - top}"/>'
                       f'{bar}<text class="val" x="{x + 32}" y="{y - 6}" text-anchor="middle">'
                       f'{value:.3f}</text></g>')
        out.append(f'<text x="{start + 98}" y="{base + 22}" text-anchor="middle">{label}</text>')
    out.append("</svg>")
    return "".join(out)


def render(result, demo=False):
    c, k = result["config"], result["k"]
    summary = []
    for mode, m in result["modes"].items():
        v = m.get("vs_text")
        note = f"{v['better']} better / {v['worse']} worse / {v['same']} same" if v else "baseline"
        summary.append(f"<tr><td>{mode}</td><td>{m['recall']:.3f}</td>"
                       f"<td>{m['mrr']:.3f}</td><td>{note}</td></tr>")
    bodies = []
    for i, q in enumerate(result["modes"]["text"]["queries"]):
        rows = []
        for n, (mode, m) in enumerate(result["modes"].items()):
            r = m["queries"][i]
            head = ""
            if n == 0:
                head = (f'<td rowspan="{len(result["modes"])}"><b>{escape(q["query_id"])}</b><br>'
                        f'{escape(q["query"])}<br><span class="muted">relevant: '
                        f'{escape(", ".join(q["relevant"]))}</span></td>')
            rows.append(f"<tr>{head}<td>{mode}</td><td>{r['recall']:.2f}</td><td>{r['rr']:.2f}</td>"
                        f"<td>{escape(format_hits(r))}</td>"
                        f'<td class="muted">{escape(", ".join(r["top"]) or "-")}</td></tr>')
        bodies.append(f'<tbody class="q">{"".join(rows)}</tbody>')
    banner = ('<p class="demo"><b>DEMO DATA.</b> Small, hand-written, fictional documents and '
              'triplets. These numbers show how the tool behaves and are not evidence about '
              'any method.</p>' if demo else "")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>triplet-index-lab report</title><style>{CSS}</style></head><body><main>
<h1>triplet-index-lab</h1>
<p class="muted">{result['n_docs']} docs ({result['n_docs_with_triplets']} with triplets,
{result['n_triplets']} triplets) &middot; {result['n_queries']} queries &middot; k={k} &middot;
triplet weight {c.triplet_weight:g} &middot; rrf k {c.rrf_k:g} &middot; triplet unit {c.triplet_unit}
&middot; BM25 k1={c.k1:g} b={c.b:g}</p>
{banner}
<h2>Modes compared</h2><div class="card">{chart(result)}</div>
<div class="card"><table><thead><tr><th>mode</th><th>recall@{k}</th><th>MRR</th>
<th>first-hit rank vs text</th></tr></thead><tbody>{"".join(summary)}</tbody></table></div>
<h2>Per query</h2><div class="card"><table><thead><tr><th>query</th><th>mode</th><th>recall</th>
<th>RR</th><th>hits (doc@rank)</th><th>top {k}</th></tr></thead>{"".join(bodies)}</table></div>
<p class="muted">RR uses the full ranking; recall and hits stop at rank {k}. Equal scores are
ordered deterministically, so check close results before drawing conclusions.</p>
</main></body></html>
"""
