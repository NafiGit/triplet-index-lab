# triplet-index-lab

## The problem

It is common to have an LLM extract `(subject, relation, object)` triplets from documents
and use them to help retrieval. The usual shortcut is to paste the triplets onto the
document and index the result. That changes the document's length and term counts, and a
wrong extraction gets mixed in with the real text. The alternative is to index triplets
on their own and merge the two rankings.

Which works better depends on your documents, your extractor and your queries. This tool
measures it on your own data, with BM25 and three modes:

| mode | what is indexed | ranking |
|---|---|---|
| `text` | document text | BM25 (the baseline) |
| `inline` | text plus its triplets, as one document | BM25 |
| `dual` | text in one index, triplets in another | reciprocal rank fusion (RRF) of the two |

It does not call an LLM. You bring the triplets.

![triplet-index-lab demo report comparing text, inline and dual modes on synthetic demo data](docs/demo-report.png)

Screenshot of the demo report. The demo data is synthetic and labelled as demo data.

## Usage

Python 3.9 or newer, standard library only, nothing to install. Run from this directory:

```sh
python3 -m triplet_index_lab demo --html report.html
python3 -m triplet_index_lab eval --docs docs.jsonl --queries queries.jsonl -k 5 --html report.html
python3 -m triplet_index_lab search "who founded the observatory" \
    --docs triplet_index_lab/demo_data/docs.jsonl --mode dual
```

`python3 triplet-index-lab` does the same as `python3 -m triplet_index_lab`.

Options for `demo`, `eval` and `search`:

| option | default | meaning |
|---|---|---|
| `--triplet-weight W` | 1.0 | weight of the triplet ranking in `dual`; 0 gives the `text` ranking |
| `--rrf-k N` | 60 | RRF constant |
| `--triplet-unit triplet\|doc` | triplet | `dual` only: see below |
| `--k1`, `--b` | 1.5, 0.75 | BM25 parameters |

`eval` also takes `-k` (default 5; `demo` uses 3) and `--html PATH`. The HTML report is
one dark file with an inline SVG chart and a per-query table, with no scripts or network
requests. `--html` overwrites an existing file, except the input files.

## Input format

One JSON object per line, UTF-8. Blank lines are ignored.

`docs.jsonl` (`triplets` is optional):

```json
{"id": "d1", "text": "Set up in 1931 by Ilse Harrow.", "triplets": [["Velmora Observatory", "founded by", "Ilse Harrow"]]}
```

A triplet may also be `{"subject": "...", "relation": "...", "object": "..."}`.

`queries.jsonl` (`relevant` lists the ids of documents that should be retrieved):

```json
{"id": "q1", "text": "Who founded the Velmora Observatory?", "relevant": ["d1"]}
```

Duplicate ids, unknown relevant ids and malformed triplets stop the run with the file and
line number.

## How scoring works

- **Tokens:** case-folded runs of letters and digits. `founded_by` becomes `founded`, `by`.
  No stemming, no stopword removal.
- **BM25:** IDF is `ln(1 + (N - df + 0.5) / (df + 0.5))`; each distinct query term counts once.
- **Dual:** `score = 1/(k + text_rank) + W/(k + triplet_rank)`. A ranking that does not
  contain the document adds nothing. With `--triplet-unit triplet`, each triplet is indexed
  alone and a document takes the rank of its best one.
- **Ties:** equal BM25 scores are ordered by document id. Equal fused scores are ordered by
  text rank, then id.
- **recall@k:** share of a query's relevant documents in the top k, averaged over queries.
- **MRR:** reciprocal rank of the first relevant document over the full ranking (not cut at
  k), 0 if none is retrieved.

`inline` and `dual` differ in two ways by default: where triplets are indexed, and how
finely. Use `--triplet-unit doc` to keep one triplet entry per document, so that you are
comparing closer to placement alone.

## About the demo data

The bundled data is **synthetic**: 12 fictional documents and 8 queries written by hand to
exercise the three modes. One triplet (on `d10`) is deliberately unsupported by its text.
The demo currently gives:

| mode | recall@3 | MRR |
|---|---|---|
| text | 0.938 | 0.938 |
| inline | 1.000 | 1.000 |
| dual | 1.000 | 0.938 |

Here `inline` does at least as well as `dual`. This says nothing about which is better in
general; a different handful of documents could reverse it.

Query `q1` shows how fragile equal-weight fusion can be. `d01` ranks 2nd on text and 1st
on triplets, and the distractor `d03` ranks 1st and 2nd, so their fused scores tie exactly.
The text-rank tie-break then puts the distractor first. A weight slightly above 1 reverses
that, but costs another query: at `--triplet-weight 1.1`, `q1` improves while `q5` drops
from rank 1 to rank 2, because the unsupported triplet on `d10` now outweighs the text
evidence for `d09`. MRR stays at 0.938.

## Honest limits

- **Lexical only.** No embeddings or reranker. Results may not carry over to dense or
  hybrid retrieval.
- **Your triplets decide the outcome.** The tool does not check that they are correct or
  supported by the text.
- **Small query sets are noisy.** There is no significance test. With a few dozen queries,
  read the per-query table and do not trust small differences.
- **Tuning leaks.** If you pick `--triplet-weight` on the queries you report, the result is
  optimistic. Tune on one set and report on another.
- **First-hit comparison.** The "better / worse / same" column compares only the rank of the
  first relevant document, so a second relevant document moving up does not show there.
- **Tokenizer.** It does not segment Chinese, Japanese or Thai, and it splits words at
  combining marks, which affects Hindi and other Indic scripts.
- **In memory.** Meant for experiments, not large corpora.

The question was prompted by a research finding about indexing extracted triplets
separately. This is an independent implementation: it does not reproduce that study and
copies none of its code or text.

## Tests

```sh
python3 -m unittest -v
```

## License

MIT, see `LICENSE`.
