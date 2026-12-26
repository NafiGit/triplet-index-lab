import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from triplet_index_lab.bm25 import BM25, tokenize
from triplet_index_lab.cli import DEMO, main
from triplet_index_lab.data import DataError, Doc, Query, load_docs, load_queries
from triplet_index_lab.evaluate import evaluate
from triplet_index_lab.report import chart, render
from triplet_index_lab.retrieval import Config, Retriever, rrf

DOCS = [
    Doc("a", "apple banana", (("cherry", "grows_in", "orchard"),)),
    Doc("b", "banana banana split"),
    Doc("c", "unrelated words entirely"),
]


def ids(hits):
    return [h.doc_id for h in hits]


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class BM25Tests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Founded_by  ILSE, in 1931!"),
                         ["founded", "by", "ilse", "in", "1931"])

    def test_score_matches_formula(self):
        index = BM25([["x"], ["y", "y", "y"]], k1=1.5, b=0.75)
        idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
        expected = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1 / 2))
        self.assertAlmostEqual(index.scores(["x"])[0], expected)
        self.assertEqual(set(index.scores(["x"])), {0})

    def test_rare_term_weighs_more(self):
        index = BM25([["common", "rare"], ["common"], ["common"]])
        self.assertGreater(index.idf("rare"), index.idf("common"))
        self.assertGreater(index.idf("common"), 0)

    def test_empty_index_and_bad_parameters(self):
        self.assertEqual(BM25([]).scores(["x"]), {})
        with self.assertRaises(ValueError):
            BM25([], b=2)


class RetrievalTests(unittest.TestCase):
    def test_modes_see_triplets_differently(self):
        self.assertEqual(ids(Retriever(DOCS, "text").search("cherry")), [])
        self.assertEqual(ids(Retriever(DOCS, "inline").search("cherry")), ["a"])
        hit = Retriever(DOCS, "dual").search("cherry")[0]
        self.assertEqual((hit.doc_id, hit.text_rank, hit.triplet_rank), ("a", None, 1))
        self.assertEqual(hit.triplet, ("cherry", "grows_in", "orchard"))

    def test_rrf_values_and_weight(self):
        fused = {d: s for d, s, _, _ in rrf(["x", "y"], ["y"], 2.0, 60)}
        self.assertAlmostEqual(fused["y"], 1 / 62 + 2 / 61)
        self.assertAlmostEqual(fused["x"], 1 / 61)
        self.assertEqual(rrf(["x"], ["y"], 0.5, 60)[0][0], "x")
        self.assertEqual(rrf(["x"], ["y"], 2.0, 60)[0][0], "y")

    def test_zero_weight_equals_text(self):
        for query in ("banana", "cherry", "apple orchard split"):
            with self.subTest(query=query):
                self.assertEqual(
                    ids(Retriever(DOCS, "dual", Config(triplet_weight=0)).search(query)),
                    ids(Retriever(DOCS, "text").search(query)))

    def test_triplet_unit_doc(self):
        hit = Retriever(DOCS, "dual", Config(triplet_unit="doc")).search("orchard")[0]
        self.assertEqual((hit.doc_id, hit.triplet), ("a", None))

    def test_no_triplets_at_all(self):
        docs = [Doc("a", "apple"), Doc("b", "pear")]
        self.assertEqual(ids(Retriever(docs, "dual").search("apple")), ["a"])

    def test_bad_config(self):
        for bad in ({"triplet_weight": -1}, {"triplet_weight": math.nan}, {"rrf_k": -1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Config(**bad)


class EvaluateTests(unittest.TestCase):
    def test_metrics(self):
        queries = [Query("1", "banana", frozenset({"a", "b"})),
                   Query("2", "cherry", frozenset({"a"}))]
        result = evaluate(DOCS, queries, k=1)
        text = result["modes"]["text"]
        # banana ranks b then a, so at k=1 one of two relevant docs; cherry finds nothing.
        self.assertEqual(text["queries"][0]["hits"], [("b", 1)])
        self.assertAlmostEqual(text["recall"], 0.25)
        self.assertAlmostEqual(text["mrr"], 0.5)
        self.assertEqual(result["modes"]["inline"]["vs_text"]["better"], 1)

    def test_rr_uses_full_ranking(self):
        result = evaluate(DOCS, [Query("1", "banana", frozenset({"a"}))], k=1)
        row = result["modes"]["text"]["queries"][0]
        self.assertEqual((row["recall"], row["rr"]), (0.0, 0.5))


class DataAndCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, text, name="f.jsonl"):
        path = Path(self.tmp.name) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_object_triplets_and_blank_lines(self):
        path = self.write('\n{"id":"a","text":"t","triplets":'
                          '[{"subject":"s","relation":"r","object":"o"}]}\n\n')
        self.assertEqual(load_docs(path)[0].triplets, (("s", "r", "o"),))

    def test_invalid_docs(self):
        for bad in ("", "nope", "[1]", '{"id":"a"}',
                    '{"id":"a","text":"t","triplets":[["s","r"]]}',
                    '{"id":"a","text":"t"}\n{"id":"a","text":"t"}'):
            with self.subTest(bad=bad), self.assertRaises(DataError):
                load_docs(self.write(bad))

    def test_invalid_queries(self):
        for bad in ('{"id":"q","text":"t","relevant":[]}',
                    '{"id":"q","text":"t","relevant":["missing"]}'):
            with self.subTest(bad=bad), self.assertRaises(DataError):
                load_queries(self.write(bad), DOCS)

    def test_cli_eval_search_and_errors(self):
        docs = self.write('{"id":"a","text":"apple pie"}\n', "docs.jsonl")
        queries = self.write('{"id":"q","text":"apple","relevant":["a"]}\n', "queries.jsonl")
        inputs = ("--docs", str(docs), "--queries", str(queries))
        code, out, _ = run("eval", *inputs)
        self.assertEqual(code, 0)
        self.assertIn("recall@5", out)
        self.assertIn("a@1", out)
        code, out, _ = run("search", "apple", "--docs", str(docs))
        self.assertEqual(code, 0)
        self.assertIn("text rank 1, triplet rank -", out)
        code, _, err = run("eval", "--docs", str(docs) + ".missing", "--queries", str(queries))
        self.assertEqual(code, 2)
        self.assertIn("error:", err)
        before = docs.read_text()
        code, _, _ = run("eval", *inputs, "--html", str(docs))
        self.assertEqual((code, docs.read_text()), (2, before))


class ReportTests(unittest.TestCase):
    def test_demo_report(self):
        docs = load_docs(DEMO / "docs.jsonl")
        result = evaluate(docs, load_queries(DEMO / "queries.jsonl", docs), k=3)
        svg = ElementTree.fromstring(chart(result))
        self.assertEqual(len(svg.findall("g")), 6)
        page = render(result, demo=True)
        self.assertIn("DEMO DATA", page)
        for external in ("<script", "http://", "https://"):
            self.assertNotIn(external, page)

    def test_user_text_is_escaped(self):
        docs = [Doc("<img>", "apple")]
        page = render(evaluate(docs, [Query("q", "<script>apple", frozenset({"<img>"}))]))
        self.assertNotIn("<script>", page)
        self.assertNotIn("<img>", page)
        self.assertNotIn("DEMO DATA", page)


if __name__ == "__main__":
    unittest.main()
