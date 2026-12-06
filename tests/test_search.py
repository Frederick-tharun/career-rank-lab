import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen, Request
from http.server import ThreadingHTTPServer

from career_rank.search import SearchIndex, load_jobs, Job, METHODS, FIELDS, ROOT, concepts
from career_rank.evaluate import evaluate, metrics, paired_interval
from career_rank.web import make_handler, perform

INDEX = SearchIndex(load_jobs())


class SearchTests(unittest.TestCase):
    def test_exact(self):
        self.assertIn(INDEX.search("Power BI KPI dashboards", "keyword")[0].job.id, {"j02", "j18"})

    def test_paraphrase_and_evidence(self):
        result = INDEX.search("response times", "concept")
        self.assertTrue(result)
        self.assertIn("deployment", result[0].concepts)
        self.assertFalse(INDEX.search("response times", "keyword"))

    def test_no_forced_fallback(self):
        for method in METHODS:
            self.assertEqual(INDEX.search("ballet choreographer", method), [])
            self.assertEqual(INDEX.search("Power BI", method, city="Tokyo"), [])

    def test_hard_filters(self):
        for method in METHODS:
            hits = INDEX.search("SQL Python retention dashboards customer service", method,
                                city=" BERLIN ", level="junior", language="english", work_mode="remote")
            self.assertTrue(hits)
            self.assertTrue(all((h.job.city, h.job.level, h.job.language, h.job.work_mode)
                                == ("Berlin", "junior", "English", "remote") for h in hits))

    def test_determinism(self):
        for method in METHODS:
            ids = [r.job.id for r in INDEX.search("SQL Python analytics", method, k=3)]
            self.assertLessEqual(len(ids), 3)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(ids, [r.job.id for r in INDEX.search("analytics Python SQL", method, k=3)])

    def test_phrase_boundary(self):
        self.assertNotIn("integration", concepts("capital city"))
        self.assertIn("integration", concepts("REST API integration"))

    def test_duplicate_csv_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "dupe.csv"
            with p.open("w", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=Job.__annotations__)
                writer.writeheader()
                for _ in range(2):
                    writer.writerow(vars(INDEX.jobs[0]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_jobs(p)

    def test_request_validation(self):
        for data in ({}, {"query": []}, {"query": "sql", "method": []},
                     {"query": "sql", "k": True}, {"query": "sql", "k": 21},
                     {"query": "sql", "level": 1}, {"query": "sql", "bogus": 1}):
            with self.assertRaises(ValueError):
                perform(INDEX, data)

    def test_public_snapshot_import(self):
        sample = load_jobs(ROOT / "data/public-listing-snapshot.csv")
        self.assertEqual(len(sample), 10)
        self.assertTrue(SearchIndex(sample).search("retrieval experiments"))

    def test_metrics_and_abstention(self):
        self.assertAlmostEqual(metrics(["bad", "excellent"], {"excellent": 3})["rr"], .5)
        self.assertAlmostEqual(metrics(["good"], {"good": 3})["precision"], .2)
        self.assertEqual(metrics([], {}), {"abstained": True})
        self.assertEqual(metrics(["false hit"], {}), {"abstained": False})
        self.assertAlmostEqual(metrics(["a", "b"], {"a": 3, "b": 2})["ndcg"], 1.)
        self.assertEqual(paired_interval([.25] * 4, draws=20), [.25, .25, .25])

    def test_benchmark_integrity(self):
        ex = json.loads((ROOT / "data/queries.json").read_text())
        self.assertEqual(len(ex), len({q["id"] for q in ex}))
        self.assertEqual(len(ex), len({q["query"] for q in ex}))
        jobs = {j.id: j for j in INDEX.jobs}
        for q in ex:
            for doc_id, grade in q["grade"].items():
                self.assertIn(grade, (1, 2, 3))
                self.assertIn(doc_id, jobs)
                for f in FIELDS:
                    if f in q:
                        self.assertEqual(q[f], getattr(jobs[doc_id], f))
        scored = evaluate(INDEX, [q for q in ex if q["split"] == "test"], repetitions=1)
        self.assertEqual(scored["query_count"], 14)
        self.assertEqual(set(scored["methods"]), set(METHODS))


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(INDEX))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def test_health_and_home(self):
        with urlopen(self.base + "/healthz", timeout=3) as reply:
            self.assertEqual(json.load(reply), {"status": "ok"})
        with urlopen(self.base + "/", timeout=3) as reply:
            self.assertIn(b"Career Rank Lab", reply.read())
            self.assertEqual(reply.headers["Cache-Control"], "no-store")

    def test_api_filter_and_empty(self):
        def send(obj):
            req = Request(self.base + "/api/search", data=json.dumps(obj).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=3) as reply:
                return json.load(reply)["results"]
        hits = send({"query": "SQL power BI", "city": "Erlangen", "k": 2})
        self.assertEqual(hits[0]["job"]["id"], "j02")
        self.assertEqual(send({"query": "archaeology"}), [])

    def test_html_compare_and_escape(self):
        q = '<script>alert(1)</script> Power BI'
        with urlopen(self.base + "/search", data=urlencode({"query": q}).encode(), timeout=3) as reply:
            html = reply.read().decode()
        self.assertIn("Hybrid (rank fusion)", html)
        self.assertIn("Keyword (BM25)", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)

    def test_malformed_and_oversized_api(self):
        for body, code in ((b"{", 400), (b"x" * 17000, 413)):
            with self.assertRaises(HTTPError) as caught:
                urlopen(self.base + "/api/search", data=body, timeout=3)
            self.assertEqual(caught.exception.code, code)
            caught.exception.close()
