import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen, Request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

try:
    import numpy as np
    from career_rank.vector import ProductRanker, VectorRanker
except ModuleNotFoundError:
    np = None

from career_rank import catalog
from career_rank.search import Job, ROOT
from career_rank.understanding import extract
from career_rank.product import Product, handler


def sample(ident=1, title="Junior Python Engineer", city="Berlin, Germany"):
    return {"id":ident,"title":title,"location":{"name":city},"content":"&lt;p&gt;Python SQL API development&lt;/p&gt;",
            "absolute_url":f"https://job-boards.greenhouse.io/wooga/jobs/{ident}","updated_at":"2026-01-01"}


class CatalogueTests(unittest.TestCase):
    def test_decoding_filters_and_strips_markup(self):
        rows = catalog.decode_board({"jobs":[sample(),sample(2,city="London, UK")],"meta":{"total":2}},"wooga")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][5:7],("Junior","Python SQL API development"))
        self.assertEqual(rows[0][4],"Not specified")
        self.assertEqual(catalog.clean("<script>bad</script><p>good</p>"),"good")

    def test_snapshot_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.db"
            rows = catalog.decode_board({"jobs":[sample()],"meta":{"total":1}},"wooga")
            catalog.replace_board(path,"wooga",rows)
            with self.assertRaises(ValueError):
                catalog.decode_board({"jobs":[],"meta":{"total":1}},"wooga")
            with self.assertRaises(ValueError):
                catalog.decode_board({"jobs":[sample(),sample()],"meta":{"total":2}},"wooga")
            self.assertEqual(len(catalog.read(path)[0]),1)
            catalog.replace_board(path,"wooga",[])
            self.assertEqual(len(catalog.read(path)[0]),0)

    def test_links_and_csv(self):
        for bad in ("javascript:alert(1)","https://name:pw@example.com","https://a.com\\abc"):
            with self.assertRaises(ValueError):
                catalog.source_url(bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.db"
            self.assertEqual(catalog.import_csv(path,ROOT/"data/public-listing-snapshot.csv"),10)
            self.assertEqual(len(catalog.read(path)[0]),10)

    def test_save_survives_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.db"
            rows = catalog.decode_board({"jobs":[sample()],"meta":{"total":1}},"wooga")
            catalog.replace_board(path,"wooga",rows)
            catalog.save(path,rows[0][0],True)
            catalog.replace_board(path,"wooga",[])
            self.assertIn(rows[0][0],catalog.read(path)[3])
            catalog.save(path,rows[0][0],False)
            self.assertEqual(catalog.read(path)[3],{})

    def test_ollama_contract_and_grounding(self):
        class Fake:
            def open(self, request, timeout):
                self.request = request
                result = {"role_phrases":["AI Engineer","Staff Scientist"],
                          "skill_phrases":["Python","Kubernetes","SQL"]}
                return io.BytesIO(json.dumps({"response":json.dumps(result)}).encode())
        fake = Fake()
        got = extract("AI Engineer; Python and SQL. No Kubernetes.","resume","local",fake)
        self.assertEqual(got,{"role_phrases":["AI Engineer"],"skill_phrases":["Python","SQL"]})
        self.assertEqual(fake.request.full_url,"http://127.0.0.1:11434/api/generate")
        self.assertEqual(json.loads(fake.request.data)["format"]["type"],"object")


class FakeEmbed:
    key = "test-only-vectors"

    def __init__(self):
        self.batches = 0

    def encode(self,texts):
        self.batches+=1
        return np.ascontiguousarray([
            [1.,0.,0.] if "python" in t.lower() else
            [0.,1.,0.] if "finance" in t.lower() else [0.,0.,1.] for t in texts],dtype=np.float32)


@unittest.skipIf(np is None,"Install requirements-product.txt for product tests")
class ProductTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"test.sqlite"
        records = [sample(),sample(2,"Graduate Python Developer","Munich, Germany"),
                   {**sample(3,"Finance Analyst"),"content":"Finance and reporting"}]
        catalog.replace_board(self.path,"wooga",catalog.decode_board({"jobs":records,"meta":{"total":3}},"wooga"))
        self.embed = FakeEmbed()
        self.app = Product(self.path,self.embed,True,ollama="test")

    def tearDown(self):
        self.tmp.cleanup()

    def test_embedding_cache_and_filtered_ann(self):
        jobs,*_ = catalog.read(self.path)
        vec = VectorRanker(self.path,jobs,self.embed,approximate=True)
        self.assertEqual(self.embed.batches,1)
        VectorRanker(self.path,jobs,self.embed,approximate=False)
        self.assertEqual(self.embed.batches,1)
        ranked = vec.search("Python",5,{"city":"Munich, Germany"})
        self.assertEqual([x.job.id for x in ranked],["gh-wooga-2"])
        self.assertEqual(vec.search("unknown",5,{}),[])

    def test_rankers_and_fallback(self):
        with patch("career_rank.product.extract",side_effect=URLError("offline")):
            for method in ("keyword","vector","hybrid"):
                rows,_,warning = self.app.search({"query":"Python","method":method,"mode":"resume",
                                                  "understand":True,"city":"Berlin, Germany"})
                self.assertEqual(rows[0]["job"]["id"],"gh-wooga-1")
                self.assertIn("original text",warning)

    def test_http_search_save_and_origin(self):
        server = ThreadingHTTPServer(("127.0.0.1",0),handler(self.app))
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urlopen(base+"/",timeout=3) as reply:
            page = reply.read()
            self.assertIn(b"3 indexed listings",page)
            self.assertIn(b"Browse jobs",page)
            self.assertIn(b"Junior Python Engineer",page)
            self.assertIn(b"/assets/workspace.css",page)
            self.assertIn("script-src 'self'",reply.headers["Content-Security-Policy"])
            self.assertEqual(reply.headers["Referrer-Policy"],"same-origin")
        with urlopen(base+"/assets/workspace.css",timeout=3) as reply:
            self.assertEqual(reply.headers.get_content_type(),"text/css")
        query = urlencode({"query":"Python","method":"keyword","csrf":self.app.csrf}).encode()
        with urlopen(base+"/search",data=query,timeout=3) as reply:
            self.assertIn(b"Matching jobs",reply.read())
        req = Request(base+"/api/search",data=b'{"query":"Python","method":"vector"}',
                      headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=3) as reply:
            self.assertTrue(json.load(reply)["results"][0]["job"]["source"].startswith("https://"))
        body = urlencode({"job":"gh-wooga-1","wanted":"1","csrf":self.app.csrf}).encode()
        with urlopen(base+"/save",data=body,timeout=3) as reply:
            self.assertIn(b"Junior Python Engineer",reply.read())
        remove = urlencode({"job":"gh-wooga-1","wanted":"0","csrf":self.app.csrf}).encode()
        req = Request(base+"/save",data=remove,headers={"Accept":"application/json"})
        with urlopen(req,timeout=3) as reply:
            self.assertEqual(json.load(reply),{"count":0})
        req = Request(base+"/save",data=body,headers={"Origin":"https://unrelated.example"})
        with self.assertRaises(HTTPError) as err:
            urlopen(req,timeout=3)
        self.assertEqual(err.exception.code,403)
        err.exception.close()


if __name__=="__main__":
    unittest.main()
