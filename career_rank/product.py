"""Career Rank: local real-listing search, matching, and saved shortlist."""
import argparse
from dataclasses import asdict
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
from threading import RLock
import time
from urllib.parse import parse_qs

from . import catalog
from .search import FIELDS
from .understanding import extract

CSS = '''*{box-sizing:border-box}body{margin:0;color:#173040;background:#f1f5f3;font:16px/1.5 system-ui}
main,header div{max-width:1000px;padding:24px;margin:auto}header{color:#fff;background:#123d3c}
h1{font-size:clamp(2rem,4vw,3rem);margin:.1em 0}article,form.search{background:white;border:1px solid #bbcfc8;
border-radius:14px;padding:18px;margin:12px 0}label{display:grid;font-weight:600;gap:4px}label.check{display:block}
input,button,select,textarea{font:inherit;padding:8px;border:1px solid #66877f;border-radius:6px}textarea{width:100%;resize:vertical}
fieldset{display:flex;flex-wrap:wrap;gap:12px;border:0;padding:0;margin:13px 0}button{background:#005e63;color:white;cursor:pointer}
a{color:#006454}header a{color:white}small{color:#375d62}header small{color:#c5e1da}
.cardActions{display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-top:8px}article h3{margin:.25em 0}
.notice{background:#e5efeb;padding:12px;border-radius:6px}.nav{display:flex;gap:18px}'''


class Product:
    def __init__(self,path,embedder,approximate=False,threshold=.30,ollama=None):
        self.path,self.embedder,self.approximate,self.ollama = path,embedder,approximate,ollama
        self.threshold,self.lock,self.last = threshold,RLock(),0
        self.version = None
        self.csrf = secrets.token_urlsafe(32)

    def state(self):
        from .vector import ProductRanker
        with self.lock:
            if time.monotonic() - self.last > 3 or self.version is None:
                jobs,sources,feeds,_ = catalog.read(self.path)
                version = tuple(feeds)
                if version != self.version:
                    self.ranker = ProductRanker(self.path,jobs,self.embedder,self.approximate,self.threshold)
                    self.jobs,self.sources,self.feeds,self.version = jobs,sources,feeds,version
                self.last = time.monotonic()
            return self.ranker,self.jobs,self.sources,self.feeds

    def search(self,data):
        if not isinstance(data,dict) or set(data)-{"query","mode","understand","method","k",*FIELDS}:
            raise ValueError("Invalid request fields.")
        q = data.get("query","")
        mode = data.get("mode","query")
        method = data.get("method","hybrid")
        understand = data.get("understand",False)
        if type(understand) is not bool or not isinstance(q,str) or not q.strip() or len(q)>6000:
            raise ValueError("Enter 1–6,000 characters.")
        if mode not in ("query","resume") or method not in ("hybrid","vector","keyword"):
            raise ValueError("Unknown search or ranking mode.")
        k = data.get("k",12)
        filters = {field:data.get(field,"") for field in FIELDS}
        if type(k) is not int or not 1 <= k <= 30 or any(
                not isinstance(v,str) or len(v)>250 for v in filters.values()):
            raise ValueError("Invalid filters or result limit.")
        search_text = q
        notes = {}
        warning = ""
        if understand:
            if not self.ollama:
                warning = "No local model configured. Used the original text instead."
            else:
                try:
                    notes = extract(q,mode,self.ollama)
                    phrases = notes["role_phrases"] + notes["skill_phrases"]
                    if phrases:
                        search_text = " ".join(phrases) if mode == "resume" else " ".join((q,*phrases))
                    else:
                        warning = "The model found no grounded phrases. Used the original text instead."
                except (OSError,ValueError,TypeError,KeyError):
                    warning = "The local model did not return usable output. Used the original text instead."
        ranker,_,sources,_ = self.state()
        hits = ranker.results(search_text,method,k,filters)
        return [{"job":{**asdict(h.job),**sources[h.job.id]}, "score":h.score,
                 "terms":h.terms,"concepts":h.concepts} for h in hits],notes,warning


def render(app, data=None, rows=None, notes=None, warning="", saved_only=False):
    data = data or {}
    _,jobs,sources,feeds = app.state()
    # Read bookmark IDs independently of the listing index lifetime.
    with catalog.db(app.path) as conn:
        saved = dict(conn.execute("SELECT job_id,saved_at FROM saved"))
    e = escape
    def select(name,label,options,default=""):
        selected = data.get(name,default)
        opts = "".join(f'<option value="{e(value)}"{" selected" if selected==value else ""}>{e(caption)}</option>'
                       for value,caption in options)
        return f'<label>{e(label)}<select name="{name}">{opts}</select></label>'
    filters = "".join(select(key,"Location" if key=="city" else key.replace("_"," ").title(),
                   [("","Any")]+[(x,x) for x in sorted({getattr(j,key) for j in jobs},key=str.casefold)])
                      for key in ("city","work_mode","level"))
    choices = select("mode","Match by",[("query","Job search"),("resume","Résumé / skills")],"query")
    rankers = select("method","Ranking",[("hybrid","Hybrid"),("vector","Embedding"),("keyword","Keyword")],"hybrid")
    if saved_only:
        rows = [{"job":{**asdict(j),**sources[j.id]}} for j in jobs if j.id in saved]
    cards = []
    for row in rows or []:
        j = row["job"]
        terms = ", ".join(row.get("terms",())) or "None"
        mark = "0" if j["id"] in saved else "1"
        label = "Remove from saved" if mark=="0" else "Save job"
        date = j["observed"][:10]
        origin = "Imported" if j["board"]=="csv" else "Feed refreshed"
        cards.append(f'''<article><small>{e(j["company"])} · {e(j["city"])} · {e(j["work_mode"])} · {origin} {e(date)}</small>
<h3>{e(j["title"])}</h3><p>{e(j["description"][:370])}{"…" if len(j["description"])>370 else ""}</p>
<details><summary>Search evidence</summary><p>Shared terms: {e(terms)}. An embedding score reflects similarity, not hiring eligibility.</p></details>
<div class="cardActions"><a rel="noopener noreferrer" href="{e(j["source"])}">View original posting ↗</a>
<form method="post" action="/save"><input type="hidden" name="csrf" value="{app.csrf}">
<input type="hidden" name="job" value="{e(j["id"])}"><input type="hidden" name="wanted" value="{mark}">
<button>{label}</button></form></div></article>''')
    unavailable = set(saved)-{j.id for j in jobs}
    if saved_only:
        for key in sorted(unavailable):
            cards.append(f'''<article><p>This saved job is no longer in the current catalogue.</p>
<form action="/save" method="post"><input type="hidden" name="csrf" value="{app.csrf}">
<input type="hidden" name="wanted" value="0"><input type="hidden" name="job" value="{e(key)}"><button>Remove from saved</button></form></article>''')
    active = [f for f in feeds if f[0]!="csv"]
    freshness = " · ".join(f"{e(catalog.BOARDS.get(b,b))}: {n} ({e(stamp[:10])})" for b,stamp,n in active)
    if not jobs:
        freshness = "No listings yet. Run the sync command in the README or import a source CSV."
    else:
        freshness = freshness or "Imported listings. Check each original source for current availability."
    result = (f"<h2>{'Saved jobs' if saved_only else 'Matching jobs'}</h2>" +
              ("".join(cards) or "<p>No matches in the current catalogue.</p>")) if rows is not None else ""
    grounded = "" if not notes else "<p>Extracted phrases: " + e(", ".join(sum(notes.values(),[])) or "none") + "</p>"
    checked = "checked" if data.get("understand") else ""
    alert = f'<p class="notice" role="status">{e(warning)}</p>' if warning else ""
    form = "" if saved_only else f'''<form class="search" action="/search" method="post">
<input type="hidden" name="csrf" value="{app.csrf}"><fieldset>{choices}{rankers}{filters}</fieldset>
<label>What are you looking for?
<textarea name="query" rows="4" maxlength="6000" required placeholder="Example: build RAG search and evaluate retrieval relevance">{e(data.get("query",""))}</textarea></label>
<p><label class="check"><input type="checkbox" name="understand" value="yes" {checked}>
Extract explicit roles and skills with local Ollama (optional)</label></p>
<button>Find jobs</button></form>'''
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Career Rank · Job search</title><style>{CSS}</style><header><div><h1>Career Rank</h1>
<p>Find roles from employer feeds using a search query or your skills.</p><nav class="nav"><a href="/">Search</a>
<a href="/saved">Saved jobs ({len(saved)})</a></nav></div></header><main><p class="notice">{len(jobs)} indexed listings. {freshness}</p>
<p>Search text is processed locally and not saved. Remove contact details before pasting a résumé.</p>
{form}{alert}{grounded}{result}</main></html>'''


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def send(self,body,mime="text/html",status=200):
            raw = body.encode()
            self.send_response(status)
            self.send_header("Content-Type",mime+"; charset=utf-8")
            self.send_header("Content-Length",str(len(raw)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            self.send_header("Referrer-Policy","no-referrer")
            self.end_headers()
            self.wfile.write(raw)

        def allowed_host(self):
            return self.headers.get("Host") in {
                f"localhost:{self.server.server_port}",f"127.0.0.1:{self.server.server_port}"}

        def do_GET(self):
            if not self.allowed_host():
                return self.send("Invalid Host","text/plain",400)
            if self.path in ("/","/saved"):
                return self.send(render(app,saved_only=self.path=="/saved"))
            if self.path=="/healthz":
                return self.send(json.dumps({"status":"ok","listings":len(app.state()[1])}),"application/json")
            self.send("Not found","text/plain",404)

        def do_POST(self):
            if not self.allowed_host():
                return self.send("Invalid Host","text/plain",400)
            origin = self.headers.get("Origin")
            if origin and origin != "http://"+self.headers["Host"]:
                return self.send("Cross-origin request rejected","text/plain",403)
            api = self.path=="/api/search"
            if self.path not in ("/search","/save","/api/search"):
                return self.send("Not found","text/plain",404)
            try:
                size = int(self.headers.get("Content-Length","0"))
                if not 0 < size <= 30_000:
                    return self.send("Invalid request size","text/plain",413)
                b = self.rfile.read(size).decode()
                if api:
                    if self.headers.get_content_type()!="application/json":
                        return self.send("Expected application/json","text/plain",415)
                    rows,notes,warning = app.search(json.loads(b))
                    return self.send(json.dumps({"results":rows,"extraction":notes,"notice":warning}),"application/json")
                data = {k:v[0] for k,v in parse_qs(b,max_num_fields=16,keep_blank_values=True).items()}
                if not secrets.compare_digest(data.pop("csrf",""), app.csrf):
                    return self.send("Reload the page and try again.","text/plain",403)
                if self.path=="/save":
                    if data.get("wanted") not in {"0","1"}:
                        raise ValueError("Invalid saved-listing action.")
                    catalog.save(app.path,data["job"],data["wanted"]=="1")
                    self.send_response(303)
                    self.send_header("Location","/saved")
                    self.send_header("Content-Length","0")
                    self.end_headers()
                    return
                data["understand"] = data.get("understand")=="yes"
                rows,notes,warning = app.search(data)
                self.send(render(app,data,rows,notes,warning))
            except (ValueError,KeyError) as err:
                return self.send(json.dumps({"error":str(err)}) if api else render(app,warning=str(err)),
                                 "application/json" if api else "text/html",400)
    return Handler


def refresh(path, boards):
    failed = 0
    for board in dict.fromkeys(boards):
        try:
            data = catalog.get_board(board)
            catalog.replace_board(path,board,data)
            print(f"{board}: {len(data)} German-location listings",flush=True)
        except (OSError,ValueError,TypeError,KeyError,AttributeError) as err:
            failed += 1
            print(f"{board}: refresh failed, previous listings kept ({err})",flush=True)
    return 2 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,default=catalog.DB)
    sub = parser.add_subparsers(dest="cmd",required=True)
    sync = sub.add_parser("sync",help="Refresh public Greenhouse boards to SQLite.")
    sync.add_argument("--board",action="append",choices=catalog.BOARDS)
    sync.add_argument("--every",type=int,metavar="MINUTES",help="Repeat until stopped, at least 30 minutes apart.")
    imp = sub.add_parser("import",help="Import source-linked listings from a CSV.")
    imp.add_argument("csv",type=Path)
    serve = sub.add_parser("serve",help="Start local browser app.")
    serve.add_argument("--port",type=int,default=8000)
    serve.add_argument("--model",default=os.getenv("CAREER_RANK_EMBEDDING","minishlab/potion-base-8M"))
    serve.add_argument("--ollama-model",default=os.getenv("CAREER_RANK_OLLAMA_MODEL"))
    serve.add_argument("--hnsw",action="store_true",help="Approximate unfiltered retrieval. Hard filters use exact subset ranking.")
    serve.add_argument("--min-similarity",type=float,default=.30)
    a = parser.parse_args()
    if a.cmd=="sync":
        if a.every is not None and not 30 <= a.every <= 1440:
            parser.error("--every must be between 30 and 1440 minutes.")
        boards = a.board or catalog.BOARDS
        if a.every is None:
            return refresh(a.db,boards)
        try:
            while True:
                refresh(a.db,boards)
                time.sleep(a.every*60)
        except KeyboardInterrupt:
            return 0
    if a.cmd=="import":
        print(f"Imported {catalog.import_csv(a.db,a.csv)} source-linked listings.")
        return 0
    if not 0 <= a.min_similarity <= 1:
        parser.error("--min-similarity must be between 0 and 1.")
    from .vector import Embedder
    app = Product(a.db,Embedder(a.model),a.hnsw,a.min_similarity,a.ollama_model)
    app.state()
    with ThreadingHTTPServer(("127.0.0.1",a.port),handler(app)) as server:
        print(f"Career Rank: http://127.0.0.1:{server.server_port}",flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__=="__main__":
    raise SystemExit(main())
