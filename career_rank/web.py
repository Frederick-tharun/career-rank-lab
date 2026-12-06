"""Local search UI and JSON endpoint. No uploads, telemetry, or external calls."""
import argparse
from dataclasses import asdict
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs

from .search import FIELDS, METHODS, ROOT, SearchIndex, load_jobs

CSS = '''*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui;color:#16293b;background:#eef2f5}
main,header div{max-width:1080px;margin:auto;padding:20px}header{background:#11324a;color:white}
h1{font-size:clamp(2rem,4vw,3rem);margin:.1em 0}h2,h3{line-height:1.2}
form,article{background:white;border:1px solid #ccd9e2;border-radius:12px;padding:18px;margin:12px 0}
fieldset{display:flex;flex-wrap:wrap;gap:12px;border:0;padding:0;margin:12px 0}label{display:grid;gap:4px;font-weight:600}
textarea,input,button,select{font:inherit;padding:8px;border:1px solid #7591a5;border-radius:6px}
textarea{width:100%;resize:vertical}button{background:#005e63;color:white;cursor:pointer}
.columns{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:16px}
small,.evidence{color:#355265}details{margin:.5em 0}p{margin:.55em 0}'''
LABELS = {"keyword": "Keyword (BM25)", "concept": "Concept expansion", "hybrid": "Hybrid (rank fusion)"}


def perform(index, data, compare=False):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    if set(data) - {"query", "method", "k", *FIELDS}:
        raise ValueError("Unknown request field")
    query = data.get("query", "")
    method = data.get("method", "hybrid")
    k = data.get("k", 5)
    filters = {field: data.get(field, "") for field in FIELDS}
    if not isinstance(query, str) or not query.strip() or len(query) > 1600:
        raise ValueError("Enter a query of 1–1,600 characters")
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("Unknown search method")
    if type(k) is not int or not 1 <= k <= 20:
        raise ValueError("k must be an integer from 1 to 20")
    if any(not isinstance(value, str) or len(value) > 80 for value in filters.values()):
        raise ValueError("Filters must be strings of up to 80 characters")
    modes = METHODS if compare else (method,)
    return {m: index.search(query, m, k, **filters) for m in modes}


def page(index, data=None, result=None, error=""):
    data = data or {}
    fields = ""
    for field in FIELDS:
        options = sorted({getattr(j, field) for j in index.jobs}, key=str.casefold)
        options_html = '<option value="">Any</option>'
        for v in options:
            selected = " selected" if v == data.get(field) else ""
            options_html += f'<option{selected} value="{escape(v)}">{escape(v)}</option>'
        fields += f'<label>{field.replace("_", " ").title()}<select name="{field}">{options_html}</select></label>'
    panels = ""
    for mode, hits in (result or {}).items():
        cards = ""
        for rank, hit in enumerate(hits, 1):
            j = hit.job
            why = escape(", ".join(hit.terms) or "None")
            expanded = escape(", ".join(hit.concepts) or "None")
            cards += (f"<article><small>#{rank} · {escape(j.city)} · {escape(j.work_mode)} · "
                      f"{escape(j.language)} · {escape(j.level)}</small><h3>{escape(j.title)}</h3>"
                      f"<p>{escape(j.description)}</p><details><summary>Why this ranked here</summary>"
                      f'<p class="evidence">Keyword overlap: {why}<br>Concept overlap: {expanded}</p></details></article>')
        panels += f"<section><h2>{LABELS[mode]}</h2>{cards or '<p>No matching evidence in this catalogue.</p>'}</section>"
    warning = f'<p role="alert">{escape(error)}</p>' if error else ""
    return f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Career Rank Lab</title>
<style>{CSS}</style><header><div><small>SEARCH &amp; MATCHING · LOCAL PORTFOLIO DEMO</small>
<h1>Career Rank Lab</h1><p>Compare the same search across three ranking recipes.</p></div></header>
<main><p>Catalogue: {len(index.jobs)} records. The bundled records are examples, not current vacancies.
Queries are processed locally and are not saved. Use a short skills summary instead of personal CV details.</p>
<form action="/search" method="post"><label>Job query or skills summary
<textarea name="query" rows="3" maxlength="1600" required placeholder="Try: I want to put models into production and watch their response times">{escape(data.get("query",""))}</textarea></label>
<fieldset>{fields}</fieldset><button type="submit">Compare rankings</button></form>{warning}
<div class="columns">{panels}</div></main></html>'''


def make_handler(index):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def send(self, body, mime, status=200):
            body = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(page(index), "text/html")
            elif self.path == "/healthz":
                self.send('{"status":"ok"}', "application/json")
            else:
                self.send('{"error":"Not found"}', "application/json", 404)

        def do_POST(self):
            is_api = self.path == "/api/search"
            if self.path not in ("/search", "/api/search"):
                return self.send('{"error":"Not found"}', "application/json", 404)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 16_384:
                    return self.send('{"error":"Invalid request size"}', "application/json", 413)
                raw = self.rfile.read(n).decode("utf-8")
                if is_api:
                    data = json.loads(raw)
                    found = perform(index, data)[data.get("method", "hybrid")]
                    return self.send(json.dumps({"results": [asdict(h) for h in found]}), "application/json")
                data = {k: v[0] for k, v in parse_qs(raw, keep_blank_values=True, max_num_fields=12).items()}
                self.send(page(index, data, perform(index, data, compare=True)), "text/html")
            except (ValueError, UnicodeError) as exc:
                if is_api:
                    self.send(json.dumps({"error": str(exc)}), "application/json", 400)
                else:
                    self.send(page(index, error=str(exc)), "text/html", 400)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--csv", default=ROOT / "data/jobs.csv")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(SearchIndex(load_jobs(args.csv)))) as server:
        print(f"Career Rank Lab: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
