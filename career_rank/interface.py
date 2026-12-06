"""Server-rendered Career Rank Lab workspace; no external frontend services."""
from collections import defaultdict
from dataclasses import asdict
from html import escape as e
from itertools import islice, zip_longest
from pathlib import Path

from . import catalog

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/assets/workspace.css": (STATIC / "workspace.css", "text/css"),
    "/assets/workspace.js": (STATIC / "workspace.js", "text/javascript"),
}
METHODS = [
    ("hybrid", "Hybrid", "Combines wording and meaning."),
    ("vector", "Embedding", "Finds similar concepts, even with different wording."),
    ("keyword", "Keyword", "Prioritizes shared words and phrases."),
]
BOOKMARK = '''<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M6 4h12v17l-6-4-6 4z"/></svg>'''
MARK = '''<svg viewBox="0 0 32 32" fill="none" stroke="currentColor" stroke-width="2.3" aria-hidden="true"><circle cx="13" cy="13" r="7"/><path d="m18 18 7 7M10 15l3-4 3 2"/></svg>'''
ARROW = '<svg viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M4 12 12 4M6 4h6v6"/></svg>'


def _count(number, singular, plural=None):
    return f"{number:,} {singular if number == 1 else plural or singular + 's'}"


def _select(name, label, options, value=""):
    opts = "".join(
        f'<option value="{e(key)}"{" selected" if key == value else ""}>{e(caption)}</option>'
        for key, caption in options
    )
    return f'<label class="field">{e(label)}<select name="{name}">{opts}</select></label>'


def _save_form(csrf, key, saved):
    return f'''<form class="save-form" method="post" action="/save">
<input type="hidden" name="csrf" value="{e(csrf)}"><input type="hidden" name="job" value="{e(key)}">
<input type="hidden" name="wanted" value="{0 if saved else 1}">
<button class="save-button" type="submit" aria-pressed="{"true" if saved else "false"}">
{BOOKMARK}<span>{"Saved" if saved else "Save job"}</span></button></form>'''


def _job_card(row, app, saved):
    j = row["job"]
    metadata = [j["city"], *(j[k] for k in ("work_mode", "level") if j[k] != "Not specified")]
    chips = "".join(f'<li>{e(value)}</li>' for value in metadata if value)
    description = j["description"]
    excerpt = description[:260].rsplit(" ", 1)[0] + "…" if len(description) > 260 else description
    date = j["observed"][:10]
    origin = "Imported" if j["board"] == "csv" else "Feed refreshed"
    evidence = ""
    if "terms" in row:
        terms = "".join(f'<li>{e(term)}</li>' for term in row["terms"])
        terms = f'<ul class="tags">{terms}</ul>' if terms else "<p>No shared keywords returned for this result.</p>"
        evidence = f'''<details class="evidence"><summary>Search evidence</summary>
{terms}<p>Relevance is not a hiring eligibility score.</p></details>'''
    return f'''<article class="job">
<div class="job-top"><span class="company-mark" aria-hidden="true">{e(j["company"][:2].upper())}</span>
<div><p class="company">{e(j["company"])}</p><h3>{e(j["title"])}</h3></div></div>
<ul class="tags">{chips}</ul><p class="excerpt">{e(excerpt)}</p>{evidence}
<div class="job-actions"><a class="posting" rel="noopener noreferrer" href="{e(j["source"])}">View original posting {ARROW}</a>
{_save_form(app.csrf, j["id"], j["id"] in saved)}</div>
<p class="stamp">{origin} <time datetime="{e(date)}">{e(date)}</time></p></article>'''


def _search_form(app, data, jobs):
    filters = "".join(
        _select(key, label, [("", "Any")] + [(x, x) for x in sorted({getattr(j, key) for j in jobs}, key=str.casefold)],
                data.get(key, ""))
        for key, label in (("city", "Location"), ("work_mode", "Work mode"), ("level", "Seniority"))
    )
    mode = _select("mode", "Search by", [("query", "Role or skills"), ("resume", "Résumé text")], data.get("mode", "query"))
    method = data.get("method", "hybrid")
    methods = "".join(f'''<label class="method"><input type="radio" name="method" value="{key}"
{"checked" if method == key else ""}><span><strong>{title}</strong><small>{hint}</small></span></label>'''
                      for key, title, hint in METHODS)
    local_ai = (f'''<label class="check"><input type="checkbox" name="understand" value="yes"
{"checked" if data.get("understand") else ""}> Extract roles and skills with Ollama</label>''' if app.ollama else "")
    return f'''<aside class="search-panel" aria-label="Search settings"><form action="/search" method="post" id="search-form">
<input type="hidden" name="csrf" value="{e(app.csrf)}"><h2>Find a role</h2>{mode}
<label class="field" for="query"><span id="query-label">What are you looking for?</span></label>
<textarea name="query" id="query" rows="4" maxlength="6000" required aria-describedby="privacy"
placeholder="e.g. Python, RAG and search relevance evaluation">{e(data.get("query", ""))}</textarea>
<p class="privacy" id="privacy">Search text stays on this computer and isn’t saved. Remove contact details from résumés.</p>
<button class="primary" type="submit">Find jobs <span aria-hidden="true">→</span></button>
<fieldset class="methods"><legend>Ranking method</legend>{methods}</fieldset>
<details class="filters"{" open" if any(data.get(k) for k in ("city","work_mode","level")) else ""}>
<summary>Filters</summary><div>{filters}</div></details>{local_ai}</form></aside>'''


def render(app, data=None, rows=None, notes=None, warning="", saved_only=False):
    data = data or {}
    _, jobs, sources, feeds = app.state()
    with catalog.db(app.path) as conn:
        saved = dict(conn.execute("SELECT job_id,saved_at FROM saved"))
    active = [f for f in feeds if f[0] != "csv"]
    refreshed = max((stamp[:10] for _, stamp, _ in active), default="")
    feed_rows = "".join(f'<li><span>{e(catalog.BOARDS.get(b,b))}</span><strong>{n:,}</strong></li>' for b, _, n in active)
    freshness = f'<p>Latest feed refresh: <time datetime="{e(refreshed)}">{e(refreshed)}</time></p>' if refreshed else ""
    feed_details = f'<details class="sources"><summary>Employer feeds</summary><ul>{feed_rows}</ul>{freshness}</details>' if active else ""
    alert = f'<p class="notice" role="status">{e(warning)}</p>' if warning else ""
    grounded = ('<p class="notice">Extracted phrases: ' + e(", ".join(sum(notes.values(), [])) or "none") + "</p>") if notes else ""
    searching = rows is not None
    if saved_only:
        title, lead, heading = "Your shortlist", "Keep track of jobs you want to come back to.", "Saved jobs"
        rows = [{"job": {**asdict(j), **sources[j.id]}} for j in jobs if j.id in saved]
        summary = _count(len(saved), "saved job")
        empty = 'Save a role from <a href="/">Discover</a> and it will appear here.'
    elif searching:
        title, lead, heading = "Find your next role", "Search real listings by role, skills, or résumé.", "Matching jobs"
        summary = _count(len(rows), "result") + " shown · " + next((label for key,label,_ in METHODS if data.get("method","hybrid") == key), "Hybrid")
        empty = "Try a broader search, another ranking method, or fewer filters."
    else:
        title, lead, heading = "Find your next role", "Search real listings by role, skills, or résumé.", "Browse jobs"
        ordered = sorted(jobs, key=lambda j: (sources[j.id]["observed"], j.id), reverse=True)
        by_company = defaultdict(list)
        for job in ordered:
            by_company[sources[job.id]["company"]].append(job)
        sample = islice((job for group in zip_longest(*by_company.values()) for job in group if job is not None), 8)
        rows = [{"job": {**asdict(j), **sources[j.id]}} for j in sample]
        summary = f"Showing {len(rows)} of {len(jobs):,} indexed listings" if jobs else "No listings indexed"
        empty = "The catalogue is empty. Follow the sync instructions in the project README to load employer listings."
    cards = [_job_card(row, app, saved) for row in rows]
    if saved_only:
        for key in sorted(set(saved) - {j.id for j in jobs}):
            cards.append(f'''<article class="job"><h3>Listing no longer in feed</h3>
<p>It’s still saved locally, but its source is no longer in the current catalogue.</p>
{_save_form(app.csrf, key, True)}</article>''')
    card_markup = "".join(cards) or f'<div class="empty"><h3>{"No saved jobs yet" if saved_only else "No listings to show"}</h3><p>{empty}</p></div>'
    panel = "" if saved_only else _search_form(app, data, jobs)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{'Saved jobs' if saved_only else 'Discover jobs'} | Career Rank Lab</title>
<link rel="stylesheet" href="/assets/workspace.css"><script defer src="/assets/workspace.js"></script></head>
<body data-view="{'saved' if saved_only else 'discover'}" data-searched="{'true' if searching else 'false'}">
<a class="skip" href="#main">Skip to content</a><header class="topbar"><div class="wrap top-inner">
<a class="brand" href="/">{MARK}<span>Career Rank <strong>Lab</strong></span></a>
<nav aria-label="Main"><a href="/" {'' if saved_only else 'aria-current="page"'}>Discover</a>
<a href="/saved" {'aria-current="page"' if saved_only else ''}>{BOOKMARK}Saved <span id="saved-count">{len(saved)}</span></a></nav>
</div></header>
<main id="main" class="wrap"><section class="hero"><div>
<p class="eyebrow"><span aria-hidden="true"></span> LOCAL JOB SEARCH</p><h1>{title}</h1><p class="lead">{lead}</p></div>
<div class="hero-stat"><strong>{len(jobs):,}</strong><span>indexed listings</span></div></section>
<div class="workspace{' single' if saved_only else ''}">{panel}<section class="results" aria-labelledby="results-title">
<header class="results-head"><div><h2 id="results-title" tabindex="-1">{heading}</h2><p>{summary}</p></div>{feed_details}</header>
<p id="save-status" class="notice" role="status" hidden></p>{alert}{grounded}<div id="job-list">{card_markup}</div>
<template id="empty-shortlist"><div class="empty"><h3>No saved jobs yet</h3><p>Save a role from <a href="/">Discover</a> and it will appear here.</p></div></template>
</section></div></main><footer class="wrap footer">Career Rank Lab · Check availability and apply at the original posting.</footer></body></html>'''
