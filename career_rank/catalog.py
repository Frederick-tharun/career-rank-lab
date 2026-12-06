"""Persist current official listings and refresh one board atomically."""
from contextlib import contextmanager
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
import csv
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .search import Job

DB = Path(".career-rank/index.sqlite")
API = "https://boards-api.greenhouse.io/v1/boards/"
BOARDS = {"wooga": "Wooga", "celonis": "Celonis", "hellofresh": "HelloFresh",
          "autoscout24": "AutoScout24"}
DE_CITIES = "Berlin Munich München Hamburg Cologne Köln Erlangen Frankfurt Nuremberg Nürnberg Düsseldorf Stuttgart Dresden Leipzig Heidelberg Garching Bonn Potsdam".split()


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        self.hidden += int(tag in {"script", "style"})

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        elif tag in {"p", "li", "div", "h2", "h3", "br"} and not self.hidden:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean(text):
    p = PlainText()
    p.feed(unescape(str(text or "")))
    return re.sub(r"\s+", " ", " ".join(p.parts)).strip()


def source_url(value):
    u = urlparse(value)
    if (u.scheme == "https" and u.hostname and not u.username and not u.password
            and not any(ch in value for ch in "\\\n\r\t")):
        return value
    raise ValueError("A valid HTTPS listing URL is required")


def connect(path=DB):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript("""
      CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, city TEXT NOT NULL,
        work_mode TEXT NOT NULL, language TEXT NOT NULL, level TEXT NOT NULL,
        description TEXT NOT NULL, company TEXT NOT NULL, source TEXT NOT NULL,
        board TEXT NOT NULL, source_updated TEXT, observed TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS jobs_board ON jobs(board);
      CREATE TABLE IF NOT EXISTS feeds (board TEXT PRIMARY KEY, refreshed TEXT, count INTEGER);
      CREATE TABLE IF NOT EXISTS embeddings (
        model TEXT NOT NULL, fingerprint TEXT NOT NULL, vector BLOB NOT NULL,
        PRIMARY KEY(model,fingerprint)
      );
      CREATE TABLE IF NOT EXISTS saved (job_id TEXT PRIMARY KEY, saved_at TEXT NOT NULL);
    """)
    return conn


@contextmanager
def db(path=DB):
    conn = connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def decode_board(payload, board):
    # Greenhouse lists the full board, not a cursor page. Refuse partial/malformed snapshots.
    listings = payload.get("jobs")
    total = payload.get("meta", {}).get("total")
    if not isinstance(listings, list) or type(total) is not int or len(listings) != total:
        raise ValueError("Incomplete board response; stored jobs were not changed")
    result = []
    seen = set()
    for raw in listings:
        if not isinstance(raw, dict) or type(raw.get("id")) is not int or raw["id"] in seen:
            raise ValueError("Invalid or duplicate posting ID")
        seen.add(raw["id"])
        loc = clean((raw.get("location") or {}).get("name"))
        if not (re.search(r"\b(germany|deutschland|remote de)\b", loc, re.I)
                or any(re.search(r"\b" + re.escape(city) + r"\b", loc, re.I) for city in DE_CITIES)):
            continue
        title = clean(raw.get("title"))
        description = clean(raw.get("content"))[:18000]
        if not title or not description:
            raise ValueError("A German listing is missing its title or description")
        location_lower = loc.casefold()
        mode = next((mode for mode in ("hybrid","remote","onsite")
                     if mode in location_lower.replace("on-site","onsite")), "Not specified")
        t = title.casefold()
        level = next((out for key, out in (("intern", "Internship"), ("working student", "Working student"),
                     ("senior", "Senior"), ("junior", "Junior"), ("graduate", "Graduate"),
                     ("associate", "Associate"), ("lead", "Lead")) if re.search(r"\b"+key+r"\b",t)), "Not specified")
        # Language of the feed text is not the candidate language requirement.
        result.append((f"gh-{board}-{raw['id']}", title, loc, mode, "Not specified", level,
                       description, BOARDS[board], source_url(raw["absolute_url"]), board,
                       str(raw.get("updated_at", ""))))
    return result


def get_board(board):
    if board not in BOARDS:
        raise ValueError("Board is not configured")
    request = Request(API + board + "/jobs?content=true", headers={"User-Agent": "CareerRankLab/2.0"})
    with urlopen(request, timeout=16) as response:
        if not response.geturl().startswith(API):
            raise ValueError("Unexpected job-board redirect")
        raw = response.read(24_000_001)
    if len(raw) > 24_000_000:
        raise ValueError("Job board response was too large")
    return decode_board(json.loads(raw), board)


def replace_board(path, board, rows):
    stamp = now()
    with db(path) as conn:
        conn.execute("DELETE FROM jobs WHERE board=?", (board,))
        conn.executemany("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [(*row, stamp) for row in rows])
        conn.execute("INSERT OR REPLACE INTO feeds VALUES (?,?,?)", (board, stamp, len(rows)))


def import_csv(path, file):
    """Import a user-controlled snapshot from sources they may process."""
    with open(file, newline="", encoding="utf-8-sig") as src:
        rows = list(csv.DictReader(src))
    fields = (*Job.__annotations__, "source")
    if not rows or any(not all((r.get(k) or "").strip() for k in fields) for r in rows):
        raise ValueError("Expected complete listing rows with HTTPS source URLs")
    seen, result = set(), []
    for r in rows:
        key = r["id"].strip()
        if key in seen:
            raise ValueError("Duplicate CSV listing ID")
        seen.add(key)
        result.append(("csv-"+key, *(r[k].strip() for k in Job.__annotations__ if k != "id"),
                       r.get("company") or "Source listing", source_url(r["source"].strip()), "csv", ""))
    replace_board(path, "csv", result)
    return len(result)


def read(path):
    with db(path) as conn:
        rows = conn.execute("SELECT id,title,city,work_mode,language,level,description,company,source,board,source_updated,observed FROM jobs ORDER BY id").fetchall()
        feeds = conn.execute("SELECT board,refreshed,count FROM feeds ORDER BY board").fetchall()
        saved = dict(conn.execute("SELECT job_id,saved_at FROM saved"))
    jobs = [Job(*r[:7]) for r in rows]
    provenance = {r[0]: dict(zip(("company","source","board","source_updated","observed"),r[7:])) for r in rows}
    return jobs, provenance, feeds, saved


def save(path, job_id, wanted):
    with db(path) as conn:
        if wanted:
            if not conn.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone():
                raise ValueError("This listing is not available in the current index.")
            conn.execute("INSERT OR IGNORE INTO saved VALUES (?,?)", (job_id, now()))
        else:
            conn.execute("DELETE FROM saved WHERE job_id=?", (job_id,))
