"""Server-rendered HTML for the clinician review screen (no front-end build step)."""

from __future__ import annotations

from html import escape
from typing import Any

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CareGuide Review</title>
<style>
 body{{font-family:system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1d2433}}
 header{{background:#1f3864;color:#fff;padding:14px 20px}} header a{{color:#cfe0ff;margin-right:14px}}
 main{{max-width:960px;margin:0 auto;padding:16px}}
 .card{{background:#fff;border:1px solid #dde2ea;border-radius:8px;padding:14px 16px;margin:12px 0}}
 .q{{font-weight:600}} .a{{white-space:pre-wrap;margin:8px 0}}
 .tag{{display:inline-block;font-size:12px;padding:2px 8px;border-radius:10px;background:#eef1f6;margin-right:6px}}
 .flag{{background:#fde8e8;color:#9b1c1c}} .ok{{background:#e6f6ec;color:#17643a}}
 textarea{{width:100%;min-height:48px;box-sizing:border-box}} button{{margin:6px 6px 0 0;padding:6px 12px}}
 small{{color:#5b6472}}
</style></head><body>
<header><strong>CareGuide clinician review</strong> &nbsp; {nav}</header>
<main>{body}</main></body></html>"""


def render_list(items: list[dict[str, Any]], stats: dict[str, int], status: str | None) -> str:
    nav = " ".join(
        f'<a href="/review?status={s}">{s} ({stats.get(s, 0)})</a>'
        for s in ("pending", "flagged", "approved")
    )
    if not items:
        body = f"<p>No {escape(status or '')} items.</p>"
    else:
        body = "".join(_card(i) for i in items)
    return PAGE.format(nav=nav, body=body)


def _card(i: dict[str, Any]) -> str:
    flags = "".join(f'<span class="tag flag">{escape(f)}</span>' for f in i["auto_flags"])
    status_cls = "ok" if i["status"] == "approved" else ("flag" if i["status"] == "flagged" else "")
    sources = "".join(
        f'<li>[{s["n"]}] <a href="{escape(s["url"])}" target="_blank" rel="noopener">{escape(s["title"])}</a></li>'
        for s in i["sources"]
    )
    note = escape(i.get("reviewer_note") or "")
    return f"""
<div class="card">
  <div><span class="tag {status_cls}">{escape(i["status"])}</span><span class="tag">{escape(i["outcome"])}</span>{flags}
  <small>id {escape(i["id"])}</small></div>
  <p class="q">Q: {escape(i["question"])}</p>
  <div class="a">{escape(i["answer"])}</div>
  <ol>{sources}</ol>
  <form method="post" action="/review/{escape(i["id"])}">
    <textarea name="note" placeholder="Reviewer note (what is wrong or missing?)">{note}</textarea>
    <button name="status" value="approved">Approve</button>
    <button name="status" value="flagged">Flag</button>
  </form>
</div>"""
