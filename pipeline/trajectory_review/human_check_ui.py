"""Local UI for the blinded human check of the LLM trace review.

Serves the traces of ``human_check_traces.md`` one at a time in a browser and
writes each answer straight into ``human_check_answers.csv``. Standard library
only, binds to 127.0.0.1. The key file with the LLM labels is read only after
all traces are answered and you press "Abgleich mit LLM". From then on the
answers are locked, so every human label stays a blind one. The comparison is
shown in the browser and saved as ``human_check_comparison.csv`` and
``human_check_comparison.md`` next to the answers.

Per trace, once all three questions are answered, "Ergebnis zeigen" reveals
only whether the episode was solved. From then on the three answers of that
trace are fixed (``human_check_revealed.json``), so every bucket label is still
given blind to the outcome, like the LLM's.

Run from ``pipeline/``::

    python -m trajectory_review.human_check_ui \
        --dir runs/llm-review-20261207/human-check

then open the printed address. Answers are saved on every click.
"""

from __future__ import annotations

import argparse
import ast
import csv
import difflib
import html
import itertools
import json
import os
import re
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

FIELDS = ["id", "premature", "unstable", "paralysis", "note"]
BUCKETS = ["premature", "unstable", "paralysis"]
KEY_NAMES = {
    "premature": "premature_disengagement",
    "unstable": "unstable_actions",
    "paralysis": "analysis_paralysis",
}
KEY_FILE = "human_check_key_DO_NOT_OPEN_FIRST.json"
COMPARE_CSV = "human_check_comparison.csv"
COMPARE_MD = "human_check_comparison.md"
REVEALED = "human_check_revealed.json"
_LOCK = threading.Lock()


def parse_traces(text: str) -> list[dict[str, Any]]:
    """Split the traces file into traces, each a list of typed blocks."""
    parts = re.split(r"^## TRACE (\S+)\s*$", text, flags=re.M)
    traces = []
    for tid, body in zip(parts[1::2], parts[2::2], strict=True):
        blocks: list[dict[str, str]] = []
        cur: dict[str, str] | None = None
        for line in body.split("\n"):
            m = re.match(r"^\[(reasoning|content)\]$", line)
            head = None
            if line.startswith("INITIAL OBSERVATION"):
                head = ("observation", "")
            elif line.startswith("--- turn "):
                head = ("turn", line.strip("- ").strip())
            elif m:
                head = (m.group(1), "")
            elif re.match(r"^\[call \d+\.\d+\]", line):
                head = ("call", line)
            elif re.match(r"^\[result \d+\.\d+\]", line):
                head = ("result", line)
            elif re.match(r"^\[note\]", line):
                head = ("note", line)
            elif line.startswith("ENDING:"):
                head = ("ending", line)
            if head:
                cur = {"kind": head[0], "text": head[1]}
                blocks.append(cur)
            elif cur is not None:
                cur["text"] += ("\n" if cur["text"] else "") + line
        for b in blocks:
            b["text"] = b["text"].rstrip()
        annotate_effects(blocks)
        traces.append({"id": tid, "blocks": blocks, "summary": summarize(blocks)})
    return traces


_PAGE_MARKS = ("Page now:", "Page:")


def _page_of(text: str) -> str | None:
    """The page HTML a block shows, or None if it shows none or an identical one."""
    for mark in _PAGE_MARKS:
        k = text.find(mark)
        if k >= 0:
            page = text[k + len(mark) :].strip()
            return None if page.startswith("[identical") else page
    return None


def _field_value(page: str, bid: str) -> str | None:
    m = re.search(rf'bid="{re.escape(bid)}"[^>]*?value="([^"]*)"', page)
    return None if m is None else html.unescape(m.group(1))


def _short(s: str, n: int = 80) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def summarize(blocks: list[dict[str, str]]) -> str:
    """One line of counts taken from the trace text only (no outcome)."""
    calls = [
        b["text"].split("\n")[0].split("] ", 1)[-1]
        for b in blocks
        if b["kind"] == "call"
    ]
    results = [b for b in blocks if b["kind"] == "result"]
    failed = sum("Action error" in b["text"] for b in results)
    unchanged = sum(
        "Action error" not in b["text"] and "UNVERAENDERT" in b.get("effect", "")
        for b in results
    )
    repeats = sum(a == b for a, b in itertools.pairwise(calls))
    turns = sum(b["kind"] == "turn" for b in blocks)
    ending = next((b["text"] for b in blocks if b["kind"] == "ending"), "")
    end = (
        "Umgebung beendet"
        if "environment ended" in ending
        else "Token-Budget erreicht"
        if "token budget" in ending
        else "ohne Tool-Call beendet"
        if "without a tool call" in ending
        else "?"
    )
    return (
        f"{turns} Turns, {len(calls)} Aktionen, davon {failed} fehlgeschlagen, "
        f"{unchanged} ohne Fehler aber ohne Seitenaenderung, {repeats} direkt "
        f"wiederholt. Ende: {end}."
    )


def annotate_effects(blocks: list[dict[str, str]]) -> None:
    """Add a plain-language "effect" line to each result block.

    Derived only from the trace text itself (the call, the error text and the
    page before and after), so it adds no information the trace does not
    already hold. It does not show the episode outcome.
    """
    last_page = ""
    call: dict[str, Any] = {}
    for b in blocks:
        if b["kind"] == "observation":
            last_page = _page_of(b["text"]) or last_page
        elif b["kind"] == "call":
            m = re.match(
                r"^\[call \d+\.\d+\] (\w+)\((.*)\)\s*$", b["text"].split("\n")[0]
            )
            call = {}
            if m:
                call = {"name": m.group(1)}
                try:
                    args = ast.literal_eval(m.group(2) or "{}")
                    if isinstance(args, dict):
                        call["args"] = args
                except (ValueError, SyntaxError):
                    pass
        elif b["kind"] == "result":
            new_page = _page_of(b["text"])
            name = call.get("name", "?")
            args = call.get("args", {})
            bid = str(args.get("bid", ""))
            parts = []
            if "Action error" in b["text"]:
                parts.append(
                    "Aktion FEHLGESCHLAGEN (die Umgebung meldet einen Fehler)."
                )
            else:
                parts.append("Aktion ohne Fehler ausgefuehrt.")
            changed = new_page is not None and new_page != last_page
            page = new_page if new_page is not None else last_page
            if changed:
                old_l = last_page.splitlines()
                new_l = new_page.splitlines() if new_page else []
                diff = [
                    d
                    for d in difflib.unified_diff(old_l, new_l, lineterm="", n=0)
                    if d[:1] in "+-" and not d.startswith(("+++", "---"))
                ]
                parts.append(f"Seite GEAENDERT ({len(diff)} Zeilen anders).")
            else:
                parts.append("Seite UNVERAENDERT.")
            if name == "fill" and bid and "Action error" not in b["text"]:
                val = _field_value(page, bid)
                typed = str(args.get("text", ""))
                before = _field_value(last_page, bid)
                if val is not None:
                    parts.append(f'Feld {bid} enthaelt jetzt: "{_short(val)}".')
                    if val == typed and before == typed:
                        parts.append(
                            "Das Feld hatte diesen Text schon vorher, deshalb "
                            "aendert sich die Seite nicht."
                        )
            elif name == "click" and not changed and "Action error" not in b["text"]:
                parts.append("Der Klick hatte keinen sichtbaren Effekt auf der Seite.")
            b["effect"] = " ".join(parts)
            if new_page is not None:
                last_page = new_page
        elif b["kind"] == "ending" and "environment ended" in b["text"]:
            results = [r for r in blocks if r["kind"] == "result"]
            if results:
                results[-1]["effect"] = (
                    results[-1]["effect"].replace(
                        " Der Klick hatte keinen sichtbaren Effekt auf der Seite.", ""
                    )
                    + " Danach hat die Umgebung die Episode beendet (siehe unten)."
                )
            b["effect"] = (
                "Die Umgebung hat die Episode nach der letzten Aktion beendet. "
                "In MiniWoB passiert das, sobald die Aufgabe abgeschickt bzw. "
                "abgeschlossen wurde, egal ob richtig oder falsch. Darum zeigt "
                "die Seite danach oft keine Aenderung mehr. Ob die Episode "
                "geloest wurde, bleibt verborgen (auch das LLM sah es nicht)."
            )


def read_answers(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {r["id"]: {k: r.get(k) or "" for k in FIELDS} for r in csv.DictReader(f)}


def write_answers(
    path: Path, answers: dict[str, dict[str, str]], order: list[str]
) -> None:
    # Write to a temp file and rename, so a crash never leaves a half-written CSV.
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".csv.tmp")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for tid in order:
            w.writerow(answers.get(tid, {"id": tid}))
    os.replace(tmp, path)


def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters. None when chance agreement is 1."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def compare(
    order: list[str], answers: dict[str, dict[str, str]], key: dict[str, Any]
) -> dict[str, Any]:
    """Human answers against the final Fable census labels of the key."""
    raters = {"fable": {t: key[t]["fable"] for t in order}}
    human = {t: {b: answers[t][b] == "y" for b in BUCKETS} for t in order}
    summary = []
    for model, labels in raters.items():
        for b in BUCKETS:
            h = [human[t][b] for t in order]
            m = [bool(labels[t][KEY_NAMES[b]]) for t in order]
            k = cohen_kappa(h, m)
            summary.append(
                {
                    "model": model,
                    "bucket": b,
                    "agree": sum(x == y for x, y in zip(h, m, strict=True)),
                    "n": len(order),
                    "human_yes": sum(h),
                    "model_yes": sum(m),
                    "kappa": None if k is None else round(k, 2),
                }
            )
    rows = []
    for t in order:
        f = raters["fable"][t]
        rows.append(
            {
                "id": t,
                "human": {b: answers[t][b] for b in BUCKETS},
                "fable": {b: "y" if f[KEY_NAMES[b]] else "n" for b in BUCKETS},
                "fable_reason": f.get("reason", ""),
                "note": answers[t].get("note", ""),
            }
        )
    return {"summary": summary, "rows": rows}


def write_comparison(d: Path, result: dict[str, Any]) -> None:
    with (d / COMPARE_CSV).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "bucket", "human", "fable", "fable_reason"])
        for r in result["rows"]:
            for b in BUCKETS:
                w.writerow(
                    [
                        r["id"],
                        b,
                        r["human"][b],
                        r["fable"][b],
                        r["fable_reason"],
                    ]
                )
    lines = [
        "# Human check against the LLM labels",
        "",
        "| model | bucket | agreement | human yes | model yes | kappa |",
        "|---|---|---|---|---|---|",
    ]
    for s in result["summary"]:
        kappa = "n/a" if s["kappa"] is None else f"{s['kappa']:.2f}"
        lines.append(
            f"| {s['model']} | {s['bucket']} | {s['agree']}/{s['n']} | "
            f"{s['human_yes']} | {s['model_yes']} | {kappa} |"
        )
    lines += ["", "## Disagreements with Fable", ""]
    for r in result["rows"]:
        diff = [b for b in BUCKETS if r["human"][b] != r["fable"][b]]
        if diff:
            parts = ", ".join(
                f"{b} human {r['human'][b]} / Fable {r['fable'][b]}" for b in diff
            )
            lines.append(f"- {r['id']}: {parts}. Fable: {r['fable_reason']}")
    (d / COMPARE_MD).write_text("\n".join(lines) + "\n")


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Human check</title>
<style>
body{font:14px/1.45 -apple-system,system-ui,sans-serif;margin:0;display:flex;height:100vh}
#nav{width:150px;overflow:auto;border-right:1px solid #ccc;padding:6px}
#nav a{display:block;padding:3px 6px;color:#000;text-decoration:none;border-radius:3px}
#nav a.done{color:#888}#nav a.done::after{content:" \\2713";color:#2a7}
#nav a.cur{background:#dde}
#main{flex:1;overflow:auto;padding:10px 18px}
#panel{width:330px;overflow:auto;border-left:1px solid #ccc;padding:10px}
.b{margin:6px 0;padding:6px 8px;border-radius:4px;white-space:pre-wrap;word-break:break-word}
.observation{background:#f4f4f4}.turn{font-weight:bold;margin-top:14px;border-bottom:1px solid #999}
.reasoning{background:#fff8e1}.content{background:#e8f5e9}
.call{background:#e3f2fd;font-family:monospace}
.result{background:#fafafa;font-family:monospace;font-size:12px}
.result.err{background:#ffebee}.note,.ending{background:#eee;font-weight:bold}
.eff{font-family:-apple-system,system-ui,sans-serif;font-size:12px;font-weight:normal;background:#fff3c4;border-left:3px solid #c90;padding:3px 6px;margin-top:4px;white-space:normal}
details summary{cursor:pointer;color:#555}
.q{margin:10px 0}.q b{display:block}
.q button{width:60px;padding:6px;margin-right:6px;border:1px solid #888;background:#fff;cursor:pointer}
.q button.on{background:#335;color:#fff}
textarea{width:100%;height:60px}#status{color:#2a7;height:18px}
#rev{margin-top:8px}#out{margin:6px 0}.sum{background:#eef3ff;padding:6px 8px;margin:6px 0;border-radius:4px}
#cmp{margin-top:10px;padding:6px 10px;font-weight:bold}
#llm{font-size:13px;background:#eef;padding:6px;margin-top:8px;display:none}
table.c{border-collapse:collapse;margin:8px 0}table.c td,table.c th{border:1px solid #ccc;padding:3px 7px;text-align:left;vertical-align:top}
td.x{background:#ffcdd2}td.ok{background:#e8f5e9}table.c a{color:#226}
#rubric{font-size:12px;white-space:pre-wrap;color:#333;border-top:1px solid #ccc;margin-top:12px;padding-top:8px}
</style></head><body>
<div id="nav"></div><div id="main"></div>
<div id="panel"><h3 id="title"></h3>
<div class="q"><b>1 Premature disengagement</b><button data-k="premature" data-v="y">yes</button><button data-k="premature" data-v="n">no</button></div>
<div class="q"><b>2 Unstable actions</b><button data-k="unstable" data-v="y">yes</button><button data-k="unstable" data-v="n">no</button></div>
<div class="q"><b>3 Analysis paralysis</b><button data-k="paralysis" data-v="y">yes</button><button data-k="paralysis" data-v="n">no</button></div>
<b>Note (optional)</b><textarea id="note"></textarea>
<div><button id="prev">&larr; prev</button> <button id="next">next &rarr;</button> <span id="count"></span></div>
<div id="status"></div>
<button id="rev" title="erst alle 3 Fragen beantworten">Ergebnis zeigen (fixiert deine 3 Antworten)</button><div id="out"></div>
<button id="cmp" disabled>Abgleich mit LLM</button><div id="llm"></div>
<div style="font-size:12px;color:#666">Keys: 1/2/3 then y/n, j/k next/prev. Saved on every click.</div>
<div id="rubric">__RUBRIC__</div></div>
<script>
let T=[],A={},i=0,pending=null,C=null,R={};
const BK=['premature','unstable','paralysis'];
const esc=s=>s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function done(id){const a=A[id]||{};return ['premature','unstable','paralysis'].every(k=>a[k])}
function nav(){document.getElementById('nav').innerHTML=T.map((t,j)=>`<a href="#" data-j="${j}" class="${done(t.id)?'done':''} ${j==i?'cur':''}">${t.id}</a>`).join('');
 document.getElementById('count').textContent=T.filter(t=>done(t.id)).length+' / '+T.length+' done';
 const c=document.getElementById('cmp');c.disabled=!C&&!T.every(t=>done(t.id));
 c.textContent=C?'Abgleich anzeigen':'Abgleich mit LLM';
 c.title=c.disabled?'erst alle Traces beantworten':''}
function block(b){let t=esc(b.text);
 if(b.kind=='result'||b.kind=='observation'){const k=t.indexOf(b.kind=='result'?'Page now:':'Page:');
  if(k>=0&&!t.includes('[identical')){t=t.slice(0,k)+'<details><summary>page HTML</summary>'+t.slice(k)+'</details>'}}
 const err=b.kind=='result'&&b.text.includes('Action error')?' err':'';
 return `<div class="b ${b.kind}${err}">${b.kind=='reasoning'?'<i>reasoning</i>\\n':''}${b.kind=='content'?'<i>content</i>\\n':''}${t}</div>${b.effect?'<div class="eff">'+esc(b.effect)+'</div>':''}`}
function show(){const t=T[i];document.getElementById('title').textContent=t.id;
 document.getElementById('main').innerHTML='<div class="sum"><b>Uebersicht:</b> '+esc(t.summary)+'</div>'+t.blocks.map(block).join('');document.getElementById('main').scrollTop=0;
 const a=A[t.id]||{};document.querySelectorAll('.q button').forEach(b=>b.classList.toggle('on',a[b.dataset.k]==b.dataset.v));
 document.getElementById('note').value=a.note||'';nav();llmBox();outBox()}
function outBox(){const id=T[i].id,el=document.getElementById('out'),b=document.getElementById('rev');
 if(id in R){b.style.display='none';el.innerHTML='<b>Ergebnis:</b> '+(R[id]?'<span style="color:#2a7">geloest</span>':'<span style="color:#c33">nicht geloest</span>')+' (deine 3 Antworten sind fuer diese Trace jetzt fest, die Notiz bleibt editierbar)'}
 else{el.innerHTML='';b.style.display='';b.disabled=!done(id)}}
document.getElementById('rev').onclick=async()=>{const r=await fetch('/reveal',{method:'POST',body:JSON.stringify({id:T[i].id})});
 if(r.ok){R=await r.json();outBox()}else document.getElementById('status').textContent=await r.text()};
function llmBox(){const el=document.getElementById('llm');if(!C){el.style.display='none';return}
 const r=C.rows.find(r=>r.id==T[i].id);el.style.display='block';
 el.innerHTML='<b>LLM labels</b> (you / Fable)<br>'+BK.map(b=>`${b}: ${r.human[b]} / ${r.fable[b]}`).join('<br>')+
 '<br><i>Fable:</i> '+esc(r.fable_reason)}
function showCmp(){const k=v=>v==null?'n/a':v.toFixed(2);
 let h='<h2>Abgleich: du gegen die LLM-Labels</h2><p>Verglichen wird mit den finalen Labels des Fable-5.2-Zensus (effort medium). Deine Antworten sind jetzt gesperrt. Gespeichert in human_check_comparison.csv und .md.</p>';
 h+='<table class="c"><tr><th>model</th><th>bucket</th><th>agreement</th><th>you yes</th><th>model yes</th><th>kappa</th></tr>'+
  C.summary.map(s=>`<tr><td>${s.model}</td><td>${s.bucket}</td><td>${s.agree}/${s.n}</td><td>${s.human_yes}</td><td>${s.model_yes}</td><td>${k(s.kappa)}</td></tr>`).join('')+'</table>';
 h+='<h3>Pro Trace (du / Fable), rot = du und Fable weichen ab</h3><table class="c"><tr><th>trace</th>'+BK.map(b=>`<th>${b}</th>`).join('')+'<th>Fable reason</th><th>your note</th></tr>';
 C.rows.forEach((r,j)=>{h+=`<tr><td><a href="#" data-j="${T.findIndex(t=>t.id==r.id)}">${r.id}</a></td>`+
  BK.map(b=>`<td class="${r.human[b]==r.fable[b]?'ok':'x'}">${r.human[b]} / ${r.fable[b]}</td>`).join('')+
  `<td>${esc(r.fable_reason)}</td><td>${esc(r.note||'')}</td></tr>`});
 document.getElementById('main').innerHTML=h+'</table>';document.getElementById('main').scrollTop=0}
document.getElementById('main').onclick=e=>{if(e.target.dataset.j){e.preventDefault();i=+e.target.dataset.j;show()}};
document.getElementById('cmp').onclick=async()=>{if(!C){
 if(!confirm('Abgleich starten? Danach sind deine Antworten gesperrt, damit sie blind bleiben.'))return;
 const r=await fetch('/compare',{method:'POST'});if(!r.ok){document.getElementById('status').textContent='COMPARE FAILED: '+await r.text();return}
 C=await r.json();nav()}showCmp()};
async function save(){const t=T[i];const r=await fetch('/answer',{method:'POST',body:JSON.stringify(A[t.id])});
 document.getElementById('status').textContent=r.ok?'saved '+t.id:'SAVE FAILED';nav()}
function set(k,v){if(C)return;if(T[i].id in R&&k!='note')return;const id=T[i].id;A[id]=A[id]||{id};A[id][k]=v;show();save()}
document.querySelectorAll('.q button').forEach(b=>b.onclick=()=>set(b.dataset.k,b.dataset.v));
document.getElementById('note').onchange=e=>set('note',e.target.value);
document.getElementById('prev').onclick=()=>{if(i>0){i--;show()}};
document.getElementById('next').onclick=()=>{if(i<T.length-1){i++;show()}};
document.getElementById('nav').onclick=e=>{if(e.target.dataset.j){e.preventDefault();i=+e.target.dataset.j;show()}};
document.onkeydown=e=>{if(e.target.tagName=='TEXTAREA')return;
 const m={'1':'premature','2':'unstable','3':'paralysis'};
 if(m[e.key])pending=m[e.key];else if(pending&&(e.key=='y'||e.key=='n')){set(pending,e.key);pending=null}
 else if(e.key=='j'&&i<T.length-1){i++;show()}else if(e.key=='k'&&i>0){i--;show()}};
fetch('/data').then(r=>r.json()).then(d=>{T=d.traces;A=d.answers;C=d.comparison;R=d.revealed||{};
 const first=T.findIndex(t=>!done(t.id));i=first<0?0:first;show()});
</script></body></html>"""


def make_handler(d: Path, rubric: Path | None) -> type[BaseHTTPRequestHandler]:
    traces = parse_traces((d / "human_check_traces.md").read_text())
    order = [t["id"] for t in traces]
    answers_path = d / "human_check_answers.csv"
    key_path = d / KEY_FILE

    def locked() -> bool:
        return (d / COMPARE_CSV).exists()

    def revealed() -> dict[str, bool]:
        """Outcomes already shown, by trace id. Their bucket answers are fixed."""
        p = d / REVEALED
        return json.loads(p.read_text()) if p.exists() else {}

    rubric_text = html.escape(rubric.read_text()) if rubric and rubric.exists() else ""
    page = PAGE.replace("__RUBRIC__", rubric_text).encode()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/data":
                with _LOCK:
                    ans = read_answers(answers_path)
                    rev = revealed()
                    # Only once the comparison exists (answers locked) may the
                    # key be read again for display.
                    cmp = (
                        compare(order, ans, json.loads(key_path.read_text()))
                        if locked()
                        else None
                    )
                body = json.dumps(
                    {
                        "traces": traces,
                        "answers": ans,
                        "comparison": cmp,
                        "revealed": rev,
                    }
                ).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            if self.path == "/compare":
                self._compare()
                return
            if self.path == "/reveal":
                self._reveal()
                return
            if self.path != "/answer":
                self._send(404, b"not found", "text/plain")
                return
            if locked():
                self._send(
                    409, b"answers are locked after the comparison", "text/plain"
                )
                return
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tid = data.get("id")
            if tid not in order:
                self._send(400, b"unknown id", "text/plain")
                return
            row = {"id": tid}
            for k in BUCKETS:
                v = data.get(k) or ""
                row[k] = v if v in ("y", "n") else ""
            row["note"] = str(data.get("note") or "")
            with _LOCK:
                ans = read_answers(answers_path)
                if tid in revealed():
                    # Outcome already shown: keep the blind bucket answers.
                    row.update({k: ans[tid][k] for k in BUCKETS})
                ans[tid] = row
                write_answers(answers_path, ans, order)
            self._send(200, b"ok", "text/plain")

        def _reveal(self) -> None:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            tid = data.get("id")
            with _LOCK:
                ans = read_answers(answers_path)
                if tid not in order or any(
                    ans.get(tid, {}).get(b) == "" for b in BUCKETS
                ):
                    self._send(409, b"answer all three questions first", "text/plain")
                    return
                rev = revealed()
                rev[tid] = bool(json.loads(key_path.read_text())[tid]["solved"])
                p = d / REVEALED
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(rev, indent=1))
                os.replace(tmp, p)
            self._send(200, json.dumps(rev).encode(), "application/json")

        def _compare(self) -> None:
            with _LOCK:
                ans = read_answers(answers_path)
                missing = [
                    t
                    for t in order
                    if any(ans.get(t, {}).get(b) == "" for b in BUCKETS)
                ]
                if missing or set(order) - set(ans):
                    self._send(409, b"not all traces answered yet", "text/plain")
                    return
                result = compare(order, ans, json.loads(key_path.read_text()))
                write_comparison(d, result)
            self._send(200, json.dumps(result).encode(), "application/json")

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dir",
        required=True,
        type=Path,
        help="folder with the traces and answers files",
    )
    ap.add_argument(
        "--rubric", type=Path, default=None, help="rubric.md to show beside the trace"
    )
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    rubric = args.rubric or args.dir.parent / "rubric.md"
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(args.dir, rubric)
    )
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Human check UI at {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
