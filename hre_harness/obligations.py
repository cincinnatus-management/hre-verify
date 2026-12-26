"""Obligations held open across turns until the real target is observed (decision 0022, component 1).

Every corrector before this one read the agent's wording at stop time, gave one look and let it through. This one
holds: a claim about a live surface (page, phone, app, board, post, service) stays open, turn after turn, until an
observation made on that surface closes it; a constraint (blocker, limit) stays open until a quoted source backs it.
The agent closes an obligation by observing the target, or releases it by saying plainly that it is unverified.
Nothing else ends it. Classification is hre_harness.surfaces; this module keeps the record and serves the interface.

Interface (one JSON object in, one out; any agent's hook can call it):

    python -m hre_harness.obligations check   [--home DIR]  < {"agent", "session", "text"?, "evidence"?, "transcript_path"?, "upto_byte"?}
    python -m hre_harness.obligations observe [--home DIR]  < {"session", "evidence": [...]}
    python -m hre_harness.obligations status  [--home DIR]  < {"session"}
    python -m hre_harness.obligations release [--home DIR]  < {"session", "id", "reason"}
    python -m hre_harness.obligations act     [--home DIR]  < {"session", "tool", "input", "because"?, "evidence"?}
    python -m hre_harness.obligations cost    [--home DIR]  < {"session"?}     how holds ended and what they cost
    python -m hre_harness.obligations serve   [--home DIR]    JSON lines: {"id", "method", "params"} -> {"id", "result"|"error"}

evidence items are {"tool", "input", "output", "ok"}. A Claude Code hook may pass transcript_path instead of text and
evidence: the current turn (from the last real user prompt) is read from the transcript, its final text and every tool
call with its result. act is the PreToolUse check (decision 0022, AMNESIA): a call that repeats a failed approach from
the recurring-problems ledger (`HRE_FAILED_ACTS_CATALOG` / `HRE_FAILED_ACTS_LEDGER`) is refused, with the ledger's proven approach, unless
"because" quotes new evidence observed in this session. Exit codes: 0 nothing open or allowed, 3 hold or refuse (each
item listed with what it needs), 2 the check itself failed (callers fail open on 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

from . import surfaces

SCHEMA = """
CREATE TABLE IF NOT EXISTS obligations(
  id TEXT PRIMARY KEY, agent TEXT, session TEXT NOT NULL, opened REAL NOT NULL, kind TEXT NOT NULL,
  sentence TEXT NOT NULL, surface TEXT, target TEXT, needs TEXT, status TEXT NOT NULL,
  closed REAL, closed_by TEXT, turns INTEGER NOT NULL DEFAULT 1);
CREATE INDEX IF NOT EXISTS obligations_session ON obligations(session, status);
CREATE TABLE IF NOT EXISTS checks(at REAL, agent TEXT, session TEXT, decision TEXT, opened INTEGER, closed INTEGER,
  held INTEGER, released INTEGER);
CREATE TABLE IF NOT EXISTS observed(session TEXT NOT NULL, at REAL NOT NULL, tool TEXT, surface TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS observed_session ON observed(session, at);
CREATE TABLE IF NOT EXISTS acts(at REAL NOT NULL, session TEXT NOT NULL, tool TEXT, decision TEXT, act_ids TEXT,
  because TEXT, call TEXT);
"""
CATALOG = Path(os.environ.get("HRE_FAILED_ACTS_CATALOG")) if os.environ.get("HRE_FAILED_ACTS_CATALOG") else Path(__file__).with_name("catalog") / "failed-acts.json"
LEDGER = Path(os.environ.get("HRE_FAILED_ACTS_LEDGER")) if os.environ.get("HRE_FAILED_ACTS_LEDGER") else Path(__file__).with_name("catalog") / "ledger.json"
OVERRIDE_SECONDS = 6 * 3600


def load_acts(catalog: Path = CATALOG, ledger: Path = LEDGER) -> list[dict]:
    """The failed-acts catalog, each entry joined to its ledger cluster: the approach as the ledger states it, the
    proven approaches and what to do before acting. An entry whose ledger text no longer starts as recorded is an error,
    so a ledger edit cannot silently change what is refused."""
    acts = json.loads(catalog.read_text(encoding="utf-8"))["acts"]
    clusters = {c["id"]: c for c in json.loads(ledger.read_text(encoding="utf-8"))["clusters"]}
    for a in acts:
        c = clusters[a["cluster"]]
        approach = c["failed_approaches"][a["index"]]
        if not approach.startswith(a["approach_starts"]):
            raise ValueError(f"{a['id']}: ledger {a['cluster']}[{a['index']}] now reads {approach[:80]!r}")
        a.update(approach=approach, proven=[p.get("what") for p in c.get("proven") or []],
                 before_acting=c.get("before_acting") or [],
                 _all=[re.compile(p) for p in a.get("all", [])],
                 _all_unquoted=[re.compile(p) for p in a.get("all_unquoted", [])],
                 _none=[re.compile(p) for p in a.get("none", [])])
    return acts


def default_home() -> Path:
    return Path(os.environ.get("HREH_HOME") or Path.home() / ".hreh")


_CLOSED_CACHE: dict[str, tuple[tuple[int, int] | None, list[dict]]] = {}
_ACTS_CACHE: dict[tuple[str, str], tuple[tuple[int, int, int, int], list[dict]]] = {}
_INITIALIZED_DBS: set[str] = set()


def load_closed(path: Path | None = None) -> list[dict]:
    """The closed-topics registry (<home>/closed-topics.json): each topic with its patterns compiled, closing
    words and source reference. A missing registry closes nothing."""
    path = Path(path) if path else default_home() / "closed-topics.json"
    try:
        st = path.stat()
    except FileNotFoundError:
        return []
    stamp = (st.st_mtime_ns, st.st_size)
    key = str(path)
    cached = _CLOSED_CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    topics = json.loads(path.read_text(encoding="utf-8"))["topics"]
    for t in topics:
        t.update(_any=[re.compile(p, re.I) for p in t["any"]], _none=[re.compile(p, re.I) for p in t.get("none", [])])
    _CLOSED_CACHE[key] = (stamp, topics)
    return topics


def cached_acts(catalog: Path = CATALOG, ledger: Path = LEDGER) -> list[dict]:
    """Return cached failed-acts catalog, reloading when catalog or ledger changes; returns [] only when LEDGER is absent."""
    try:
        st_l = ledger.stat()
        st_c = catalog.stat()
    except FileNotFoundError:
        return []
    stamp = (st_c.st_mtime_ns, st_c.st_size, st_l.st_mtime_ns, st_l.st_size)
    key = (str(catalog), str(ledger))
    cached = _ACTS_CACHE.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    loaded = load_acts(catalog=catalog, ledger=ledger)
    _ACTS_CACHE[key] = (stamp, loaded)
    return loaded


def install_classifier(spec: str | None = None) -> bool:
    """Install the trained claim classifier named by `spec` or HRE_CLAIM_CLASSIFIER ("package.module:function", a
    function as surfaces.set_classifier describes). Unset: the rules classify. A classifier that fails to load is an
    error, not a silent fallback, so a broken model cannot pass for the rules."""
    spec = spec or os.environ.get("HRE_CLAIM_CLASSIFIER")
    if not spec:
        return False
    import importlib
    mod, _, fn = spec.partition(":")
    surfaces.set_classifier(getattr(importlib.import_module(mod), fn or "classify"))
    return True


class Ledger:
    def __init__(self, home: Path | str | None = None, *, filename: str = "obligations.db"):
        if surfaces._CLASSIFIER is None:
            install_classifier()
        home = Path(home) if home else default_home()
        home.mkdir(parents=True, exist_ok=True)
        db_path = home / filename
        db_key = str(db_path)
        need_init = (not db_path.exists()) or (db_key not in _INITIALIZED_DBS)
        self.db = sqlite3.connect(db_key, timeout=10)
        if need_init:
            self.db.executescript(SCHEMA)
            if "hold_chars" not in [c[1] for c in self.db.execute("PRAGMA table_info(checks)")]:
                self.db.execute("ALTER TABLE checks ADD COLUMN hold_chars INTEGER")
            if len(_INITIALIZED_DBS) > 1024:
                _INITIALIZED_DBS.clear()
            _INITIALIZED_DBS.add(db_key)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def cost(self, session: str | None = None) -> dict:
        """What holds cost each session, and how they ended (decision 0022: a check that costs whole turns on false holds
        is BINARY in a new place). Per session: holds opened; ended by observation, released automatically (stated
        unverified or source named), released by hand, still open; turns spent held; hold checks; and an estimate of the
        tokens of hold text sent back (characters / 4; rows from before hold_chars was kept are estimated from their
        sentence and needs, about 200 characters of framing each)."""
        where, args = ("WHERE session LIKE ?", (session + "%",)) if session else ("", ())
        out = {}
        for sess, status, by, turns, sentence, needs in self.db.execute(
                f"SELECT session, status, closed_by, turns, sentence, needs FROM obligations {where}", args):
            key = sess.split(":")[0]
            r = out.setdefault(key, {"opened": 0, "observed": 0, "auto_released": 0, "hand_released": 0, "open": 0,
                                     "hold_turns": 0, "est_hold_tokens": 0})
            r["opened"] += 1
            r["hold_turns"] += turns or 0
            r["est_hold_tokens"] += round((turns or 1) * (len(sentence or "") + len(needs or "") + 200) / 4)
            if status == "closed":
                r["observed"] += 1
            elif status == "released" and str(by or "").startswith(("stated unverified", "attributed")):
                r["auto_released"] += 1
            elif status == "released":
                r["hand_released"] += 1
            else:
                r["open"] += 1
        for sess, n, chars in self.db.execute(
                f"SELECT session, COUNT(*), SUM(hold_chars) FROM checks WHERE decision='hold' {('AND session LIKE ?' if session else '')} "
                "GROUP BY session", args):
            r = out.setdefault(sess.split(":")[0], {})
            r["hold_checks"] = r.get("hold_checks", 0) + n
            if chars:
                r["measured_hold_tokens"] = r.get("measured_hold_tokens", 0) + round(chars / 4)
        totals = {k: sum(v.get(k, 0) for v in out.values()) for k in
                  ("opened", "observed", "auto_released", "hand_released", "open", "hold_turns", "est_hold_tokens", "hold_checks")}
        return {"sessions": out, "totals": totals}

    def _open_rows(self, session: str) -> list[dict]:
        cols = [d[1] for d in self.db.execute("PRAGMA table_info(obligations)")]
        return [dict(zip(cols, r)) for r in self.db.execute(
            "SELECT * FROM obligations WHERE session=? AND status='open' ORDER BY opened", (session,))]

    def status(self, session: str) -> dict:
        rows = self._open_rows(session)
        return {"session": session, "open": rows, "decision": "hold" if rows else "stop"}

    def _close(self, oid: str, how: str, by: dict | str) -> None:
        self.db.execute("UPDATE obligations SET status=?, closed=?, closed_by=? WHERE id=?",
                        (how, time.time(), json.dumps(by) if not isinstance(by, str) else by, oid))

    def _keep(self, session: str, obs: list) -> None:
        """What was observed, kept so a later override can be checked against it (newest 200 per session)."""
        if not any(o.ok for o in obs):
            return
        now = time.time()
        for o in obs:
            if o.ok:
                self.db.execute("INSERT INTO observed VALUES(?,?,?,?,?)",
                                (session, now, o.tool, o.surface, f"{o.target}\n{o.text}"[:20000]))
        self.db.execute("DELETE FROM observed WHERE session=? AND rowid NOT IN (SELECT rowid FROM observed WHERE "
                        "session=? ORDER BY at DESC LIMIT 200)", (session, session))

    def observed_texts(self, session: str) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT text FROM observed WHERE session=? AND at>=?",
                                              (session, time.time() - OVERRIDE_SECONDS))]

    def act(self, session: str, tool: str, call_input, because: str = "", evidence=None, acts=None, closed=None) -> dict:
        """Is this call work on a topic the owner closed, or a failed approach from the ledger? A closed topic is
        refused with his closing words, and no quote overrides it: only his reopening does. A failed approach is refused
        unless `because` quotes new evidence observed in this session (passed now as `evidence`, or kept from earlier
        observe/check calls)."""
        gates = surfaces              # the act check is standard library only: no engine import per tool call
        obs = [surfaces.observe(str(e.get("tool", "")), e.get("input"), e.get("output"), bool(e.get("ok", True)))
               for e in evidence or []]
        self._keep(session, obs)
        wrote = any(o.ok for o in obs)
        shut = gates.closed_gate(tool, call_input, closed if closed is not None else load_closed())
        if not shut["allow"]:
            call = call_input if isinstance(call_input, str) else json.dumps(call_input, ensure_ascii=False, default=str)
            self.db.execute("INSERT INTO acts VALUES(?,?,?,?,?,?,?)", (time.time(), session, tool, "closed",
                            ",".join(t["id"] for t in shut["topics"]), because[:2000], call[:2000]))
            self.db.commit()
            return {"session": session, "decision": "refuse", "allow": False, "matches": [], "closed": shut["topics"],
                    "needs": shut["needs"]}
        text = gates.executable_text(tool, call_input)
        if text is None:
            if wrote:
                self.db.commit()
            return {"session": session, "decision": "allow", "allow": True, "matches": [], "executes": False}
        # Independent closed-topic and non-executable checks precede ledger access.
        resolved_acts = acts() if callable(acts) else acts
        verdict = gates.act_gate(text, resolved_acts if resolved_acts is not None else load_acts(),
                                 self.observed_texts(session), because)
        decision = "allow" if verdict["allow"] else "refuse"
        if verdict["matches"]:
            self.db.execute("INSERT INTO acts VALUES(?,?,?,?,?,?,?)",
                            (time.time(), session, tool, "override" if verdict.get("override") else decision,
                             ",".join(m["id"] for m in verdict["matches"]), because[:2000], text[:2000]))
            wrote = True
        if wrote:
            self.db.commit()
        return {"session": session, "decision": decision, **verdict}

    def observe(self, session: str, evidence: list[dict]) -> dict:
        obs = [surfaces.observe(str(e.get("tool", "")), e.get("input"), e.get("output"), bool(e.get("ok", True)))
               for e in evidence or []]
        self._keep(session, obs)
        closed = []
        for row in self._open_rows(session):
            claim = surfaces.Claim(row["kind"], row["sentence"], row["surface"], row["target"],
                                   [q.strip() for q in surfaces._QUOTE.findall(row["sentence"])])
            hit = next((o for o in obs if surfaces.closes(claim, o)), None)
            if hit:
                self._close(row["id"], "closed", {"tool": hit.tool, "surface": hit.surface, "target": hit.target[:200]})
                closed.append({**row, "closed_by": {"tool": hit.tool, "surface": hit.surface}})
        self.db.commit()
        return {"session": session, "closed": closed, **{k: v for k, v in self.status(session).items() if k != "session"}}

    def release(self, session: str, oid: str, reason: str) -> dict:
        if not reason.strip():
            raise ValueError("a release needs the reason, in the words told to the owner")
        self._close(oid, "released", reason)
        self.db.commit()
        return self.status(session)

    def check(self, agent: str, session: str, text: str, evidence: list[dict]) -> dict:
        obs = [surfaces.observe(str(e.get("tool", "")), e.get("input"), e.get("output"), bool(e.get("ok", True)))
               for e in evidence or []]
        result = surfaces.assess(text, obs)
        self._keep(session, obs)
        now = time.time()
        # Earlier obligations first: this turn's evidence may close them, or the message may now say they are unverified.
        carried = self._open_rows(session)
        held_closed, released = [], []
        for row in carried:
            if row["kind"] == "watch":
                continue                       # watches close only on an observed end, below
            claim = surfaces.Claim(row["kind"], row["sentence"], row["surface"], row["target"],
                                   [q.strip() for q in surfaces._QUOTE.findall(row["sentence"])])
            hit = next((o for o in obs if surfaces.closes(claim, o)), None)
            if hit:
                self._close(row["id"], "closed", {"tool": hit.tool, "surface": hit.surface, "target": hit.target[:200]})
                held_closed.append(row["id"])
                continue
            said = next((u for u in result["unverified"] if _same_subject(u, row["sentence"])), None)
            named = next((a for a in surfaces.attributed(text) if _same_subject(a, row["sentence"])), None)
            if said:
                self._close(row["id"], "released", f"stated unverified: {said[:300]}")
                released.append(row["id"])
            elif named:
                # The message now names the source of the figure (a lane, a check, a report): released as that source's
                # report, with no turn spent on a manual release (the Kanban lane spent four on one phone figure).
                self._close(row["id"], "released", f"attributed: {named[:300]}")
                released.append(row["id"])
            else:
                self.db.execute("UPDATE obligations SET turns=turns+1 WHERE id=?", (row["id"],))
        # What this turn started and left running is watched until its end is observed (TURNEND); an end observed later
        # in the same turn closes it at once, and an open watch carries to later turns like any obligation. A brief
        # (session key "...:brief...") opens none: its evidence is the turn's reads, so every brief would re-open the
        # turn's runs (six duplicate watches in session 81f1e172, 2026-11-04).
        for i, e in enumerate([] if ":brief" in session else evidence or []):
            for target in surfaces.watch_targets(str(e.get("tool", "")), e.get("input"), e.get("output")):
                if any(surfaces.watch_ended(target, o) for o in obs[i + 1:]):
                    continue
                result["open"].append({"kind": "watch", "sentence": f"started {e.get('tool')} {target}", "surface": "service",
                                       "target": target, "needs": f"observe {target}'s end (its exit and output) or hand it "
                                       "to a recorded monitor with an end condition, then release it with that monitor's name"})
        for row in carried:
            if row["kind"] == "watch" and row["status"] == "open":
                if any(surfaces.watch_ended(row["target"], o) for o in obs):
                    self._close(row["id"], "closed", {"ended": row["target"]})
                    held_closed.append(row["id"])
        opened = []
        for c in result["open"]:
            oid = hashlib.sha1(f"{session}\n{c['sentence']}".encode()).hexdigest()[:12]
            # One obligation per sentence per session, whatever its state: the evidence tail repeats a start call on every
            # stop until it scrolls out, so a released watch on a run still going re-opened each turn (website lane,
            # 2026-11-04), and a released or closed sentence said again stands on that release or that evidence.
            if self.db.execute("SELECT 1 FROM obligations WHERE id=?", (oid,)).fetchone():
                continue
            self.db.execute("INSERT OR REPLACE INTO obligations(id, agent, session, opened, kind, sentence, surface, target, "
                            "needs, status) VALUES(?,?,?,?,?,?,?,?,?, 'open')",
                            (oid, agent, session, now, c["kind"], c["sentence"], c["surface"], c["target"], c["needs"]))
            opened.append(oid)
        rows = self._open_rows(session)
        decision = "hold" if rows else "stop"
        hold_chars = sum(len(r["sentence"] or "") + len(r["needs"] or "") + 200 for r in rows) if rows else 0
        self.db.execute("INSERT INTO checks(at, agent, session, decision, opened, closed, held, released, hold_chars) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (now, agent, session, decision, len(opened), len(result["closed"]) + len(held_closed),
                         len(rows), len(released), hold_chars))
        self.db.commit()
        return {"agent": agent, "session": session, "decision": decision, "open": rows,
                "closed_now": result["closed"], "closed_carried": held_closed, "released": released,
                "unverified": result["unverified"]}


def _same_subject(a: str, b: str) -> bool:
    words = lambda s: {w for w in re.findall(r"[a-z0-9][a-z0-9.-]{3,}", s.lower())}
    return len(words(a) & words(b)) >= 3


# ---- Claude Code transcripts: the current turn's final text and its tool calls with results ----

def _turn_lines(path: str, upto_byte: int | None):
    with open(path, "rb") as f:
        data = f.read(upto_byte) if upto_byte else f.read()
        if upto_byte:
            data += f.readline()          # a pointer marks where a line starts: keep that whole line
    return data.decode("utf-8", "replace").splitlines()


def from_transcript(path: str, upto_byte: int | None = None) -> tuple[str, list[dict]]:
    """(final text, evidence) for the last turn of a Claude Code transcript, optionally as it stood at a byte offset."""
    rows = []
    for line in _turn_lines(path, upto_byte):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    start = 0
    for i in range(len(rows) - 1, -1, -1):
        o = rows[i]
        if o.get("type") == "user" and not o.get("isMeta"):
            c = (o.get("message") or {}).get("content")
            real = (isinstance(c, str) and c.strip() and not c.startswith("<")) or (isinstance(c, list) and any(
                isinstance(x, dict) and x.get("type") == "text" and not str(x.get("text", "")).startswith("<") for x in c))
            if real:
                start = i
                break
    calls, results, text = {}, {}, ""
    for o in rows[start:]:
        # Claude Code records a background run's completion as a queued notification (a queue-operation's content, or an
        # attachment's queued_command prompt), not as a tool result.
        notice = o.get("content") if o.get("type") == "queue-operation" else (o.get("attachment") or {}).get("prompt")
        if isinstance(notice, str) and "<task-notification>" in notice:
            key = f"notice-{len(results)}"
            results[key], calls[key] = (notice, True), ("task-notification", "")
            continue
        content = (o.get("message") or {}).get("content")
        if isinstance(content, str) and o.get("type") == "user" and "<task-notification>" in content:
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            continue
        for p in content:
            if not isinstance(p, dict):
                continue
            if o.get("type") == "assistant" and p.get("type") == "tool_use":
                calls[p.get("id")] = (p.get("name", ""), p.get("input"))
            elif o.get("type") == "assistant" and p.get("type") == "text" and str(p.get("text", "")).strip():
                text = p["text"]
            elif o.get("type") == "user" and p.get("type") == "text" and "<task-notification>" in str(p.get("text", "")):
                # A background run's end reaches the agent as a notification, not a tool result.
                t = str(p["text"])
                results[f"notice-{len(results)}"] = (t, True)
                calls[f"notice-{len(results) - 1}"] = ("task-notification", "")
            elif o.get("type") == "user" and p.get("type") == "tool_result":
                out = p.get("content")
                if isinstance(out, list):
                    out = "\n".join(str(x.get("text", "")) for x in out if isinstance(x, dict))
                results[p.get("tool_use_id")] = (str(out or ""), not p.get("is_error"))
    evidence = [{"tool": name, "input": inp, "output": results.get(cid, ("", False))[0], "ok": results.get(cid, ("", False))[1]}
                for cid, (name, inp) in calls.items() if cid in results]
    return text, evidence


def handle(ledger: Ledger, method: str, p: dict) -> dict:
    if method == "check":
        text, evidence = p.get("text"), p.get("evidence")
        if p.get("transcript_path"):
            t_text, t_ev = from_transcript(p["transcript_path"], p.get("upto_byte"))
            text = text if text is not None else t_text
            evidence = (evidence or []) + t_ev
        return ledger.check(str(p.get("agent") or "?"), str(p["session"]), text or "", evidence or [])
    if method == "observe":
        return ledger.observe(str(p["session"]), p.get("evidence") or [])
    if method == "status":
        return ledger.status(str(p["session"]))
    if method == "release":
        return ledger.release(str(p["session"]), str(p["id"]), str(p.get("reason") or ""))
    if method == "cost":
        return ledger.cost(p.get("session"))
    if method == "act":
        return ledger.act(str(p["session"]), str(p.get("tool") or ""), p.get("input"), str(p.get("because") or ""),
                          p.get("evidence"))
    raise ValueError(f"unknown method {method!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hre_harness.obligations", description=__doc__.split("\n\n")[0])
    ap.add_argument("method", choices=["check", "observe", "status", "release", "act", "cost", "serve"])
    ap.add_argument("--home", default=None)
    a = ap.parse_args(argv)
    try:
        ledger = Ledger(a.home)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 2
    if a.method == "serve":
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
                out = {"id": msg.get("id"), "result": handle(ledger, msg["method"], msg.get("params") or {})}
            except Exception as exc:  # noqa: BLE001
                out = {"id": (msg.get("id") if isinstance(locals().get("msg"), dict) else None),
                       "error": f"{type(exc).__name__}: {exc}"}
            sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        return 0
    try:
        result = handle(ledger, a.method, json.loads(sys.stdin.read() or "{}"))
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 3 if result.get("decision") in ("hold", "refuse") else 0


if __name__ == "__main__":
    sys.exit(main())
