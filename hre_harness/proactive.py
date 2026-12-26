"""Proactive checks: the half that acts before the work, so the stop-time directions (stop_evidence.py and
result_checks.py) rarely need to fire. Deterministic, standard library only; no model is called, no transcript is read.

  feed_forward()   two fixed lines the gate returns at a Claude Code prompt: what the stop will check, so the agent
                   works to it from the start (the one-line schema of .hre\\result.json only on a session's first prompt)
  Failures         per session, in memory: the shell commands that failed (sent by the after path) and, on the before
                   path, one direction instead of running the same command again when nothing changed since
  Carry            per working folder, in memory: the failures of the last stop_evidence row, as one line at the next
                   session start or prompt there (within 24 h, once per session and row)

Nothing here takes the gate's lock. Failures and Carry are bounded (oldest evicted) and lock-free: a lost counter
increment under a race is accepted, a crash is not (every eviction tolerates a concurrent change).
The skill index is on unless <home>/index-off exists; that switch takes effect without a restart.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from pathlib import Path

from . import result_checks

SHELL_TOOLS = ('Bash', 'PowerShell')
COMMAND_CAP = 500
LINE_CAP = 200

# --- 1. feed-forward ---------------------------------------------------------------------------------------------------

# What holds a stop (2026-11-25): work the final message leaves undone, a change never looked at after it, a path or
# commit that does not exist, and a result stated this turn whose checks fail. The result file is optional: its
# absence holds nothing, so the line offers it as a way to have a change confirmed, not as a duty.
CHECKED = "Stop holds only for undone work, unverified edits, or missing paths/commits."
STATE = "Optional: state target checks in .hre\\result.json{schema}; failing checks hold."


# A host whose agents are not asked for a stated result is told only what its stop is judged on: the evidence rules.
DATED = 'Tag older figures "as of HH:MM".'


def feed_forward(first: bool, stated: bool = True) -> list[str]:
    """The two lines; `first` (a session's first prompt, or its first after a session start) adds the schema.
    `stated` False: the evidence lines only, with no word of the result file."""
    if not stated:
        return [CHECKED, DATED]
    return [CHECKED, STATE.format(schema=f' ({result_checks.SCHEMA_LINE})' if first else '')]


def tokens(lines) -> int:
    """The estimate used for every cost figure here: characters / 4, rounded up."""
    return -(-sum(len(line) for line in lines) // 4) if lines else 0


class SchemaMarks:
    """Per session: whether its prompts already carried the schema line. Reset at a session start (startup, resume,
    clear, compact), since the context may no longer hold it."""

    LIMIT = 2000

    def __init__(self):
        self._seen: dict[str, bool] = {}

    def first(self, session: str) -> bool:
        session = str(session)[:200]
        if session in self._seen:
            return False
        if len(self._seen) >= self.LIMIT:
            _evict(self._seen)
        self._seen[session] = True
        return True

    def reset(self, session: str) -> None:
        self._seen.pop(str(session)[:200], None)


def has_result_file(cwd) -> bool:
    """`<cwd>\\.hre\\result.json` exists as a regular file (an absolute cwd on a fixed local drive); checked before any child starts."""
    return (isinstance(cwd, str) and os.path.isabs(cwd) and result_checks._local(cwd)
            and os.path.isfile(result_checks.result_path(cwd)))


# Claude Code replaces what a hook adds to a prompt with a 2,000-character preview and a file path once the text
# passes 10,000 characters (its hooks reference, read 2026-11-14), and it does not ask the agent to open the file. So
# a turn-start answer for that host stays under this, the skill index included.
CLAUDE_CONTEXT_LIMIT = 9500
PROMPT_INDEX_LIMIT = 4500


class TurnStart:
    """The lines of a prompt (feed-forward, resume, carry-forward) and of a session start (resume, carry-forward).
    The resume child (result_checks.resume_bounded) starts only when the result file exists."""

    SAMPLES = 200

    def __init__(self, carry: 'Carry', resume=None, home=None, library=None):
        self.carry = carry
        self.schema = SchemaMarks()
        self.index_marks = SchemaMarks()
        self.index_lock = threading.Lock()
        self.home = Path(home) if home else None
        self.library = library
        self._resume = resume
        self.counts = {'prompts': 0, 'starts': 0, 'schema_lines': 0, 'resume_spawned': 0, 'resume_lines': 0,
                       'carry_lines': 0, 'tokens': 0, 'evidence_only': 0, 'owner_context_not_his': 0,
                       'index_answers': 0, 'index_characters': 0, 'index_shortened': 0,
                       'index_descriptions_shortened': 0, 'index_skills_skipped': 0}
        self._ms: list[float] = []

    def owner(self, body: dict) -> tuple[bool, str]:
        """Classify turn metadata by the owner-context adapter's rule; never inspect the prompt."""
        source = str(body.get('source') or '')
        platform = str(body.get('platform') or '')
        sender = str(body.get('sender_id') or '')
        if body.get('parent_session_id'):
            result = False, 'delegated subagent'
        elif body.get('session_metadata_known') is False:
            result = False, 'session metadata unavailable'
        elif str(body.get('session_title') or '').startswith('Group: working-council'):
            result = False, 'Council seat'
        elif sender.startswith('owner:'):
            result = True, f'sender {sender}'
        elif source in ('desktop', 'phonelink') or platform in ('desktop', 'phonelink'):
            result = True, f'source {source or platform}'
        else:
            result = False, f'source {source or "?"} platform {platform or "?"}'
        if not result[0]:
            self.counts['owner_context_not_his'] += 1
        return result

    def resume(self, cwd) -> list[str]:
        if not has_result_file(cwd):
            return []
        self.counts['resume_spawned'] += 1
        lines = (self._resume or result_checks.resume_bounded)(cwd)
        self.counts['resume_lines'] += len(lines)
        return lines

    def _carry(self, session, cwd, fill) -> str:
        if not norm_cwd(cwd):
            return ''
        if not self.carry.filled and fill is not None:
            fill()
        line = self.carry.line(cwd, session)
        self.counts['carry_lines'] += bool(line)
        return line

    def prompt(self, session: str, cwd, fill=None, stated: bool = True, index_eligible: bool = False,
               index_limit: int | None = None, harness: str | None = None) -> list[str]:
        """`stated` False (a host not asked for a stated result): the evidence lines and the carry-forward line; no
        schema, and no result file is looked for."""
        began = time.perf_counter()
        first = self.schema.first(session) if stated else False
        lines = feed_forward(first, stated) + (self.resume(cwd) if stated else [])
        line = self._carry(session, cwd, fill)
        if line:
            lines.append(line)
        if index_eligible and self.home and self.library and not (self.home / 'index-off').exists():
            with self.index_lock:
                if str(session)[:200] not in self.index_marks._seen:
                    try:
                        from .host_skill_picker import MAX_TEXT, render_index
                        # The limit is for everything this answer carries, so the other lines come off it first.
                        others = len('\n'.join(lines)) + 1 if lines else 0
                        cap = min(index_limit or PROMPT_INDEX_LIMIT, PROMPT_INDEX_LIMIT)
                        index, receipt = render_index(self.library, min(cap, MAX_TEXT) - others, harness=harness)
                    except (OSError, ValueError, TypeError):
                        logging.getLogger(__name__).exception('skill index unavailable')
                    else:
                        self.index_marks.first(session)
                        lines.insert(0, '\n'.join(index))
                        self.counts['index_answers'] += 1
                        self.counts['index_characters'] += receipt['characters']
                        self.counts['index_shortened'] += bool(receipt['shortened'])
                        self.counts['index_descriptions_shortened'] += receipt['shortened']
                        self.counts['index_skills_skipped'] += len(receipt['skipped'])
        self.counts['prompts'] += 1
        self.counts['evidence_only'] += not stated
        self.counts['schema_lines'] += first
        self.counts['tokens'] += tokens(lines)
        self._sample(began)
        return lines

    def start(self, session: str, cwd, fill=None) -> tuple[list[str], str]:
        began = time.perf_counter()
        self.schema.reset(session)
        with self.index_lock:
            self.index_marks.reset(session)
        lines, line = self.resume(cwd), self._carry(session, cwd, fill)
        self.counts['starts'] += 1
        self.counts['tokens'] += tokens(lines + ([line] if line else []))
        self._sample(began)
        return lines, line

    def _sample(self, began: float) -> None:
        if len(self._ms) >= self.SAMPLES:
            self._ms.pop(0)
        self._ms.append((time.perf_counter() - began) * 1000)

    def view(self) -> dict:
        ms = sorted(self._ms)
        return {**self.counts, 'ms_median': round(ms[len(ms) // 2], 3) if ms else None,
                'ms_max': round(ms[-1], 3) if ms else None}


# --- shared ------------------------------------------------------------------------------------------------------------

def _evict(mapping: dict) -> bool:
    """Drop the oldest entry. When another thread changes the dict at that moment its iterator fails: nothing is
    dropped this time (the bound is passed by one until the next insert evicts) and False is returned."""
    try:
        oldest = next(iter(mapping))
    except (StopIteration, RuntimeError):
        return False
    mapping.pop(oldest, None)
    return True


def normalise_command(command) -> str:
    """Whitespace collapsed, at most 500 characters. The adapter (adapters/hooks/hreh_hook.py) keeps the same copy."""
    return ' '.join(str(command or '').split())[:COMMAND_CAP]


def norm_cwd(cwd) -> str:
    """The working folder as rows and maps key it: an absolute path, case and separators normalised; '' otherwise."""
    if not isinstance(cwd, str) or not cwd or not os.path.isabs(cwd):
        return ''
    return os.path.normcase(os.path.normpath(cwd))


def _age(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 120:
        return f'{seconds} s'
    if seconds < 7200:
        return f'{seconds // 60} min'
    return f'{seconds // 3600} h'


# --- 2. before a repeated failure ----------------------------------------------------------------------------------------

# A shell command that only reads: running it between a failure and its repeat changes nothing. Any other command (a
# compound one, a redirect, a script) may have changed what the failure depended on, so it counts as a change.
READ_ONLY = re.compile(
    r'(?i)^(?:ls|dir|cat|type|head|tail|more|less|pwd|echo|grep|rg|findstr|wc|which|where|whoami|date|'
    r'get-childitem|gci|get-content|gc|get-item|gi|get-itemproperty|get-process|gps|get-service|get-date|'
    r'get-location|gl|select-string|sls|test-path|resolve-path|get-command|gcm|write-output|write-host|'
    r'measure-object|get-filehash|get-acl|'
    # `git branch` and `git remote` are left out: their -D, -m, add and set-url forms change things (review of d5fc17f)
    r'git\s+(?:status|log|diff|show|rev-parse|ls-files|blame|describe))(?:\s|$)')
# A failure that says the world was not ready (a network, a service still starting, a limit) is not a mistake to
# avoid repeating: it is not kept (review of d5fc17f).
TRANSIENT = re.compile(r'(?i)\btime[ds]?\s?outs?\b|\btimed out\b|\bconnection (?:refused|reset|aborted)\b|'
                       r'\btemporar(?:y|ily)\b|\btry again\b|\brate.?limit|\b429\b|\b503\b|\bunavailable\b|'
                       r'\bnetwork\b|\bcould not resolve\b|\bno route to host\b')
EXPIRE_SECONDS = 15 * 60     # a failure older than this is not directed: the world it ran in has moved on
# Folders many sessions work in at once: a drive root, the profile, and its shared roots (not their subfolders).
SHARED_FOLDERS = re.compile(r'(?i)^[a-z]:\\?$|^[a-z]:\\users\\[^\\]+$|^[a-z]:\\users\\[^\\]+\\(?:appdata|'
                            r'appdata\\local|appdata\\roaming|appdata\\local\\temp|\.claude|\.codex|desktop|documents|'
                            r'downloads)$|^[a-z]:\\windows(?:\\|$)')
WRITES = re.compile(r'(?i)[;&|>]|\b(?:set-content|out-file|add-content|tee|tee-object|new-item|remove-item|'
                    r'move-item|copy-item|rename-item)\b')


def read_only(command: str) -> bool:
    return bool(READ_ONLY.match(command)) and not WRITES.search(command)


def _shell_command(args) -> str | None:
    if isinstance(args, dict):
        value = args.get('command')
        return value if isinstance(value, str) else None
    return args if isinstance(args, str) else None


def _mtime(path: str):
    """A file's modification time in ns, None when it does not exist; 'unknown' when it cannot be read."""
    try:
        return os.stat(path).st_mtime_ns
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return 'unknown'


def direction_text(age_s: float, line: str) -> str:
    return f'This failed {_age(age_s)} ago with: {line}. Change something first, or say why it will differ.'


class _Session:
    __slots__ = ('fails', 'changes', 'directed', 'pending')

    def __init__(self):
        self.fails: dict[str, dict] = {}     # normalised command -> the last failure of it
        self.changes = 0                     # calls that may have changed something, counted since the session's first failure
        self.directed: dict[str, bool] = {}  # (command, failure) keys already directed: the retry runs
        self.pending = None                  # (command, changes, time) of the last direction, until the next shell call


class Failures:
    """The repeated-failure check. `record` (the after path) keeps a failed shell command; `before` (the before path)
    answers '' or the direction. A session with nothing recorded costs `before` one dict lookup and nothing else."""

    SESSIONS = 500
    COMMANDS = 32
    DIRECTED = 64
    FILES = 8

    def __init__(self, write_row=None, clock=time.time):
        self._sessions: dict[str, _Session] = {}
        self._write_row = write_row          # (session, body): a proactive event row, dropped when the record is busy
        self._clock = clock
        self.counts = {'recorded': 0, 'fired': 0, 'next_same': 0, 'next_differs': 0, 'not_fired_changed': 0,
                       'not_fired_seen': 0, 'rows_dropped': 0}

    def record(self, session: str, tool, failure) -> bool:
        """Keep one failed shell call: {'command', 'error' (its first line), 'files': {path: mtime ns or None},
        'cwd'}. Anything else is ignored."""
        if tool not in SHELL_TOOLS or not isinstance(failure, dict):
            return False
        command = normalise_command(failure.get('command'))
        if not command or not norm_cwd(failure.get('cwd')):
            return False                     # with no known folder its relative names cannot be checked: not kept
        files = {}
        raw = failure.get('files') if isinstance(failure.get('files'), dict) else {}
        for path, mtime in list(raw.items())[:self.FILES]:
            if isinstance(path, str) and os.path.isabs(path) and (mtime is None or type(mtime) is int):
                files[path] = mtime
        line = ' '.join(str(failure.get('error') or 'an error').split())[:LINE_CAP] or 'an error'
        if TRANSIENT.search(line):
            self.counts['transient'] = self.counts.get('transient', 0) + 1
            return False
        command = f'{tool}\n{command}'       # the tool is part of the command: the same text in Bash and PowerShell differs
        session = str(session)               # the same key `before` looks up, unchanged (its one lookup)
        state = self._sessions.get(session)
        if state is None:
            if len(self._sessions) >= self.SESSIONS:
                _evict(self._sessions)
            state = self._sessions[session] = _Session()
        state.fails.pop(command, None)
        if len(state.fails) >= self.COMMANDS:
            _evict(state.fails)
        state.fails[command] = {'line': line, 'files': files, 'at': self._clock(), 'changes': state.changes,
                                'cwd': norm_cwd(failure.get('cwd')),
                                # digits blanked in the key: a line with a time or a pid is the same failure again
                                'key': hashlib.sha256(f'{command}\n{re.sub(r"[0-9]+", "#", line)}'.encode(
                                    'utf-8')).hexdigest()[:24]}
        self.counts['recorded'] += 1
        return True

    def before(self, session: str, tool, args, cwd=None) -> str:
        state = self._sessions.get(session)
        if state is None:
            return ''                        # nothing recorded for this session: one lookup, nothing changed
        command = _shell_command(args) if tool in SHELL_TOOLS else None
        if command is None:
            if tool not in SHELL_TOOLS and _changes_state(tool, args):
                state.changes += 1
            return ''
        command = f'{tool}\n{normalise_command(command)}'
        now = self._clock()
        if state.pending is not None:
            directed, changes_then, at = state.pending
            state.pending = None
            same = command == directed
            self.counts['next_same' if same else 'next_differs'] += 1
            self._row(session, {'event': 'repeat_followup', 'tool': str(tool), 'differs': not same,
                                'changed_between': state.changes != changes_then,
                                'after_s': round(now - at, 1), 'command_key': _key(directed)})
        entry = state.fails.get(command)
        if entry is None:
            if not read_only(command.split('\n', 1)[-1]):
                state.changes += 1
            return ''
        if now - entry['at'] > EXPIRE_SECONDS:
            state.fails.pop(command, None)
            self.counts['expired'] = self.counts.get('expired', 0) + 1
            return ''
        if entry['key'] in state.directed:
            self.counts['not_fired_seen'] += 1
            return ''                        # directed once for this failure: the agent chose to run it again
        if (state.changes != entry['changes'] or norm_cwd(cwd) != entry['cwd']
                or any(_mtime(p) != m for p, m in entry['files'].items() if result_checks._local(p))):
            self.counts['not_fired_changed'] += 1
            return ''
        if len(state.directed) >= self.DIRECTED:
            _evict(state.directed)
        state.directed[entry['key']] = True
        state.pending = (command, state.changes, now)
        self.counts['fired'] += 1
        age = now - entry['at']
        self._row(session, {'event': 'repeat_direction', 'tool': str(tool), 'age_s': round(age, 1),
                            'command_key': _key(command)})
        return direction_text(age, entry['line'])

    def new_turn(self, session: str) -> None:
        """A prompt: the person may have changed something ("I fixed it, run it again"), so it counts as a change."""
        state = self._sessions.get(str(session))
        if state is not None:
            state.changes += 1

    def _row(self, session, body):
        if self._write_row is not None:
            try:
                self._write_row(session, body)
            except Exception:
                # A row is a record of the check, never part of its answer: a writer that fails loses the row,
                # counted as a dropped one.
                self.counts['rows_dropped'] += 1

    def view(self) -> dict:
        return {**self.counts, 'sessions': len(self._sessions)}


def _key(command: str) -> str:
    """The command as a row records it: a short hash, never its text (it can carry anything)."""
    return hashlib.sha256(command.encode('utf-8')).hexdigest()[:16]


def _changes_state(tool, args) -> bool:
    """A non-shell call that may change what a failed command depended on: an edit, a subagent, an MCP call that does
    not only read. Reads (Read, Grep, Glob, MCP read/get/list/search/status, screenshots) do not."""
    from . import stop_evidence
    return stop_evidence.classify({'name': str(tool or ''), 'input': args}) != 'observe'


# --- 3. carry forward ----------------------------------------------------------------------------------------------------

RULE_WORDS = {'E1': 'no source this turn for', 'E1c': 'figures from an earlier turn not read again',
              'E2': 'a change with no look at its result after it', 'E3': 'cited but not found'}


def summary(row: dict) -> dict:
    """What the carry line names from one stop_evidence row: the failed rules with their capped items and the failed
    result-check kinds. Empty parts when the row has no readable result."""
    result = row.get('result') if isinstance(row.get('result'), dict) else {}
    out = {'time': float(row.get('time') or 0), 'failed': [], 'unsourced': [], 'carried': [], 'missing': [],
           'last_change': '', 'failed_kinds': [], 'session': str(row.get('session') or '')[:200]}
    if row.get('status') != 'ok' or not result or result.get('unreadable'):
        return out
    out['failed'] = [r for r in (result.get('failed') or []) if r in RULE_WORDS]
    out['unsourced'] = [str(x)[:60] for x in (result.get('unsourced') or [])][:3]
    out['carried'] = [str(x)[:60] for x in (result.get('carried') or [])][:3]
    out['missing'] = [str(x)[:120] for x in (result.get('missing_paths') or []) + (result.get('missing_ids') or [])][:2]
    out['last_change'] = str(result.get('last_change') or '')[:80]
    section = result.get('result') if isinstance(result.get('result'), dict) else {}
    out['failed_kinds'] = [str(k) for k in (section.get('failed_kinds') or [])][:4]
    return out


def carry_text(s: dict, now: float, session: str = '') -> str:
    parts = []
    for rule in s['failed']:
        if rule == 'E1':
            parts.append(f'{RULE_WORDS[rule]} {", ".join(s["unsourced"])}' if s['unsourced'] else RULE_WORDS[rule])
        elif rule == 'E1c':
            parts.append(f'{RULE_WORDS[rule]} ({", ".join(s["carried"])})' if s['carried'] else RULE_WORDS[rule])
        elif rule == 'E2':
            parts.append(RULE_WORDS[rule] + (f' ({s["last_change"]})' if s['last_change'] else ''))
        elif rule == 'E3':
            parts.append(f'{RULE_WORDS[rule]}: {", ".join(s["missing"])}' if s['missing'] else RULE_WORDS[rule])
    if s['failed_kinds']:
        parts.append('failed checks: ' + ', '.join(s['failed_kinds']))
    if not parts:
        return ''
    whose = 'The last turn here' if not s.get('session') or s.get('session') == session else \
        'Another session\'s last turn in this folder'
    return (f'{whose} ({_age(now - s["time"])} ago) ended with: ' + '; '.join(parts) + '.')[:400]


class Carry:
    """cwd -> the summary of the last stop_evidence row written there. Updated as rows are written; filled once,
    after a gate start, from the newest rows by a bounded query (see `fill`)."""

    FOLDERS = 500
    SEEN = 64
    MAX_AGE = 24 * 3600
    FILL_ROWS = 200
    FILL_SPAN = 50_000       # the fill looks at most this many of the newest record rows (by seq), never the whole table
    # `+kind` keeps SQLite on the primary key: by the index on kind it reads and sorts every row of the kind ever written.
    FILL_SQL = ("SELECT body FROM events WHERE seq > ? AND +kind = 'stop_evidence' ORDER BY seq DESC LIMIT ?")

    def __init__(self, clock=time.time):
        self._by_cwd: dict[str, dict] = {}
        self._clock = clock
        self._fill_lock = threading.Lock()
        self.filled = False
        self.counts = {'updated': 0, 'filled_rows': 0, 'fill_ms': None, 'lines': 0}

    def update(self, row: dict) -> None:
        cwd = row.get('cwd') if isinstance(row, dict) else None
        if not isinstance(cwd, str) or not cwd or SHARED_FOLDERS.match(cwd):
            return                       # a folder many sessions share (the profile, a drive root) carries nothing
        self._by_cwd.pop(cwd, None)
        if len(self._by_cwd) >= self.FOLDERS:
            _evict(self._by_cwd)
        self._by_cwd[cwd] = {**summary(row), 'seen': {}}
        self.counts['updated'] += 1

    def fill(self, db) -> bool:
        """Once per gate process: the newest FILL_ROWS stop_evidence rows among the newest FILL_SPAN rows of the
        record, newest first, each folder taking its newest row (one already updated since the start is newer and
        kept). `db` is the calling thread's SQLite connection, read under the caller's non-waiting read hold."""
        import json
        if self.filled or not self._fill_lock.acquire(blocking=False):
            return self.filled
        try:
            if self.filled:
                return True
            began = time.perf_counter()
            top = db.execute('SELECT max(seq) FROM events').fetchone()[0] or 0
            rows = db.execute(self.FILL_SQL, (top - self.FILL_SPAN, self.FILL_ROWS)).fetchall()
            for (body,) in rows:
                try:
                    row = json.loads(body)
                except (TypeError, ValueError):
                    continue
                cwd = row.get('cwd') if isinstance(row, dict) else None
                if isinstance(cwd, str) and cwd and cwd not in self._by_cwd and not SHARED_FOLDERS.match(cwd):
                    if len(self._by_cwd) >= self.FOLDERS:
                        break
                    self._by_cwd[cwd] = {**summary(row), 'seen': {}}
            self.counts['filled_rows'] = len(rows)
            self.counts['fill_ms'] = round((time.perf_counter() - began) * 1000, 2)
            self.filled = True
            return True
        finally:
            self._fill_lock.release()

    def line(self, cwd, session: str) -> str:
        """The one line for a session start or prompt in `cwd`, or ''. Once per session and row."""
        entry = self._by_cwd.get(norm_cwd(cwd))
        if not entry:
            return ''
        now = self._clock()
        if now - entry['time'] > self.MAX_AGE:
            return ''
        session = str(session)[:200]
        if session in entry['seen']:
            return ''
        text = carry_text(entry, now, session)
        if not text:
            return ''
        if len(entry['seen']) >= self.SEEN:
            _evict(entry['seen'])
        entry['seen'][session] = True
        self.counts['lines'] += 1
        return text

    def view(self) -> dict:
        return {**self.counts, 'folders': len(self._by_cwd), 'filled': self.filled}
