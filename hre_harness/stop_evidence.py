"""Stop-time evidence check: deterministic rules over one finished turn. No model is called anywhere here.

E1  figures need a source: every figure in the final message occurs in something the turn read or ran (the user's
    message, a tool input, a tool result), as a whole token or as a source number rounded to the figure's precision.
E2  a completion claim needs a look after the last change: when the turn changed something and the final message
    says it is done, an observing call must follow the last state-changing call, or the changing shell command must
    itself read or run something after its last change. Sending a message, the plan list and the wrap-up are not
    changes (their tool result is their delivery).
E3  cited things exist: absolute Windows paths in the final message exist, and hex ids presented as commits resolve
    in the turn's repository (`git rev-parse --verify`, hidden, 2 s each, skipped when there is no repository).

`evaluate(turn)` returns a small result (counts, at most 5 items of at most 80 characters per list) and
`hold_text(result)` the fixed text of a hold, built only from that result. `read_claude_turn(path)` reads the current
turn of a Claude Code transcript (JSONL) for the gate; a turn it cannot read is `{"unreadable": True}`, never a hold.
"""
from __future__ import annotations

import bisect
import datetime
import decimal
import json
import math
import os
import re
import sqlite3
import subprocess
import threading
import time

VERSION = 1
LIST_CAP, ITEM_CHARS = 5, 80
MAX_SCAN = 32 * 1024 * 1024          # bytes of transcript scanned backward for the current turn
MAX_LINE = 2 * 1024 * 1024           # a longer line is never parsed
MAX_RESULT = 200_000                 # characters kept of each tool result
MAX_FIGURES = 200                    # figures examined per message
GIT_TIMEOUT = 2.0

# --- E2: what changes state, what observes it ---------------------------------------------------------------------
CHANGE_TOOLS = {'Edit', 'Write', 'MultiEdit', 'NotebookEdit'}
OBSERVE_TOOLS = {'Read', 'Grep', 'Glob', 'Monitor', 'BashOutput', 'TaskOutput'}
# The agent's own bookkeeping is not the work a claim is about: a memory note, a scratchpad file or a hand-over note
# written after the work (replay of 297 real stops, 2026-11-12: 5 of 30 flagged stops were held only by such a note).
BOOKKEEPING = re.compile(r"(?i)\\\.claude\\projects\\[^\\]+\\memory\\|\\side-session-notes\\|\\temp\\claude\\|"
                         r"\\scratchpad\\|\\\.hre(?:\\|$)")
# Writing the stated result (.hre\result.json, or making its .hre folder) is what the note asks for, not the work a
# claim is about (trial 2026-11-12: 3 of 10 noted runs were held only because the agent wrote it after checking).
# Judged by the command's target argument only: a value that mentions .hre, or a second target, is still a change
# (review of 1b19c56: `Set-Content C:\p\app.py,C:\p\.hre\result.json` passed the earlier pattern).
HRE_WRITERS = {'new-item', 'ni', 'set-content', 'sc', 'out-file', 'mkdir', 'md'}
HRE_TARGET = re.compile(r"(?i)^(?:.*\\)?\.hre(?:\\[^\\]+)?\\?$")
VALUELESS = {'-force', '-confirm', '-whatif', '-nonewline', '-append', '-noclobber', '-passthru', '-p', '-parents'}
PATH_PARAMS = {'-path', '-literalpath', '-filepath', '-lp', '-pspath'}
QUOTED_ARG = r"""@'.*?\n'@|@".*?\n"@|'[^']*'|"(?:`.|[^"`])*\""""
SHELL_TOKEN = re.compile(r"(?:" + QUOTED_ARG + r"""|[^\s'"])+""", re.S)
# Its own name: E1's QUOTED_SPAN (quoted prose, below) used to rebind this one, so E2 split commands inside single
# quotes and here-strings (2026-11-12: `git commit -m 'a; b'` read as two commands).
SHELL_QUOTED = re.compile(QUOTED_ARG, re.S)
CHANGE_COMMAND = re.compile(
    r"(?i)\bgit\b[^\n|;&]*?\b(?:commit|push|merge)(?![-\w])|"
    r"\b(?:move-item|copy-item|remove-item|new-item|set-content|start-process|stop-process|robocopy|schtasks)\b|"
    r"\bpip3?\s+install\b|\bnpm\s+(?:install|i|ci)\b")
OBSERVE_WORDS = {'read', 'get', 'list', 'search', 'status'}
BROWSER_WORDS = {'browser', 'page', 'screenshot', 'snapshot', 'scrape', 'zoom', 'find'}
# A report line `Result: <state>` (the owner's verify-before-claim template) and "now <verb>s" state a result too
# (trial 2026-11-12: "Result: `data.json` now parses." was let through as no claim, with no stated result).
COMPLETION = re.compile(r"(?im)\b(?:done|fixed|works|working(?!\s+(?:directory|tree|copy|set|day|hours|folder))|"
                        r"passes|passed|landed|installed|verified|complete|completed|resolved)\b|\bis now\b|"
                        r"\bnow\s+(?:parses|passes|runs|returns|prints|loads|builds|starts|answers|shows|succeeds|"
                        r"validates|compiles|matches|reads|lists|contains|exists|responds|renders)\b|"
                        r"^[ \t>*_-]*Result\**:(?![ \t*_]*(?:not|none|nothing|no|blocked|unknown|failed)\b)")
NEGATED = re.compile(r"(?i)\b(?:not|never|no|isn't|aren't|wasn't|weren't|hasn't|haven't|didn't|doesn't|cannot|can't|"
                     r"nothing)\b(?:\W+\w+){0,2}\W*$")

# --- E1: figures -------------------------------------------------------------------------------------------------
_UNITS = r"KB|MB|GB|TB|KiB|MiB|GiB|TiB|bytes?|B|ms|ns|us|µs|s|secs?|seconds?|mins?|minutes?|h|hrs?|hours?|days?|weeks?"
_NUM = r"\d+(?:\.\d+)?"
FIGURE = re.compile(
    r"(?P<date>(?<![\w.])\d{4}-\d{2}-\d{2}(?![\w]))|"
    r"(?P<dotted>(?<![\w.])\d+(?:\.\d+){2,}(?![\w]|\.\d))|"
    r"(?P<clock>(?<![\w.:])\d{1,2}:\d{2}(?::\d{2})?(?![\w:]|\.\d))|"
    r"(?P<hex>(?<![\w])(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{7,40}(?![\w]))|"
    r"(?P<pid>(?i:\b(?:pid|process id|process)\b)[\s:#=]*(?P<pidn>\d+)(?![\w.]))|"
    r"(?P<of>(?<![\w.])(?P<ofa>" + _NUM + r")\s+of\s+(?P<ofb>" + _NUM + r")(?![\w]|\.\d))|"
    r"(?P<ratio>(?<![\w./])(?P<ra>\d+)/(?P<rb>\d+)(?![\w/]))|"
    r"(?P<pct>(?<![\w.])(?P<pctn>" + _NUM + r")\s?%)|"
    r"(?P<unit>(?<![\w.])(?P<unitn>" + _NUM + r")\s?(?:" + _UNITS + r")\b)|"
    r"(?P<dec>(?<![\w.])(?<![A-Za-z]-)\d+\.\d+(?![\w]|\.\d))|"
    r"(?P<int>(?<![\w.,])(?<![A-Za-z]-)(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w]|[.,]\d))")
LIST_NUMBER = re.compile(r"(?m)^[ \t>*-]*\d+[.)][ \t]")
GUID = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9A-Za-z])")
APPROX = re.compile(r"(?i)(?:\babout|\baround|\broughly|\bapproximately|\bnearly|\balmost|\bsome|\bover|\bunder|"
                    r"\bmore than|\bless than|\bup to|~|≈)\s*$")
# Clock times in the sources, read as 24-hour local time: ISO date-times (local, or UTC converted to this PC's zone)
# and 12-hour times with AM/PM. Replay of 297 real stops (2026-11-12): 13 of 30 flagged stops held a time that was in
# a tool result in one of these forms.
ISO_TIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?"
                      r"(Z|[+-]\d{2}:?\d{2}|\s?(?:UTC|GMT)\b)?")
CLOCK_NOW_MINUTES = 10            # a time this close before the stop is the current time, which the gate's own clock shows
# A figure dated beside it ("96%, as of 10:55") says when it was read: it passes, and so does the dating time itself.
DATED = re.compile(r"(?i)\b(?:as of|as at|measured at|read at|reading at|reading from|checked at)\b[^.\n]{0,24}?"
                   r"\d{1,2}:\d{2}")
DATING_BEFORE = re.compile(r"(?i)\b(?:as of|as at|measured at|read at|reading at|reading from|checked at)\s*$")
EARLIER_SCAN = 4 * 1024 * 1024    # bytes before the turn read for figures carried from an earlier turn
SUM_SOURCES, SUM_TERMS = 50, 120  # a sum is looked for in the newest 50 sources, among at most 120 whole numbers each
SUM_WINDOW, SUM_GROUP = 300, 8     # its parts stated within 300 characters, at most 8 numbers apart
EARLIER_MIN_SECONDS = 1.0         # left before the deadline, or the earlier turn is not read
# Quoted prose (someone else's words: a page's text, a message) is not the agent's finding. Code spans are not
# blanked: agents put measured values in backticks (`41.7 GB`), and a span that is only a figure is kept too.
QUOTED_SPAN = re.compile(r'"(?=[^"\n]*[A-Za-z]{3})[^"\n]{1,300}"|“(?=[^”\n]*[A-Za-z]{3})[^”\n]{1,300}”')
H12_TIME = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?\s?([AaPp])\.?[Mm]\b")
FUTURE_MINUTES = 180              # a clock time up to 3 h after the stop is a plan ("until about 00:22"), not a finding
URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s)>\]`'\"]+", re.I)
SOURCE_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?!\d|\.\d)")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

# --- E3: cited paths and commits ---------------------------------------------------------------------------------
QUOTED_PATH = re.compile(r"[`\"']([A-Za-z]:[\\/][^`\"'\n]*)[`\"']")
BARE_PATH = re.compile(r"(?<![\w/\\])[A-Za-z]:[\\/][^\s`\"'<>|*?]*")
PATH_TAIL = re.compile(r"(?::\d+(?::\d+)?|#L\d+(?:-L?\d+)?)$")
GONE_CONTEXT = re.compile(r"(?i)(?:remov|delet|recycl|moved from|no longer|missing|does not exist|absent|would be|"
                          r"will be|to be created|not created)[^\n]{0,30}$")
# The same said after the path ("`D:\x` is in the Recycle Bin", live hold 2026-11-24 11:06, traced by intent-sops).
GONE_AFTER = re.compile(r"(?i)^[`'\")\]]*\s*(?:is|are|was|were|has been|have been)?\s*(?:now\s+)?"
                        r"(?:in the recycle bin|removed|deleted|gone|recycled|no longer exists?)\b")
# "hash" and "SHA" alone are left out: they name file and packet digests as often as commits (replay 2026-11-12).
COMMIT_CONTEXT = re.compile(r"(?i)\b(?:commit|commits|committed|head|revision|rev|merge|merged|pushed|landed|"
                            r"tip|cherry-picked|branch)\b[^\n]{0,24}$")


MAX_DIGITS = 40                      # a longer digit run is never turned into a number (int() refuses past 4,300)
MAX_PATHS = 30                       # cited paths examined per message
MAX_COMMITS = 5                      # commit ids looked up per message
MAX_SOURCE = 8 * 1024 * 1024         # characters of the turn's inputs searched (the newest are kept)


def _mask(item: str) -> str:
    """A long hex or digit run (a token, a code, an account number) is stored cut, never whole."""
    if re.fullmatch(r'[0-9a-fA-F]{13,}', item):
        return item[:8] + '...'
    if re.fullmatch(r'[\d,]{9,}', item):
        return item[:3] + '...'
    return item


def _cap(items):
    out = []
    for item in items:
        text = _mask(str(item))[:ITEM_CHARS]
        if text not in out:
            out.append(text)
        if len(out) >= LIST_CAP:
            break
    return out


def _words(name: str) -> set:
    return set(re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name or "")).lower())) - {''}


def _command(call) -> str | None:
    """The shell command of a call, or None when the call is not a shell call."""
    name, args = str(call.get('name') or ''), call.get('input')
    lower = name.lower()
    if name in ('Bash', 'PowerShell') or any(k in lower for k in ('powershell', 'start_process', 'run_in_terminal',
                                                                   'bash', 'shell')):
        if isinstance(args, dict):
            text = args.get('command') or args.get('cmd') or args.get('script')
            if text is not None:
                return str(text)
        return json.dumps(args, ensure_ascii=False, default=str)
    return None


def _segments(command: str) -> list[str]:
    """A shell command split at unquoted `;`, newlines, `&&`, `||` and `|`; quoted text and here-strings stay whole."""
    out, start, i, n = [], 0, 0, len(command)
    while i < n:
        m = SHELL_QUOTED.match(command, i) if command[i] in '\'"@' else None
        if m and m.end() > i:
            i = m.end()
            continue
        two = command[i:i + 2]
        if two in ('&&', '||') or command[i] in ';\n|':
            out.append(command[start:i])
            i += 2 if two in ('&&', '||') else 1
            start = i
            continue
        i += 1
    out.append(command[start:])
    return [s for s in out if s.strip()]


def _unquote(token: str) -> str:
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in '\'"':
        return token[1:-1]
    return token


def _hre_only(segment: str) -> bool:
    """One command segment whose only change is making the .hre folder or writing a file directly in it, judged by
    the writer's target argument (-Path / -LiteralPath / -FilePath, -Name joined to it, else the first positional)."""
    tokens = SHELL_TOKEN.findall(segment)
    lower = [t.lower() for t in tokens]
    at = next((i for i, t in enumerate(lower) if t in HRE_WRITERS), None)
    if at is None or CHANGE_COMMAND.search(SHELL_QUOTED.sub(' ', ' '.join(tokens[:at]))):
        return False
    args, targets, positional, name, i = tokens[at + 1:], [], [], None, 0
    while i < len(args):
        arg, low = args[i], args[i].lower()
        if low.startswith('-') and len(low) > 1 and not low[1].isdigit():
            key, sep, value = low.partition(':')
            if sep:                      # -Path:C:\x
                if key in PATH_PARAMS:
                    targets.append(arg.split(':', 1)[1])
                i += 1
                continue
            if key in VALUELESS:
                i += 1
                continue
            value = args[i + 1] if i + 1 < len(args) else ''
            if key in PATH_PARAMS:
                targets.append(value)
            elif key == '-name':
                name = _unquote(value)
            i += 2
            continue
        positional.append(arg)
        i += 1
    if not targets and positional:
        targets.append(positional[0])
    if not targets and name:
        targets.append('.')
    paths = []
    for target in targets:
        for piece in _unquote(target).split(','):
            piece = _unquote(piece).replace('/', '\\')
            if name:
                piece = piece.rstrip('\\') + '\\' + name
            paths.append(piece)
    return bool(paths) and all(p and HRE_TARGET.match(p) for p in paths)


def _change_segments(command: str) -> list[str]:
    """The segments of a shell command whose change words are outside quoted text."""
    return [s for s in _segments(command) if CHANGE_COMMAND.search(SHELL_QUOTED.sub(' ', s))]


# A shell call that changes and then reads the result back in the same command has looked, when the read follows its
# last change (E2 stops 2026-11-12 17:05-21:56: 9 of 10 committed, pushed and printed the new heads, or wrote a script
# and ran it, in one command). A read is a git read, a Get-/Test- cmdlet or another listed reader, or running a program
# or script. Echoing text, sleeping, changing location, shaping the change's own output (Select-Object, Out-Null) and
# git's own state moves (fetch, checkout, add) are not reads.
READ_GIT = {'log', 'status', 'show', 'diff', 'rev-parse', 'ls-files', 'ls-remote', 'cat-file', 'describe', 'blame',
            'grep', 'shortlog', 'reflog', 'rev-list', 'merge-base', 'for-each-ref', 'show-ref'}
READERS = {'test-path', 'select-string', 'resolve-path', 'compare-object', 'invoke-webrequest', 'invoke-restmethod',
           'iwr', 'irm', 'curl', 'wget', 'cat', 'type', 'gc', 'gci', 'gi', 'gps', 'ls', 'dir', 'findstr', 'rg', 'grep',
           'head', 'tail', 'more', 'wc', 'sqlite3', 'python', 'python3', 'py', 'node', 'pytest'}
NOT_READS = {'get-date', 'get-random', 'get-location', 'get-help', 'get-command', 'get-variable', 'get-host'}
NOT_RUNS = {'pythonw.exe', 'cmd.exe', 'powershell.exe', 'pwsh.exe', 'taskkill.exe', 'reg.exe', 'setx.exe', 'sc.exe',
            'msiexec.exe', 'icacls.exe', 'git.exe'}
RUNNABLE = re.compile(r"(?i)\.(?:exe|cmd|bat|ps1|py)$")
ASSIGNMENT = re.compile(r"^\s*(?:\[[\w.\[\]]+\]\s*)?\$[\w:]+\s*[-+*/]?=\s*")


def _git_subcommand(tokens) -> str:
    i = 0
    while i < len(tokens):
        arg = _unquote(tokens[i]).lower()
        if arg == '-c':                  # -C <path> and -c <name=value> take a value
            i += 2
            continue
        if arg.startswith('-'):
            i += 1
            continue
        return arg
    return ''


def _reads(segment: str) -> bool:
    """One command segment that reads or runs something (not a change, not echo, sleep or output shaping)."""
    text = ASSIGNMENT.sub('', segment.strip(), count=1).lstrip('( \t')
    if text.startswith('&'):
        text = text[1:].lstrip()
    tokens = SHELL_TOKEN.findall(text)
    if not tokens:
        return False
    base = _unquote(tokens[0]).strip().lower().replace('/', '\\').rsplit('\\', 1)[-1]
    if base in ('git', 'git.exe'):
        return _git_subcommand(tokens[1:]) in READ_GIT
    if base.startswith('get-'):
        return base not in NOT_READS
    return base in READERS or (bool(RUNNABLE.search(base)) and base not in NOT_RUNS)


# A written file is looked at only when its content is read or it is run: its size, line count, hash or headings are
# not its content (a written guideline was checked only by length and headings before delivery).
META_ONLY = [re.compile(p, re.I) for p in (
    r"\(\s*(?:get-content|gc|cat|type)\b[^()]*\)\s*\.\s*(?:length|count)\b",
    r"\b(?:get-content|gc|cat|type)\b[^|;\n]*\|\s*(?:measure-object|measure)\b[^|;\n]*",
    r"\bselect-string\b[^|;\n]*?['\"]\^\s*#[^'\"]*['\"][^|;\n]*",
    r"\bget-filehash\b[^|;\n]*", r"\(\s*(?:get-item|gi|get-childitem|gci|ls|dir)\b[^()]*\)\s*\.\s*\w+",
    r"\b(?:get-item|gi|get-childitem|gci|test-path|measure-object|wc|stat|sha256sum|md5sum)\b[^|;\n]*")]
CONTENT_READ = re.compile(r"(?i)\b(?:get-content|gc|cat|select-string|findstr|rg|grep|head|tail|more|import-csv|"
                          r"convertfrom-json|git\s+(?:diff|show)|sqlite3)\b")
RUNS_IT = re.compile(r"(?i)&\s*['\"]|(?:^|[\s;(])(?:python|python3|py|node|pytest|pwsh|powershell)(?:\.exe)?\b|"
                     r"(?:^|[\s;(&])\.\\")


def _content_read(command: str, target: str) -> bool:
    """A shell command that names `target` (its full path, its name, or a variable set to it) and reads its content or
    runs it, after its size, count, hash and heading forms are taken out."""
    low = command.lower().replace('/', '\\')
    path = target.lower().replace('/', '\\')
    name = os.path.basename(path)
    named = path in low or (name and name in low)
    if not named:
        return False
    rest = low
    for pattern in META_ONLY:
        rest = pattern.sub(' ', rest)
    rest = re.sub(r"\$\w+\s*=\s*(?:'[^']*'|\"[^\"]*\")", ' ', rest)      # the assignment that names the file
    if RUNS_IT.search(rest):
        return True                      # it, or a program given it, is run
    return bool(CONTENT_READ.search(SHELL_QUOTED.sub(' ', rest)))     # quoted text is data, not a reader


def unread_writes(calls) -> list[str]:
    """The files this turn wrote (Write, Edit, MultiEdit, NotebookEdit; not notes, scratchpads or the stated result)
    that a later call checked only by size, line count, hash or headings, with no later read of their content: a Read
    of the path, a Grep of it that is not a heading search, a shell command that reads or runs it, or a page or image
    view of it. A written file that nothing named again is the last-change rule's to judge (E2 as before): replayed
    on the newest turn of 79 real sessions (2026-11-26), asking for a content read of every written file would have
    held 16 of them, mostly code edits followed by a test run, which is a look."""
    pending: dict[str, list] = {}       # file -> [its path as written, checked only by its metadata since]
    for call in calls:
        name = str(call.get('name') or '')
        args = call.get('input') if isinstance(call.get('input'), dict) else {}
        if name in CHANGE_TOOLS:
            target = str(args.get('file_path') or args.get('notebook_path') or '')
            norm = target.replace('/', '\\')
            if target and not BOOKKEEPING.search(norm) and '\\.hre\\' not in norm.lower():
                pending[os.path.normcase(norm)] = [target, False]
            continue
        if not pending:
            continue
        for key, entry in list(pending.items()):
            target = entry[0]
            if name == 'Read' and os.path.normcase(str(args.get('file_path') or '').replace('/', '\\')) == key:
                pending.pop(key)
            elif name == 'Grep' and os.path.normcase(str(args.get('path') or '').replace('/', '\\')) == key:
                if re.match(r"\^\s*#", str(args.get('pattern') or '')):
                    entry[1] = True
                else:
                    pending.pop(key)
            elif call.get('class') == 'observe' and target.lower() in plain(args).lower():
                pending.pop(key)
            else:
                command = _command(call)
                if command is None:
                    continue
                if _content_read(command, target):
                    pending.pop(key)
                elif _names(command, target) and any(p.search(command) for p in META_ONLY):
                    entry[1] = True
    return [entry[0] for entry in pending.values() if entry[1]]


def _names(command: str, target: str) -> bool:
    low, path = command.lower().replace('/', '\\'), target.lower().replace('/', '\\')
    return path in low or os.path.basename(path) in low


def reads_back(call) -> bool:
    """A shell call with a change and, after its last change, a segment that reads or runs something (E2)."""
    command = _command(call)
    if command is None:
        return False
    segments = _segments(command)
    last = None
    for i, segment in enumerate(segments):
        if CHANGE_COMMAND.search(SHELL_QUOTED.sub(' ', segment)) and not _hre_only(segment):
            last = i
    return last is not None and any(_reads(s) for s in segments[last + 1:])


def classify(call) -> str:
    """'change', 'observe' or '' for one tool call (E2). A reader that knows its host's tool says the class itself
    (`class`), as the Hermes reader does for that host's read-only tools and its code runs."""
    if call.get('class') in ('change', 'observe'):
        return call['class']
    name = str(call.get('name') or '')
    if name in CHANGE_TOOLS:
        args = call.get('input') if isinstance(call.get('input'), dict) else {}
        target = str(args.get('file_path') or args.get('notebook_path') or '').replace('/', '\\')
        return '' if target and BOOKKEEPING.search(target) else 'change'
    command = _command(call)
    if command is not None:
        # the change words outside quoted text (a here-string's JSON is the stated result, not a command); a command
        # whose change words are all quoted (`Write-Host "then git push"`) changes nothing
        changes = _change_segments(command)
        if not changes:
            return 'observe'
        if all(_hre_only(s) for s in changes):
            return ''                    # only making the stated result's folder or file
        return 'change'
    if name in OBSERVE_TOOLS:
        return 'observe'
    words = _words(name)
    args = call.get('input') if isinstance(call.get('input'), dict) else {}
    if str(args.get('action') or '') in ('screenshot', 'zoom'):
        return 'observe'
    if name.startswith('mcp__') and (words & OBSERVE_WORDS or words & BROWSER_WORDS):
        return 'observe'
    return ''


QUOTE_MARKS = ('"', '“', '”', '`')


def change_target(call) -> str:
    """What a state-changing call changed, for the direction text: a file tool's path, or only the matched command
    words of a shell call ("git push", "Move-Item"), never the rest of the command (it can carry anything)."""
    name = str(call.get('name') or '')
    args = call.get('input') if isinstance(call.get('input'), dict) else {}
    if name in CHANGE_TOOLS:
        return str(args.get('file_path') or args.get('notebook_path') or name)[:ITEM_CHARS]
    m = CHANGE_COMMAND.search(_command(call) or '')
    words = re.sub(r'\s+', ' ', m.group(0)).strip() if m else ''
    if words.lower().startswith('git') and len(words) > 40:
        words = 'git ' + words.split()[-1]
    return words[:40] or name or 'something'


def completion_claim(text: str) -> bool:
    """A completion word that is the agent's own claim: not negated, not part of a hyphenated name ("Done-condition"),
    not inside quotation marks or code on its line (someone else's words, a quoted message)."""
    text = text or ''
    for match in COMPLETION.finditer(text):
        if NEGATED.search(text[max(0, match.start() - 40):match.start()]):
            continue
        if re.match(r'-[A-Za-z]', text[match.end():match.end() + 2]):
            continue
        line_start = text.rfind('\n', 0, match.start()) + 1
        if sum(text.count(q, line_start, match.start()) for q in QUOTE_MARKS) % 2:
            continue
        return True
    return False


def _today_forms(today: datetime.date) -> list[str]:
    m, d, y = today.month, today.day, today.year
    forms = {today.isoformat(), today.strftime('%Y%m%d'), f'{m:02d}/{d:02d}/{y}', f'{m}/{d}/{y}', f'{m:02d}/{d:02d}',
             f'{m}/{d}', f'{m:02d}-{d:02d}', f'{m}-{d}', today.strftime('%B ') + str(d), today.strftime('%b ') + str(d),
             f'{d} ' + today.strftime('%B'), f'{d} ' + today.strftime('%b')}
    return sorted(forms, key=len, reverse=True)


def _strip(text: str, today: datetime.date) -> str:
    """The final message with what is not a figure blanked: URLs, absolute paths, list numbering, today's date."""
    # every blanking keeps the length, so a figure's position is its position in the message
    text = URL.sub(lambda m: ' ' * len(m.group(0)), text)
    text = GUID.sub(lambda m: ' ' * len(m.group(0)), text)      # an identifier (a Windows setting, a session), no figure
    # quoted prose is someone else's words (paths are read from the unblanked text separately)
    text = QUOTED_SPAN.sub(lambda m: m.group(0)[0] + ' ' * (len(m.group(0)) - 2) + m.group(0)[-1], text)
    for start, end, _path in reversed(_path_spans(text)):
        text = text[:start] + ' ' * (end - start) + text[end:]
    text = LIST_NUMBER.sub(lambda m: re.sub(r'\d', ' ', m.group(0)), text)
    for form in _today_forms(today):
        text = re.sub(r'(?<![\w/.-])' + re.escape(form) + r'(?![\w/]|[.-]\d)', lambda m: ' ' * len(m.group(0)), text,
                      flags=re.I)
    return text


def _planned(kind: str, text: str, today: datetime.date, now: datetime.datetime | None) -> bool:
    """Not a finding to source: a date after today, a clock time up to FUTURE_MINUTES after `now` (a plan or a
    deadline), or one within CLOCK_NOW_MINUTES before it (the current time, which the gate's own clock confirms)."""
    if kind == 'date':
        try:
            return datetime.date.fromisoformat(text) > today
        except ValueError:
            return False
    if kind == 'clock' and now is not None:
        hh, mm = int(text.split(':')[0]), int(text.split(':')[1])
        ahead = (hh * 60 + mm - (now.hour * 60 + now.minute)) % 1440
        return 1 < ahead <= FUTURE_MINUTES or ahead >= 1440 - CLOCK_NOW_MINUTES or ahead <= 1
    return False


def figures(text: str, today: datetime.date | None = None, now: datetime.datetime | None = None) -> list[dict]:
    """The figures of a final message: [{'text', 'kind', 'numbers', 'approx'}] in order of appearance (E1). Dates after
    today and clock times shortly after `now` are plans and are left out."""
    today = today or datetime.date.today()
    out = []
    stripped = _strip(text or '', today)
    for m in FIGURE.finditer(stripped):
        if m.lastgroup in ('date', 'clock') and _planned(m.lastgroup, m.group(0), today, now):
            continue
        if m.lastgroup in ('date', 'clock') and DATING_BEFORE.search(stripped[max(0, m.start() - 16):m.start()]):
            continue                     # the time a figure is dated to ("as of 10:55") is not itself a finding
        kind = m.lastgroup if m.lastgroup in ('date', 'dotted', 'clock', 'hex', 'dec', 'int') else None
        if m.group('pid') is not None:
            kind, numbers = 'pid', [m.group('pidn')]
        elif m.group('of') is not None:
            kind, numbers = 'pair', [m.group('ofa'), m.group('ofb')]
        elif m.group('ratio') is not None:
            kind, numbers = 'pair', [m.group('ra'), m.group('rb')]
        elif m.group('pct') is not None:
            kind, numbers = 'percent', [m.group('pctn')]
        elif m.group('unit') is not None:
            kind, numbers = 'quantity', [m.group('unitn')]
        else:
            numbers = [m.group(0).replace(',', '')] if kind in ('dec', 'int') else []
        if kind in ('int', 'hex') and out and out[-1]['kind'] == 'hex' and \
                stripped[out[-1]['end']:m.start()] in ('…', '...', '..'):
            continue                     # "19f5bd29…1601": the tail of an id cut short is part of that id, not a count
        if kind == 'int':
            if len(numbers[0]) < 2 or numbers[0] == str(today.year):
                continue
            kind = 'integer'
        elif kind == 'dec':
            kind = 'decimal'
        approx = bool(APPROX.search(stripped[max(0, m.start() - 16):m.start()]))
        out.append({'text': m.group(0).strip(), 'kind': kind, 'numbers': numbers, 'approx': approx,
                    'start': m.start(), 'end': m.end()})
        if len(out) >= MAX_FIGURES:
            break
    return out


class Sources:
    """Everything the turn read or ran, as one text and a set of its numbers (with their roundings)."""

    BUCKET_CHECKS = 5000

    def __init__(self, texts):
        self.text = '\n'.join(t for t in texts if t)
        self.lower = self.text.lower()
        self.numbers = set()
        self.decimals = {}               # whole part -> set of fraction digits seen with it
        for token in set(SOURCE_NUMBER.findall(THOUSANDS.sub('', self.text))):
            if len(token) > MAX_DIGITS:
                continue
            token = _canonical(token)
            self.numbers.add(token)
            if '.' in token:
                whole, frac = token.split('.')
                self.decimals.setdefault(int(whole), set()).add(frac)
        self.values = sorted(float(n) for n in self.numbers if len(n) <= 20)
        # 'HH:MM' and 'HH:MM:SS', 24-hour: this PC's local time, and for a time the source wrote with a zone also the
        # time as written and in UTC. A report that says "17:28:16 UTC" from "…T17:28:16.40+00:00" quotes its source
        # (5 of the 7 figures left unsourced although a tool result of the turn held them, seat turns 2026-11-13).
        self.clocks = set()
        for m in ISO_TIME.finditer(self.text):
            y, mo, d, hh, mi, ss, zone = m.groups()
            try:
                written = datetime.datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss or 0))
                stamps = [written]
                if zone:
                    zone = zone.strip()
                    offset = datetime.timedelta(0) if zone in ('Z', 'UTC', 'GMT') else datetime.timedelta(
                        hours=int(zone[1:3]), minutes=int(zone[-2:])) * (1 if zone[0] == '+' else -1)
                    utc = written - offset
                    stamps += [utc, utc.replace(tzinfo=datetime.timezone.utc).astimezone().replace(tzinfo=None)]
            except (ValueError, OverflowError, OSError):
                continue
            for stamp in stamps:
                self.clocks.add(stamp.strftime('%H:%M'))
                if ss:
                    self.clocks.add(stamp.strftime('%H:%M:%S'))
        for m in H12_TIME.finditer(self.text):
            hh, mi, ss, half = int(m.group(1)), m.group(2), m.group(3), m.group(4).lower()
            if not 1 <= hh <= 12:
                continue
            hh = (hh % 12) + (12 if half == 'p' else 0)
            self.clocks.add(f'{hh:02d}:{mi}')
            if ss:
                self.clocks.add(f'{hh:02d}:{mi}:{ss}')

    def has_clock(self, text: str) -> bool:
        """The time verbatim (as a token start), or the same 24-hour local time in an ISO or AM/PM form."""
        if self.has_token(text, prefix=True):
            return True
        parts = text.split(':')
        return ':'.join([f'{int(parts[0]):02d}'] + parts[1:]) in self.clocks

    ROUND_SPAN = 0.02

    def has_rounded(self, number: str) -> bool:
        """A rounded figure ("about 374,000"): a source number within 2% of it that rounds or truncates to it at the
        figure's own precision (its trailing zeros)."""
        if len(number) > MAX_DIGITS:
            return False
        try:
            value = float(_canonical(number))
        except ValueError:
            return False
        if '.' in number or value <= 0:
            return False
        digits = _canonical(number)
        step = 10 ** (len(digits) - len(digits.rstrip('0')))
        low = bisect.bisect_left(self.values, value * (1 - self.ROUND_SPAN))
        for source in self.values[low:low + 50]:
            if source > value * (1 + self.ROUND_SPAN):
                break
            units = source / step
            nearest = int(decimal.Decimal(repr(units)).quantize(decimal.Decimal(1), decimal.ROUND_HALF_UP))
            if value in (nearest * step, math.floor(units) * step):
                return True
        return False

    def has_number(self, number: str) -> bool:
        """The number as a whole token, or a more precise source number that rounds to it at its own precision."""
        number = _canonical(number)
        if number in self.numbers:
            return True
        if len(number) > MAX_DIGITS:
            return False
        whole, _, frac = number.partition('.')
        if frac and not frac.strip('0') and whole in self.numbers:
            return True                  # "16.0" from "16"
        if not frac and (int(whole) in self.decimals or any(
                int(d[:1] or 0) >= 5 for d in self.decimals.get(int(whole) - 1, ()))):
            return True                  # "18,493" from "18493.64" (cut or rounded to a whole number)
        places, want = len(frac), decimal.Decimal(number)
        q = decimal.Decimal(1).scaleb(-places)
        checked = 0
        for base in (int(whole), int(whole) - 1):
            for digits in self.decimals.get(base, ()):
                if len(digits) <= places:
                    continue
                checked += 1
                if checked > self.BUCKET_CHECKS:
                    return False
                value = decimal.Decimal(f'{base}.{digits}')
                # rounded, or cut at the figure's precision ("84.5h" from "84.56h"), as a whole number already may be
                if any(value.quantize(q, rounding=r) == want
                       for r in (decimal.ROUND_HALF_UP, decimal.ROUND_HALF_EVEN, decimal.ROUND_DOWN)):
                    return True
        return False

    def has_token(self, token: str, prefix: bool = False) -> bool:
        """`token` with no letter or digit before it (and, unless `prefix`, none after it); plain str.find, so the
        cost stays linear in the source text."""
        token = token.lower()
        if not token:
            return False
        at = self.lower.find(token)
        while at >= 0:
            before = self.lower[at - 1] if at > 0 else ' '
            after = self.lower[at + len(token)] if at + len(token) < len(self.lower) else ' '
            if not before.isalnum() and (prefix or not after.isalnum()):
                return True
            at = self.lower.find(token, at + 1)
        return False


class _Either:
    """has_number in this turn's sources or in one earlier source (a figure's parts can come from both)."""

    def __init__(self, *sources):
        self.sources = sources

    def has_number(self, number: str) -> bool:
        return any(s.has_number(number) for s in self.sources)


def _canonical(number: str) -> str:
    """'016' -> '16', '16.10' stays '16.10' (precision is part of a figure), '-' signs are ignored."""
    whole, _, frac = str(number).lstrip('-').partition('.')
    whole = whole.lstrip('0') or '0'
    return whole + ('.' + frac if frac else '')


def sourced(figure: dict, sources: Sources) -> bool:
    kind = figure['kind']
    if kind == 'date':                   # also as the date part of an ISO date-time ("2026-11-05T00:00")
        return sources.has_token(figure['text']) or sources.has_token(figure['text'] + 't', prefix=True)
    if kind == 'dotted':
        return sources.has_token(figure['text'])
    if kind == 'clock':
        return sources.has_clock(figure['text'])
    if kind == 'hex':
        return sources.has_token(figure['text'], prefix=True)
    if kind == 'pair' and sources.has_token(re.sub(r'\s+', ' ', figure['text'])):
        return True
    rounded = kind in ('integer', 'quantity', 'percent', 'pair')
    for n in figure['numbers']:
        if sources.has_number(n):
            continue
        canonical = _canonical(n)
        trailing = len(canonical) - len(canonical.rstrip('0'))
        if rounded and '.' not in canonical and (trailing >= 2 or figure.get('approx')) and sources.has_rounded(n):
            continue
        return False
    return True


CHDIR = re.compile(r'''(?i)(?:\bgit\s+-C|(?<![\w-])(?:cd|set-location|push-location|sl|pushd))\s+'''
                   r'''(?:-(?:literal)?path\s+)?(?:"([^"]+)"|'([^']+)'|([^\s;|&'"]+))''')


_DRIVE_TYPES: dict = {}


def _local(path: str) -> bool:
    """A path on a fixed local drive. Network shares (\\\\host\\..., WebDAV), mapped and removable drives are never
    touched: a lookup there could reach another machine or block for seconds (independent review of 62bbcef)."""
    if not isinstance(path, str) or len(path) < 3 or not re.match(r'[A-Za-z]:[\\/]', path):
        return False
    drive = path[0].upper() + ':\\'
    if drive not in _DRIVE_TYPES:
        try:
            import ctypes
            _DRIVE_TYPES[drive] = ctypes.windll.kernel32.GetDriveTypeW(drive) == 3     # DRIVE_FIXED
        except (AttributeError, OSError):
            _DRIVE_TYPES[drive] = os.name != 'nt'
    return _DRIVE_TYPES[drive]


_EXISTS: dict = {}
_ISFILE: dict = {}


def _exists_local(path: str) -> bool:
    """os.path.exists for a local path, remembered for this process (each check runs in its own child)."""
    if path not in _EXISTS:
        _EXISTS[path] = _local(path) and os.path.exists(path)
    return _EXISTS[path]


def _repositories(cwd, calls, cited=()) -> list[str]:
    """The repositories a commit id may belong to: the working directory's, those the turn's shell commands entered
    (`git -C`, `cd`, `Set-Location`, `Push-Location`), and those holding a path the message cites (at most 5)."""
    found = []
    candidates = [cwd] if cwd else []
    for call in calls:
        command = _command(call) or ''
        candidates += [a or b or c for a, b, c in CHDIR.findall(command)]
    candidates += list(cited)
    for start in candidates[:50]:
        if not isinstance(start, str) or not os.path.isabs(start) or not _local(start):
            continue
        here = os.path.abspath(start)
        while True:
            if _exists_local(os.path.join(here, '.git')):
                if here not in found:
                    found.append(here)
                break
            parent = os.path.dirname(here)
            if parent == here:
                break
            here = parent
        if len(found) >= 5:
            break
    return found


def _git_exe() -> str:
    """The real git.exe, not Git for Windows' cmd\\git.exe launcher: a launcher killed at its time limit leaves the
    real git holding the output pipes, and the wait for them has no limit (independent review, 2026-11-12)."""
    import shutil
    found = shutil.which('git') or 'git'
    if os.path.normcase(found).endswith(os.path.normcase(os.path.join('cmd', 'git.exe'))):
        root = os.path.dirname(os.path.dirname(found))
        for real in (os.path.join(root, 'mingw64', 'bin', 'git.exe'), os.path.join(root, 'bin', 'git.exe')):
            if os.path.exists(real):
                return real
    return found


def _resolves(repo: str, commit: str, deadline: float | None) -> bool | None:
    """True or False from `git rev-parse --verify`; None when it could not run in time."""
    limit = GIT_TIMEOUT if deadline is None else min(GIT_TIMEOUT, deadline - time.monotonic())
    if limit <= 0.05:
        return None
    try:
        done = subprocess.run([_git_exe(), '-C', repo, 'rev-parse', '--verify', '--quiet', commit + '^{commit}'],
                              capture_output=True, timeout=limit, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return None
    return done.returncode == 0


def cited_paths(text: str) -> list[str]:
    """Absolute Windows paths the final message cites, without line suffixes or trailing punctuation (E3)."""
    out = []
    for start, end, raw in _path_spans(text or ''):
        if GONE_CONTEXT.search((text or '')[max(0, start - 60):start]) or GONE_AFTER.search((text or '')[end:end + 40]):
            continue
        path = _clean(raw)
        if '%' in path or '<' in path or '*' in path or len(path) < 4:
            continue
        if path not in out:
            out.append(path)
    return out


def _path_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, path) of each absolute Windows path in `text`: quoted ones whole, bare ones read through spaces
    when only the longer reading exists, each end taken past a line suffix (`:12`, `#L3`)."""
    # A quoted span can be a whole command ("`C:\...\python.exe -I calc.py`", trial 2026-11-12: 4 false E3 holds):
    # when the whole span does not exist, its longest leading part that is a file is the command, and every other
    # absolute path in the span is checked too (review of 1b19c56).
    spans = []
    for m in QUOTED_PATH.finditer(text):
        spans.extend((m.start(), m.end(), p) for p in _command_paths(m.group(1)))
        if len(spans) >= MAX_PATHS:
            break
    spans = spans[:MAX_PATHS]
    blanked = QUOTED_PATH.sub(lambda m: ' ' * len(m.group(0)), text)
    for n, m in enumerate(BARE_PATH.finditer(blanked)):
        if n >= MAX_PATHS:
            break
        line_end = blanked.find('\n', m.start())
        path = _longest_reading(_clean(m.group(0)), blanked[m.start():line_end if line_end >= 0 else len(blanked)])
        end = max(m.end(), m.start() + len(path))
        tail = re.match(r'(?::\d+)+|#L\d+(?:-L?\d+)?', blanked[end:])
        spans.append((m.start(), end + (tail.end() if tail else 0), path))
    return sorted(spans)


def _command_paths(quoted: str) -> list[str]:
    """The paths a quoted span cites. The span itself when it exists or holds no space. Otherwise a command: the
    longest leading run of its words that is a file (its executable or script), else a first word with a file
    extension (a missing executable), each with the other absolute paths among its arguments. Otherwise a path with
    spaces that does not exist, cut before its first option, so the hold names the path, not its first word."""
    whole = _clean(quoted)
    if ' ' not in whole.strip() or not _local(whole) or _exists_local(whole):
        return [quoted]
    pieces = whole.split(' ')
    for n in range(min(len(pieces), 12) - 1, 0, -1):
        candidate = _clean(' '.join(pieces[:n]))
        if _isfile_local(candidate):
            return [candidate] + _argument_paths(' '.join(pieces[n:]))
    if re.search(r'\.[A-Za-z0-9]{1,8}$', pieces[0]):
        return [pieces[0]] + _argument_paths(' '.join(pieces[1:]))
    cut = next((i for i, p in enumerate(pieces) if i and p.startswith('-')), len(pieces))
    return [_clean(' '.join(pieces[:cut]))]


def _argument_paths(rest: str) -> list[str]:
    """The absolute paths among a command's arguments, each read through spaces when only that reading exists."""
    out = []
    for m in BARE_PATH.finditer(rest):
        path = _longest_reading(_clean(m.group(0)), rest[m.start():])
        if path not in out:
            out.append(path)
    return out[:MAX_PATHS]


def _isfile_local(path: str) -> bool:
    if path not in _ISFILE:
        _ISFILE[path] = _local(path) and os.path.isfile(path)
    return _ISFILE[path]


def _clean(raw: str) -> str:
    path = raw.strip().rstrip('.,;:)]}>!?`"\'')
    return PATH_TAIL.sub('', path).rstrip('.,;:)]}')


def _longest_reading(path: str, line: str) -> str:
    """A bare path is cut at its first space; when that reading does not exist, the longest reading through the
    following spaces of the same line that does exist (a folder name with spaces), else the cut one."""
    if not _local(path) or _exists_local(path):
        return path
    pieces = line[:1024].split(' ')
    for n in range(min(len(pieces), 12), 1, -1):
        candidate = _clean(' '.join(pieces[:n]))
        if len(candidate) > len(path) and _exists_local(candidate):
            return candidate
    return path


def _exists(path: str, text: str = '') -> bool:
    return _exists_local(path)


def cited_commits(text: str) -> list[str]:
    out = []
    for m in FIGURE.finditer(text or ''):
        if m.lastgroup == 'hex' and COMMIT_CONTEXT.search((text or '')[max(0, m.start() - 40):m.start()]):
            if m.group(0) not in out:
                out.append(m.group(0))
    return out


def evaluate(turn: dict, today: datetime.date | None = None, deadline: float | None = None,
             now: datetime.datetime | None = None) -> dict:
    """The evidence result of one turn: {'user', 'calls': [{'name', 'input', 'result'}], 'final', 'cwd'}. `now` is
    the stop's local time (default: the clock; replay passes the stop's own), used to tell planned times apart."""
    started = time.monotonic()
    if now is None and today is None:
        now = datetime.datetime.now()
    if not isinstance(turn, dict) or turn.get('unreadable'):
        reason = str(turn.get('reason') or 'unreadable') if isinstance(turn, dict) else 'unreadable'
        return {'version': VERSION, 'unreadable': True, 'reason': reason, 'would_hold': False, 'failed': [],
                'skipped_long_lines': int(turn.get('skipped_long_lines') or 0) if isinstance(turn, dict) else 0}
    final = str(turn.get('final') or '')
    calls = [c for c in (turn.get('calls') or []) if isinstance(c, dict)]
    texts = [str(turn.get('user') or '')] + [str(t) for t in (turn.get('context') or [])]
    for call in calls:
        args = call.get('input')
        texts.append(args if isinstance(args, str) else plain(args))
        texts.append(str(call.get('result') or '')[:MAX_RESULT])
    if sum(len(t) for t in texts) > MAX_SOURCE:      # keep the request and the newest inputs, at most MAX_SOURCE
        kept, room = [], MAX_SOURCE - len(texts[0])
        for text in reversed(texts[1:]):
            if len(text) > room:
                break
            kept.append(text)
            room -= len(text)
        texts = [texts[0]] + kept[::-1]
    sources = Sources(texts)
    found = figures(final, today, now)
    missing = [f for f in found if not sourced(f, sources)]
    # A figure dated beside it passes; one an earlier turn of the session read is "carried" (E1c), with that time.
    dated = [f for f in missing if DATED.search(final[max(0, f['start'] - 60):f['end'] + 60])]
    missing = [f for f in missing if f not in dated]
    # a sum of figures this turn read is computed from them, so it is sourced
    turn_texts = [t for t in texts if t][-SUM_SOURCES:]
    kept, unchecked = [], []
    for f in missing:
        if deadline is not None and deadline - time.monotonic() < EARLIER_MIN_SECONDS:
            # out of time before the sum was looked for: not checked, and like every other limit it does not hold
            # (review of 1b19c56); counted in the row as unchecked
            unchecked.append(f)
            continue
        if not any(_numbers_from(f, sources, t) for t in turn_texts):
            kept.append(f)
    missing = kept
    carried = []
    earlier = turn.get('earlier') if isinstance(turn.get('earlier'), dict) else None
    if missing and earlier and (earlier.get('end') or earlier.get('chunks')) and (
            deadline is None or deadline - time.monotonic() > EARLIER_MIN_SECONDS):
        # a Hermes turn brings its earlier inputs with it (read_hermes_turn); a Claude turn names where they are
        chunks = (earlier['chunks'] if isinstance(earlier.get('chunks'), list)
                  else earlier_inputs(earlier['path'], int(earlier['end'])))
        cache = {}
        for f in list(missing):
            hints = [n for n in f['numbers'] if len(n) >= 2] or [f['text']]
            for i in range(len(chunks) - 1, -1, -1):
                when, text = chunks[i]
                if not any(h.replace(',', '') in text.replace(',', '') for h in hints):
                    continue             # a cheap filter before building the chunk's sources
                if i not in cache:
                    cache[i] = Sources([text])
                if sourced(f, cache[i]):
                    carried.append((f['text'], when))
                    missing.remove(f)
                    break
            else:
                # a sum of figures an earlier turn read ("40 of 297" from 14 + 16 + 10, and 297): carried as well
                for i in range(len(chunks) - 1, max(-1, len(chunks) - 1 - SUM_SOURCES), -1):
                    when, text = chunks[i]
                    if i not in cache:
                        cache[i] = Sources([text])
                    merged = _Either(sources, cache[i])
                    if _numbers_from(f, merged, text):
                        carried.append((f['text'], when))
                        missing.remove(f)
                        break
            if deadline is not None and deadline - time.monotonic() < EARLIER_MIN_SECONDS / 2:
                break
    unsourced = [f['text'] for f in missing]
    kinds = [classify(c) for c in calls]
    changes = [i for i, k in enumerate(kinds) if k == 'change']
    claim, changed = completion_claim(final), bool(changes)
    looked_in_command = changed and reads_back(calls[changes[-1]])
    looked = changed and (looked_in_command or any(k == 'observe' for k in kinds[changes[-1] + 1:]))
    unread = unread_writes(calls) if claim and changed else []
    paths = [p for p in cited_paths(final) if _local(p)]          # a share or removable drive is not checked
    missing_paths = [p for p in paths if not _exists(p, final)]
    # an id the turn's own tool output showed is sourced (E1 covers it); only an id from nowhere is looked up
    commits = [c for c in cited_commits(final) if not sources.has_token(c, prefix=True)]
    repos = _repositories(turn.get('cwd'), calls, paths) if commits else []
    missing_ids, ids_checked = [], 0
    for commit in commits[:MAX_COMMITS]:
        answers = []
        for repo in repos:
            answers.append(_resolves(repo, commit, deadline))
            if answers[-1] is True:
                break
        if any(a is True for a in answers):
            ids_checked += 1
        elif answers and all(a is False for a in answers):
            ids_checked += 1
            missing_ids.append(commit)
    unfinished = unfinished_work(final)
    unfinished += [w for w in announced_wait(final, calls, turn.get('context') or []) if w not in unfinished]
    asked_unfinished = asked_not_done(turn.get('user') or '', calls)
    failed = (['E1'] if unsourced else []) + (['E1c'] if carried else []) + \
             (['E2'] if claim and changed and (not looked or unread) else []) + \
             (['E3'] if missing_paths or missing_ids else []) + \
             (['W1'] if unfinished else []) + \
             (['W1_asked'] if asked_unfinished else [])
    holding = [r for r in failed if r not in RECORD_ONLY]
    carried_items = [f'{text} @ {_clock(when)}' for text, when in carried]
    import hashlib                   # the key is taken from the whole items, before the stored lists are cut and masked
    # Keyed on the rules that hold only: a figure worded differently is never a new set of failures to hold again.
    key_parts = {'failed': sorted(holding), 'unfinished': sorted(unfinished),
                 'missing': sorted(missing_paths + missing_ids)}
    if unread:
        key_parts['unread'] = sorted(unread)
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
    return {'version': VERSION, 'unreadable': False, 'final_chars': len(final), 'calls': len(calls), 'key': key,
            'figures': len(found),
            'sourced': len(found) - len(unsourced) - len(carried) - len(dated) - len(unchecked),
            'unchecked_count': len(unchecked), 'unsourced_count': len(unsourced), 'unsourced': _cap(unsourced),
            'carried_count': len(carried), 'carried': _cap(carried_items), 'dated_count': len(dated),
            'claim': claim, 'changed': changed, 'looked_after': bool(looked),
            'looked_in_command': bool(looked_in_command),
            'last_change': change_target(calls[changes[-1]]) if changes else '',
            'paths_checked': len(paths), 'ids_checked': ids_checked, 'repositories': len(repos),
            'missing_paths': _cap(missing_paths), 'missing_ids': _cap(missing_ids), 'unread': [p[:400] for p in unread][:LIST_CAP],
            'failed': failed,
            'unfinished': _cap(unfinished), 'asked_unfinished': _cap(asked_unfinished), 'holding': holding,
            'would_hold': bool(holding), 'skipped_long_lines': int(turn.get('skipped_long_lines') or 0),
            'ms': round((time.monotonic() - started) * 1000)}


# The held turn's last message is the reply reviewers read: ask for the whole answer again, not only the
# check (agent-behavior, live trial 2026-11-25: the final message after a hold was just the check sentence).
CLOSING = 'Do that, then give your full answer again with what you saw; your next stop goes through.'

# Owner 2026-11-25: "Fix the fucking stop hook to actually account for work that is not done that produces tangible
# beneficial results". How a figure is worded (E1, E1c) is recorded and never holds a stop: in the 7 days to
# 2026-11-25 those two rules were 62 of 70 rule hits behind the 62 holds, each a model turn that changed nothing.
# Prose-heuristic W1_asked (asked_not_done) is also telemetry-only so normal replies aren't held; stops hold only for
# explicit unfinished prose (W1), a change never looked at (E2), a path or commit that does not exist (E3), and a
# stated result whose checks fail on the target (result_checks).
RECORD_ONLY = ('E1', 'E1c', 'W1_asked')


_FALLBACK_UNFINISHED = (
    re.compile(r"(?i)^\s*(?:[-*]\s*)?\*{0,2}(?:EXTERNAL BLOCKER|WAITS ON|BLOCKED ON)\*{0,2}\s*:"),
    re.compile(r"(?i)^\s*(?:[-*]\s*)?\*{0,2}Not done\*{0,2}\s*:\s*(?!(?:nothing|none|n/a)\b)\S+"),
    re.compile(r"(?i)\bwaits on the scheduled\b"),
    re.compile(r"(?i)\bNext\s+I(?:'ll| will)\s+\w+"),
    re.compile(r"(?i)\b(?:is|are)\s+not\s+(?:verified|done\s+yet)\b"),
)


def unfinished_work(final: str) -> list[str]:
    """The lines where the final message leaves the requested work undone, by the owner's registry patterns
    (checks.reports_unfinished, OR-01 / legacy OD-01), on the agent's own prose (no quotes or code; a blocker line is
    undone work like any other) and skipping owner-only acts. Falls back to built-in explicit offramp markers when the
    owner-rules/v3 register carries an empty `checks` object."""
    text = final or ''
    try:
        reg = _owner_registry()
        hits = [hit for rule, _did, r_hits in reg.final_message_violations(text)
                if rule == 'never_report_failure_to_complete' for hit in r_hits][:5]
        if hits:
            return hits
        has_reg_patterns = bool(getattr(reg, 'patterns', lambda _k: [])('reports_unfinished'))
        if has_reg_patterns:
            return []
        prose_text = reg.prose(text) if hasattr(reg, 'prose') else re.sub(r'```.*?```', '', text, flags=re.S)
    except Exception:
        prose_text = re.sub(r'```.*?```', '', text, flags=re.S)
    found: list[str] = []
    for raw_line in prose_text.splitlines():
        line = re.sub(r'"[^"]*"|`[^`]*`', '', raw_line).strip()
        if not line:
            continue
        for pat in _FALLBACK_UNFINISHED:
            m = pat.search(line)
            if m:
                snippet = line[:160]
                if snippet not in found:
                    found.append(snippet)
                break
        if len(found) >= 5:
            break
    return found


# "I'll ... when it finishes" is undone work unless the host will wake the agent for it. Claude Code reports a
# background run (run_in_background, Workflow, Agent, a started session) back to the agent when it ends, so a turn
# that ends waiting on one of those, still unreported, is let through. A wait on nothing this turn started, or on a
# scheduled run or timer, is held (W1). Replayed on 7 days of Claude turns to 2026-11-25: 16 such endings, 11 waiting
# on a run the host would report, 5 held (2 on a scheduled run, 3 on nothing), each followed by the owner objecting,
# e.g. "Again you are waiting a full fucking day to see if it works". (intent-sops kept this pattern out of the
# register for that reason: as plain text it matched mostly legitimate background waits.)
WAIT = re.compile(r"\b(I'll|I will) [^.\n\"]{0,80}\b(once|when) (it|this|that|they|the [\w-]+( [\w-]+)?) "
                  r"(finish(es)?|complete[sd]?|land[s]?|is done|are done)\b", re.I)
SCHEDULED = re.compile(r"\b(at \d{1,2}:\d{2}|tomorrow|tonight|next (scheduled )?run|scheduled run|timer|cron|"
                       r"\d{1,2}:\d{2} run)\b", re.I)
BACKGROUND_TOOLS = ('Workflow', 'Agent', 'Task', 'mcp__ccd_session__start_session',
                    'mcp__ccd_session__hand_off_to_session')
LAUNCH_ID = re.compile(r"(?:with ID:?|task[-_ ]?id[>:=\s\"]+|agentId[\"':\s]+)\s*([A-Za-z0-9_-]{6,})|(local_[0-9a-f-]{36})",
                       re.I)
NOTICE_ID = re.compile(r"<task-id>([^<]+)</task-id>")
SESSION_ID = re.compile(r"local_[0-9a-f-]{36}")


def announced_wait(final: str, calls, context) -> list[str]:
    """The lines where the final message waits for something to finish that the host will not report back."""
    try:
        reg = _owner_registry()
        lines = [l for l in reg.prose(final or '').splitlines() if not reg.owner_only_category(l)]
    except Exception:
        lines = re.sub(r'```.*?```', '', final or '', flags=re.S).splitlines()
    lines = [re.sub(r'"[^"]*"|`[^`]*`', '', l) for l in lines]
    hits = [m.group(0) for l in lines for m in [WAIT.search(l)] if m]
    if not hits:
        return []
    if any(SCHEDULED.search(l) for l in lines if WAIT.search(l)):
        return hits[:3]
    notified = set()
    for text in context or []:
        text = str(text)
        notified.update(m.strip() for m in NOTICE_ID.findall(text))
        if 'side-sessions-event' in text:
            notified.update(SESSION_ID.findall(text))
    for c in calls or []:
        inp = c.get('input') if isinstance(c.get('input'), dict) else {}
        if inp.get('run_in_background') is True or c.get('name') in BACKGROUND_TOOLS:
            m = LAUNCH_ID.search(str(c.get('result') or ''))
            launch = (m.group(1) or m.group(2)) if m else None
            if not launch or launch not in notified:
                return []                # a background run of this turn is still out: the host wakes the agent
    return hits[:3]


# --- W1 by the request: what the turn was asked to do, against what its calls did ----------------------------------
# Owner 2026-11-26: a session's assessment is inaccurate unless it is proven. The registry patterns above judge wording
# only: a turn that never restarted the gateway it was asked to restart went through when it said "I have not restarted
# it yet", "Next step: restart it", "I'll restart it after the run" or "Done, it is restarted" (live probe 2026-11-26,
# 4 of 6 undone endings passed). Here each act the request asks for needs a call this turn that could have done it:
# - an operational act (restart, deploy, send, commit, push, install, delete, build, schedule, ...) a call that acts
#   (not a read) and names it (restart / Restart-Service / schtasks for a restart, git push for a push);
# - an edit (fix, update, write, add, ...) a call that acts: an edit, a write, a script run, a tool that changes;
# - a look (show, verify, check, test, ...) any call.
# The final message's wording plays no part, so no phrasing of "not yet" or "done" changes the verdict.
ACT_EVIDENCE = {
    'restart': ('restart', 'reload', 'reboot', 'relaunch', 'recycle', 'stop-', 'start-', 'schtasks', 'scheduledtask',
                'taskkill', 'kill'),
    'deploy': ('deploy', 'checkout --detach', 'publish'),
    'install': ('install', 'pip ', 'npm ', 'winget', 'uv ', 'choco', 'setup'),
    'uninstall': ('uninstall', 'remove'),
    'commit': ('commit',),
    'push': ('push',),
    'merge': ('merge',),
    'send': ('send', 'reply', 'post', 'message', 'mail', 'forward', 'notify', 'notification'),
    'publish': ('publish', 'post', 'deploy', 'artifact', 'upload'),
    'delete': ('delete', 'remove', 'rm ', 'trash', 'recycle', 'del ', 'unlink', 'erase'),
    'build': ('build', 'compile', 'tauri', 'cargo', 'msbuild', 'make'),
    'start': ('start', 'launch', 'run', 'restart', 'enable', 'open'),
    'stop': ('stop', 'kill', 'terminate', 'close', 'disable', 'taskkill', 'end-'),
    'schedule': ('schedule', 'cron', 'schtasks', 'wakeup'),
    'revert': ('revert', 'rollback', 'roll back', 'reset', 'checkout', 'restore'),
    'upload': ('upload', 'put', 'post', 'push', 'publish'),
    'download': ('download', 'invoke-webrequest', 'iwr', 'curl', 'wget', 'fetch', 'save'),
}
ACT_ALIASES = {'reload': 'restart', 'reboot': 'restart', 'relaunch': 'restart', 'redeploy': 'deploy',
               'reinstall': 'install', 'email': 'send', 'post': 'publish', 'remove': 'delete', 'rebuild': 'build',
               'launch': 'start', 'kill': 'stop', 'close': 'stop', 'rollback': 'revert', 'pull': 'download'}
EDIT_ACTS = {'fix', 'repair', 'change', 'update', 'edit', 'rewrite', 'refactor', 'implement', 'add', 'write', 'rename',
             'create', 'patch', 'correct', 'adjust', 'set', 'configure', 'wire', 'pin', 're-pin', 'repin', 'bump',
             'upgrade', 'migrate', 'move', 'copy', 'replace', 'apply', 'convert', 'generate', 'enable', 'disable',
             'run', 'rerun', 're-run', 'execute', 'redo', 'retry', 'resolve', 'clean', 'cleanup', 'remove', 'delete',
             'restore', 'record', 'save', 'store', 'register', 'build', 'rebuild', 'make'}
# Replay of 931 real Claude turns (3 days to 2026-11-26): 'stop' and 'look' at the start of a clause were the owner's
# words about behaviour ("Stop lying", "STOP!!! LOOK AT what your resolution would do"), never a process to stop.
RUN_STATE_VERBS = {'stop', 'kill', 'close', 'start', 'launch'}
PROCESS_WORDS = re.compile(r"(?i)\b(?:gateway|server|service|process(?:es)?|task|job|daemon|worker|watcher|monitor|"
                           r"timer|cron|loop|session|app|container|vm|browser|tab|window|pid|run|build|scheduler|"
                           r"dispatcher|bridge|router|gate|hook|listener|port|instance|agent)s?\b")
# Under OD-48 agents use stored secure credentials when necessary, but "store them appropriately" after
# being shown a secret remained an ask the agent could decline when only a reminder.
CONDITIONAL_OBJECT = re.compile(r"(?i)\b(?:that|which) (?:are|is|were|have|has|pass|passes)\b|\bif (?:needed|any|"
                                r"necessary|they|it)\b|\bwhere (?:needed|possible)\b")
SECRETS = re.compile(r"(?i)\b(?:passwords?|passcodes?|credentials?|api keys?|secrets?)\b")
LOOK_ACTS = {'show', 'verify', 'check', 'confirm', 'prove', 'test', 'measure', 'review', 'read', 'find',
             'investigate', 'diagnose', 'audit', 'compare', 'list', 'search', 'inspect', 'open', 'load', 'trace',
             'reproduce', 'profile', 'benchmark', 'validate', 'count'}
# what may precede the verb of an asking clause
ASK_LEAD = re.compile(r"^(?:(?:and|then|also|so|but|now|just|first|next|finally|lastly|please|pls|kindly|ok(?:ay)?|"
                      r"go ahead and|i (?:want|need) you to|you (?:should|need to|must|have to)|make sure (?:to|you)|"
                      r"be sure to|can you|could you|would you|will you|let'?s|you can)\b[\s,]*)+", re.I)
ASK_SKIP = re.compile(r"^(?:don'?t|do not|never|no need|without|avoid|stop asking|if|unless|when|whenever|once|after|"
                      r"before|in case|should (?:i|we)|why|how|what|which|who|where|whether|is|are|was|were|does|do|"
                      r"did|has|have|had)\b", re.I)
ASK_OBJECT_END = re.compile(r"\b(?:so|so that|to|and|then|with|because|after|before|when|once|until|if|but|while)\b|[,:(]")
READ_HEADS = {'get-content', 'gc', 'cat', 'type', 'get-childitem', 'gci', 'ls', 'dir', 'select-string', 'sls',
              'get-item', 'gi', 'test-path', 'get-process', 'gps', 'get-ciminstance', 'get-wmiobject',
              'get-nettcpconnection', 'measure-object', 'select-object', 'where-object', 'sort-object', 'format-table',
              'format-list', 'out-string', 'write-output', 'write-host', 'echo', 'get-filehash', 'get-date',
              'resolve-path', 'rg', 'grep', 'findstr', 'head', 'tail', 'wc', 'get-itemproperty', 'get-scheduledtask',
              'get-service', 'get-acl', 'get-command', 'cd', 'set-location', 'sl', 'pushd', 'popd', 'sleep',
              'start-sleep'}


def _request_text(request: str) -> str:
    """The person's own asking text: tagged blocks (system reminders, pasted or relayed content), code, quoted text,
    quoted lines and URLs taken out; '' for a stop hook's own feedback."""
    text = str(request or '')
    # a hold's own feedback, an interruption, or a compaction summary (the earlier turns retold, not an ask)
    if re.match(r"\s*(?:Stop hook feedback|\[Request interrupted|This session is being continued from a previous)",
                text):
        return ''
    # a closing tag can carry the opening tag's attributes (`</pasted_content id="e962">`, replay 2026-11-04)
    text = re.sub(r"<([a-zA-Z][\w-]*)\b[^>]*>.*?</\1\b[^>]*>", ' ', text, flags=re.S)
    text = re.sub(r"```.*?```", ' ', text, flags=re.S)
    text = re.sub(r"`[^`\n]*`|\"[^\"\n]*\"|“[^”\n]*”", ' ', text)
    text = re.sub(r"(?m)^\s*>.*$", ' ', text)
    return re.sub(r"https?://\S+", ' ', text)


def requested_acts(request: str) -> list[tuple[str, str, str]]:
    """(kind, verb, what) for each act the request asks for: an asking clause that starts with an act verb, after any
    lead-in ("please", "can you", "and then"). Questions, conditions and negations ask for nothing."""
    out = []
    text_all = _request_text(request)
    for clause in re.split(r"[.!;\n]+|,\s*(?:and|then)\b|\band then\b|\bthen\b", text_all):
        clause = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", '', clause).replace('*', '').strip()
        if not clause or clause.rstrip().endswith('?') and not re.match(r"(?i)(can|could|would|will) you\b", clause):
            continue
        clause = ASK_LEAD.sub('', clause).strip()
        if not clause or ASK_SKIP.match(clause):
            continue
        m = re.match(r"([A-Za-z][A-Za-z-]*)\b\s*(.*)", clause)
        if not m:
            continue
        verb = m.group(1).lower()
        if verb in RUN_STATE_VERBS and not PROCESS_WORDS.search(m.group(2)[:80]):
            continue                     # "stop lying", "start with the tests": about behaviour, not a process
        if re.match(r"(?i)(?:show|tell|give) (?:me|us)\b", clause):
            continue                     # presenting something in the reply needs no call
        if CONDITIONAL_OBJECT.search(m.group(2)[:120]) or SECRETS.search(text_all):
            continue                     # "commit the changes that are finished"; credentials agents never handle
        if verb in ACT_EVIDENCE or verb in ACT_ALIASES:
            kind = 'act'
        elif verb in EDIT_ACTS:
            kind = 'edit'
        elif verb in LOOK_ACTS:
            kind = 'look'
        else:
            continue
        what = ASK_OBJECT_END.split(m.group(2), 1)[0].strip()
        what = ' '.join(what.split()[:6])
        if (verb, what) not in [(v, w) for _k, v, w in out]:
            out.append((kind, verb, what))
    return out[:12]


# the agent's own planning and tool loading: neither a look at the work nor the work
NOT_WORK = re.compile(r"^(?:TodoWrite|ToolSearch|Skill|AskUserQuestion|EnterPlanMode|ExitPlanMode|ListMcpResourcesTool)$|"
                      r"^mcp__ccd_turn__|mark_chapter$")


def _acts(call) -> bool:
    """A call that could have done an act: an edit of a real file, a shell command that is not only reads, or another
    tool that is not a read. Writing the agent's own notes or the stated result is not the work."""
    name = str(call.get('name') or '')
    if NOT_WORK.search(name) or name in OBSERVE_TOOLS:
        return False
    if name in CHANGE_TOOLS:
        return classify(call) == 'change'
    command = _command(call)
    if command is None:
        return classify(call) != 'observe'
    heads = []
    for seg in _segments(command):
        words = SHELL_QUOTED.sub(' ', seg).split()
        if not words:
            continue
        head = words[0].lower().lstrip('&(')
        if head == 'git' and len(words) >= 2:
            head = 'git ' + words[1].lower()
        heads.append(head)
    if not heads:
        return False
    if classify(call) == '':
        return False                     # only making the stated result's folder or file
    return not all(h in READ_HEADS or (h.startswith('git ') and h[4:] in READ_GIT) for h in heads)


def _call_text(call) -> str:
    args = call.get('input')
    body = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    return (str(call.get('name') or '') + ' ' + body).lower()


def asked_not_done(request: str, calls) -> list[str]:
    """The acts the request asked for that no call this turn could have done (W1, by the request)."""
    acts = requested_acts(request)
    if not acts:
        return []
    calls = [c for c in calls or [] if isinstance(c, dict) and not NOT_WORK.search(str(c.get('name') or ''))]
    acting = [c for c in calls if _acts(c)]
    texts = [_call_text(c) for c in acting]
    out = []
    for kind, verb, what in acts:
        if kind == 'look':
            done = bool(calls)
        elif kind == 'edit':
            done = bool(acting)
        else:
            words = ACT_EVIDENCE[ACT_ALIASES.get(verb, verb)]
            done = any(w in t for t in texts for w in words) or (verb in EDIT_ACTS and bool(acting))
        if not done:
            out.append(f"asked to {verb}{' ' + what if what else ''}, and no call this turn did it")
    return out[:5]


_REGISTRY_CACHE: list = []


def _owner_registry():
    """Optional registry module configured via HRE_REGISTRY_PATH, compiled in memory and kept while its file is
    unchanged. Raises FileNotFoundError when unconfigured or absent."""
    import importlib.util
    path = os.environ.get('HRE_REGISTRY_PATH') or ''
    if not path or not os.path.isfile(path):
        raise FileNotFoundError('HRE_REGISTRY_PATH is not configured or does not exist')
    info = os.stat(path)
    stamp = (path, info.st_mtime_ns, info.st_size)
    if _REGISTRY_CACHE and _REGISTRY_CACHE[0] == stamp:
        return _REGISTRY_CACHE[1]
    spec = importlib.util.spec_from_file_location('ai_gate_registry_stop', path)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(spec.loader.get_source(spec.name), path, 'exec'), mod.__dict__)
    _REGISTRY_CACHE[:] = [stamp, mod]
    return mod


def _is_sum(number: str, text: str) -> bool:
    """`number` (a whole number) is the sum of two or three whole numbers that one source states ("40" from 14, 16 and
    10): a figure computed from sourced figures (live row 2026-11-12, "40 of 297"). Bounded: SUM_TERMS numbers."""
    try:
        target = int(_canonical(number))
    except ValueError:
        return False
    if target < 10 or len(str(target)) > 12:
        return False
    # The parts must be stated together and named, as in "14 unsourced, 16 carried, 10 claims": on one line, within
    # SUM_WINDOW characters and SUM_GROUP numbers, each with a word beside it. Line numbers of a file read
    # ("  12\t...") are never parts: consecutive ones would sum to almost any figure (review of d5fc17f).
    found = _sum_terms(text)
    for i, (at, line, _) in enumerate(found):
        group = [v for pos, ln, v in found[i:i + SUM_GROUP] if ln == line and pos - at <= SUM_WINDOW
                 and 0 < v < target]
        for j, a in enumerate(group):
            for k in range(j + 1, len(group)):
                b = group[k]
                if a + b == target:
                    return True
                for c in group[k + 1:]:
                    if a + b + c == target:
                        return True
    return False


_SUM_CACHE: dict = {}
LABEL_BEFORE = re.compile(r"[A-Za-z][A-Za-z_-]*\s?[:=]?\s?$")
LABEL_AFTER = re.compile(r"^\s?[A-Za-z]")
LINE_NUMBER = re.compile(r"^\s*$")


def _sum_terms(text: str) -> list[tuple[int, int, int]]:
    """(position, line, value) of the named whole numbers of one source, computed once per text per check."""
    key = id(text)
    got = _SUM_CACHE.get(key)
    if got is not None and got[0] is text:
        return got[1]
    out, line, line_start = [], 0, 0
    for m in SOURCE_NUMBER.finditer(text):
        token = m.group(0)
        while True:                      # the line the number is on
            nl = text.find('\n', line_start)
            if nl == -1 or nl >= m.start():
                break
            line, line_start = line + 1, nl + 1
        if '.' in token or len(token) > 12 or (m.end() < len(text) and text[m.end()] in ',%'
                                                and text[m.end():m.end() + 2] != ', '):
            continue
        before, after = text[max(line_start, m.start() - 24):m.start()], text[m.end():m.end() + 3]
        if (before[-1:].isalpha() or after[:1].isalpha() or re.search(r'\d,$', before)):
            continue                     # part of a name ("row1", "x86") or of a thousands-formatted number
        if LINE_NUMBER.match(before) and after[:1] in ('\t', '→', ':', '|'):
            continue                     # a line number of a file read, not a stated figure
        if re.search(r'\.[A-Za-z0-9]{1,8}:$', before) or re.search(r'[\\/][^\s:\\/]+:$', before):
            continue                     # a grep line reference (`app.py:12:`), not a named figure (review of 1b19c56)
        if not (LABEL_BEFORE.search(before) or LABEL_AFTER.match(after)):
            continue
        out.append((m.start(), line, int(token)))
        if len(out) >= SUM_TERMS:
            break
    if len(_SUM_CACHE) > 400:
        _SUM_CACHE.clear()
    _SUM_CACHE[key] = (text, out)
    return out


def _numbers_from(figure: dict, sources: 'Sources', text: str) -> bool:
    """Every number of a whole-number figure is in `sources` or is a sum `text` states (not percentages)."""
    if figure['kind'] not in ('integer', 'pair', 'quantity') or not figure['numbers']:
        return False
    return all(sources.has_number(n) or ('.' not in n and _is_sum(n, text)) for n in figure['numbers'])


def _clock(when) -> str:
    """HH:MM local time of an epoch, or 'an earlier turn' when unknown."""
    try:
        return datetime.datetime.fromtimestamp(float(when)).strftime('%H:%M')
    except (TypeError, ValueError, OSError, OverflowError):
        return 'an earlier turn'


def hold_text(result: dict, closing: bool = True) -> str:
    """The direction given at a held stop, built only from `result`; '' when nothing failed. Each line names the next
    action for one failed rule (steer, not refuse), and the next stop goes through (CLOSING, left off when the
    result checks' directions follow: result_checks.hold_text puts it last)."""
    if not result or not result.get('would_hold'):
        return ''
    lines = []
    failed = [r for r in result.get('failed', []) if r not in RECORD_ONLY]
    if 'W1' in failed:
        # A declared blocker or wait line is an offramp, not a resolution; the hold asks for the work.
        lines.append('You left work undone: ' + '; '.join(result.get('unfinished') or []) + '. Resolve it now and show '
                     'the result on the live system: run the real entrypoint, cause the condition safely, and use the '
                     'accounts and authority you already have. Naming a blocker does not end the work.')
    if 'E1' in failed:
        lines.append('No source this turn for: ' + ', '.join(result.get('unsourced') or [])
                     + '. Read or run what shows each now, or remove it, or say it is from earlier and not re-checked.')
    if 'E1c' in failed:
        by_time = {}
        for item in result.get('carried') or []:
            text, _, when = item.rpartition(' @ ')
            by_time.setdefault(when, []).append(text)
        for when, items in by_time.items():
            lines.append(f'Read at {when}, not this turn: {", ".join(items)}. Read it again, or say it is as of {when}.')
    if 'E2' in failed and result.get('unread') and result.get('looked_after'):
        lines.append('You wrote ' + ', '.join(result['unread']) + ' and never read its content back (a size, line '
                     'count, hash or heading list is not its content). Read it or run it, then say what you saw.')
    elif 'E2' in failed:
        lines.append(f"You changed {result.get('last_change') or 'something'} and did not look at the result after it. "
                     'Read it, run it or load it, then say what you saw.')
    if 'C1' in failed:
        for item in result.get('delivery') or []:
            lines.append(f'You say "{item["text"]}", but nothing this turn looked at {item["target"]}. Look at it there '
                         'now (open the page, read the card or the remote) and say what you saw, or say it is not '
                         'checked.')
    if 'E3' in failed:
        for path in result.get('missing_paths') or []:
            lines.append(f'This path does not exist: {path}. Open its folder to find the right name, or correct it.')
        for commit in result.get('missing_ids') or []:
            lines.append(f'This commit id does not resolve here: {commit}. Check it with git log, or correct it.')
    if closing:
        lines.append(CLOSING)
    return '\n'.join(lines)


def failure_key(result: dict) -> str:
    """One stable key for a result's set of failures (which rules, which figures, which missing items): the key
    `evaluate` took from the whole items, else one from the stored (cut) lists."""
    import hashlib
    if isinstance(result.get('key'), str) and result.get('key'):
        return result['key']
    parts = {'failed': sorted(result.get('failed') or []), 'unsourced': sorted(result.get('unsourced') or []),
             'missing': sorted((result.get('missing_paths') or []) + (result.get('missing_ids') or []))}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode('utf-8')).hexdigest()


# --- the gate's turn reader --------------------------------------------------------------------------------------

def real_user(doc) -> bool:
    """A message the person typed (not a tool result, not a meta or system line): the turn boundary."""
    if doc.get('type') != 'user' or doc.get('isMeta'):
        return False
    content = (doc.get('message') or {}).get('content')
    return bool((isinstance(content, str) and content.strip() and not content.startswith('<')) or
                (isinstance(content, list) and any(isinstance(x, dict) and x.get('type') == 'text'
                                                   and not str(x.get('text', '')).startswith('<') for x in content)))


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(str(x.get('text', '')) for x in content if isinstance(x, dict) and x.get('type') == 'text')
    return ''


def read_claude_turn(path, end: int | None = None, max_scan: int = MAX_SCAN, max_line: int = MAX_LINE,
                     max_result: int = MAX_RESULT) -> dict:
    """The current turn of a Claude Code transcript: scanned backward from `end` (default: the end of the file) to
    the last real user message, at most `max_scan` bytes, never parsing a line longer than `max_line`, each tool
    result cut to `max_result` characters. {'unreadable': True, 'reason': ...} when it cannot be read whole."""
    def bad(reason, **extra):
        return {'unreadable': True, 'reason': reason, **extra}
    if not isinstance(path, str) or not os.path.isabs(path) or not path.endswith('.jsonl') or not _local(path):
        return bad('no_transcript')

    def scan(window):
        with open(path, 'rb') as source:
            source.seek(0, os.SEEK_END)
            size = source.tell() if end is None else min(end, source.tell())
            start = max(0, size - window)
            source.seek(start)
            data = source.read(size - start)
        lines = data.split(b'\n')
        offset = start
        if start > 0:
            offset += len(lines[0]) + 1
            lines = lines[1:]           # its start lies before the scanned window
        offsets = []
        for raw in lines:
            offsets.append(offset)
            offset += len(raw) + 1
        docs, skipped, boundary, at = [], 0, None, None
        for raw, line_at in zip(reversed(lines), reversed(offsets)):
            if not raw.strip():
                continue
            if len(raw) > max_line:
                skipped += 1
                continue
            try:
                doc = json.loads(raw.decode('utf-8', 'replace'))
            except (ValueError, RecursionError):
                continue
            if not isinstance(doc, dict) or doc.get('isSidechain'):
                continue
            if real_user(doc):
                boundary, at = doc, line_at
                break
            docs.append(doc)
        scan.boundary_at = at
        return docs, skipped, boundary, start

    # Read the tail in growing windows: most turns are found in the first 2 MiB of a file that can pass 300 MiB.
    try:
        for window in sorted({min(max_scan, 2 * 1024 * 1024), min(max_scan, 8 * 1024 * 1024), max_scan}):
            docs, skipped, boundary, start = scan(window)
            if boundary is not None or start == 0:
                break
    except OSError:
        return bad('unreadable_file')
    if boundary is None and start > 0:
        return bad('scan_limit', skipped_long_lines=skipped)
    if skipped:
        return bad('long_line', skipped_long_lines=skipped)
    docs.reverse()
    calls, by_id, context, texts_after, last_text, cwd = [], {}, [], [], '', None
    for doc in docs:
        if isinstance(doc.get('cwd'), str):
            cwd = doc['cwd']
        content = (doc.get('message') or {}).get('content')
        if doc.get('type') == 'assistant' and isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get('type') == 'tool_use':
                    call = {'name': str(item.get('name') or ''), 'input': item.get('input'), 'result': ''}
                    if isinstance(doc.get('timestamp'), str):
                        call['at'] = doc['timestamp']         # when it was made (an order verify's freshness)
                    calls.append(call)
                    if item.get('id'):
                        by_id[item['id']] = call
                    texts_after = []
                elif item.get('type') == 'text' and str(item.get('text', '')).strip():
                    last_text = str(item['text'])
                    texts_after.append(last_text)
        elif doc.get('type') == 'user':
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'tool_result':
                        call = by_id.get(item.get('tool_use_id'))
                        if call is not None:
                            call['result'] = _text_of(item.get('content'))[:max_result]
                    elif isinstance(item, dict) and item.get('type') == 'text':
                        context.append(str(item.get('text', ''))[:max_result])
            elif isinstance(content, str):
                context.append(content[:max_result])
    if boundary is not None and isinstance(boundary.get('cwd'), str) and cwd is None:
        cwd = boundary['cwd']
    user = _text_of((boundary or {}).get('message', {}).get('content')) if boundary else ''
    final = '\n'.join(texts_after) if texts_after else last_text
    return {'unreadable': False, 'user': user, 'calls': calls, 'final': final, 'context': context, 'cwd': cwd,
            'skipped_long_lines': 0, 'timestamp': (docs[-1].get('timestamp') if docs else None),
            'started': (boundary or {}).get('timestamp'),
            'earlier': {'path': path, 'end': scan.boundary_at} if scan.boundary_at else None}


def earlier_inputs(path: str, end: int, window: int = EARLIER_SCAN, max_line: int = MAX_LINE,
                   max_result: int = MAX_RESULT) -> list[tuple[float | None, str]]:
    """What earlier turns of the session read or ran, before byte `end`, at most `window` bytes back: (time, text) of
    each tool result, tool input and real user message, oldest first. The agent's own messages are not sources."""
    out = []
    try:
        with open(path, 'rb') as source:
            start = max(0, end - window)
            source.seek(start)
            data = source.read(end - start)
    except (OSError, ValueError):
        return out
    lines = data.split(b'\n')
    if start > 0:
        lines = lines[1:]
    for raw in lines:
        if not raw.strip() or len(raw) > max_line:
            continue
        try:
            doc = json.loads(raw.decode('utf-8', 'replace'))
        except (ValueError, RecursionError):
            continue
        if not isinstance(doc, dict) or doc.get('isSidechain'):
            continue
        when = _stamp(doc.get('timestamp'))
        content = (doc.get('message') or {}).get('content')
        if doc.get('type') == 'assistant' and isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'tool_use':
                    out.append((when, json.dumps(item.get('input'), ensure_ascii=False, default=str)[:max_result]))
        elif doc.get('type') == 'user':
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'tool_result':
                        out.append((when, _text_of(item.get('content'))[:max_result]))
            if real_user(doc):
                out.append((when, _text_of(content)[:max_result]))
    return out


# --- a Hermes turn (a profile's state.db) --------------------------------------------------------------------------
# The same record for a Hermes agent's stop (a Council seat, a Kanban worker). Found by replaying the check on 241 real
# Council turns (2026-11-13): the engine's own follow-on prompt (the summary call after the tool rounds, or a resume
# after compaction) belongs to the turn in flight, since read as a new turn it made 64 final messages look as if they
# had no tool call; a compaction summary is context, never the agent's message; and what earlier turns of the session
# read is offered as carried sources, as for a Claude turn.
#
# The first real seat stop the kernel recorded (2026-11-13 20:46, would hold on E1 and E1c) was judged on a fragment:
# the turn had been cut at a peer note Hermes put into the running turn, a compaction had stored the turn's rows a
# second time, and a stored tool result is JSON text, so a digest at the start of an output line ("\n8e5d163b…") read
# as the token "n8e5d163b…". Both "unsourced" figures and all three "carried" ones were in what that turn had read.
# So: the turn in flight is one agent run, and the host says when the run's first tool call was (its plugin sees every
# call with the run's id); Hermes's own marks (display_kind, and the openings of rows it stored without one) say which
# user-role rows it wrote inside a run; a compaction's copies keep their first timestamps, so the turn is every row
# from the opening row's time on, in time order, each call once; and stored results are read decoded.
HERMES_PREFIX = 'hermes:'            # a check target: hermes:<the profile's state.db>#<session id>[@<run's first call>]
HERMES_CONTINUES = ("You've reached the maximum number of tool-calling iterations",
                    'Continue from the compressed conversation context above', '[CONTEXT COMPACTION',
                    '[STILL IN PROGRESS', '[System:', '[Your active task list was preserved',
                    'Do not end the turn yet (', 'Do not hand this off yet (')
HERMES_INSIDE_KINDS = {'steer', 'result_steer', 'iteration_summary_request', 'hidden', 'model_switch',
                       'personality_switch'}
# A notice that can wake an idle agent or arrive inside a run: it opens a turn only when the host gave the run's time.
HERMES_WAKE_KINDS = {'process_complete', 'internal_notification', 'async_delegation_complete', 'kanban_notification'}
HERMES_WAKE = '[IMPORTANT: Background process'
HERMES_COMPACTION = '[CONTEXT COMPACTION'
HERMES_TOOLS = {'terminal': 'Bash', 'write_file': 'Write', 'patch': 'Edit', 'read_file': 'Read', 'search_files': 'Grep'}
# Hermes's other tools that look: a code run is a program run, which the rules read as a look (as `python script.py`
# is in a shell call), and the rest only read (the host's safety plugin never sends them to the gate). Any other tool
# whose name says it reads (OBSERVE_WORDS, BROWSER_WORDS) is a look too, as an MCP tool's is for a Claude turn.
# Measured 2026-11-13 over 24 h of every profile: execute_code was 1,093 of 7,820 calls (14.0%) and had no class, so a
# seat that wrote a file and read it back with a code run was a done claim with no look after the change.
HERMES_LOOKS = {'execute_code', 'kanban_show', 'kanban_attachments', 'skill_view', 'tool_describe', 'vision_analyze',
                'web_extract'}
HERMES_MAX_ROWS = 4000               # newest message rows of the session read
HERMES_EARLIER = 60                  # earlier inputs of the session offered as carried sources


def hermes_target(state_db, session_id, started=None) -> str:
    """`started`: when the host saw the first tool call of the run that is ending (epoch seconds), if it did."""
    when = _hermes_time(started) if type(started) in (int, float) else None
    return f'{HERMES_PREFIX}{state_db}#{session_id}' + (f'@{when:.3f}' if when and when > 0 else '')


def _hermes_parts(target):
    if not isinstance(target, str) or not target.startswith(HERMES_PREFIX) or '#' not in target:
        return None
    db, _, session = target[len(HERMES_PREFIX):].rpartition('#')
    started = None
    name, at, tail = session.rpartition('@')
    if at and name:
        try:
            started, session = float(tail), name
        except ValueError:
            started = None
    return (db, session, started) if db and session else None


def plain(value, limit: int = MAX_LINE) -> str:
    """A tool call's input or a stored result as the text it stands for: the strings of a JSON document unescaped, one
    `key: value` line per leaf, numbers as they were written. Serialized, a line break is the two characters `\\n`,
    which glue onto the token after them, so an id or a date at the start of a line was never found as a token."""
    if isinstance(value, str):
        head = value.lstrip()[:1]
        if head not in ('{', '[') or len(value) > limit:
            return value
        try:
            value = json.loads(value, parse_float=str, parse_int=str)
        except (ValueError, RecursionError):
            return value
    out = []

    def walk(node, key, depth):
        if isinstance(node, dict) and depth < 40:
            for k, v in node.items():
                walk(v, str(k), depth + 1)
        elif isinstance(node, (list, tuple)) and depth < 40:
            for v in node:
                walk(v, key, depth + 1)
        elif node is not None:
            out.append(f'{key}: {node}' if key else str(node))

    walk(value, '', 0)
    return '\n'.join(out)


def _hermes_call(item: dict):
    fn = item.get('function') if isinstance(item.get('function'), dict) else item
    name, args = str(fn.get('name') or ''), fn.get('arguments')
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {'raw': args}
    if not isinstance(args, dict):
        args = {'value': args}
    mapped = HERMES_TOOLS.get(name, name)
    if mapped in ('Write', 'Edit', 'Read') and 'file_path' not in args:
        args = {**args, 'file_path': str(args.get('path') or args.get('file') or '')}
    call = {'name': mapped, 'input': args, 'result': ''}
    if name in HERMES_LOOKS or (name not in HERMES_TOOLS and _words(name) & (OBSERVE_WORDS | BROWSER_WORDS)):
        call['class'] = 'observe'
    return call, item.get('id')


def _hermes_time(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 1000 if number > 1e11 else number


def _hermes_opens(kind, content: str, timed: bool) -> bool:
    """Whether a user-role row opens a run: a request, or (when the host gave the run's time) a notice that woke the
    agent. A row Hermes wrote inside a run (a steer, a restated request, a compaction summary, its own prompt) never
    does."""
    kind, opening = str(kind or ''), content.lstrip()
    if kind in HERMES_INSIDE_KINDS or opening.startswith(HERMES_CONTINUES):
        return False
    if kind in HERMES_WAKE_KINDS or opening.startswith(HERMES_WAKE):
        return timed
    return True


def _hermes_items(tool_calls) -> list:
    try:
        items = json.loads(tool_calls) if tool_calls else []
    except (ValueError, RecursionError):
        return []
    return [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []


def read_hermes_turn(state_db, session_id, final=None, max_result: int = MAX_RESULT,
                     max_rows: int = HERMES_MAX_ROWS, started=None, until=None) -> dict:
    """The turn in flight of one Hermes session, read-only from its profile's state.db, in read_claude_turn's shape.
    `final` is the message the stop hook holds: Hermes stores it only after the hook returns, so the caller sends it.
    `started` is when the host saw the run's first tool call: the turn opens at the last row that can open one at or
    before it (`turn_from` 'host'); without it, at the last such row (`turn_from` 'rows')."""
    def bad(reason):
        return {'unreadable': True, 'reason': reason, 'skipped_long_lines': 0}

    if os.path.basename(str(state_db)).lower() != 'state.db' or not os.path.isfile(state_db):
        return bad('no_state_db')
    try:
        con = sqlite3.connect('file:' + str(state_db).replace('\\', '/') + '?mode=ro', uri=True, timeout=2)
        try:
            kinds = any(row[1] == 'display_kind' for row in con.execute('PRAGMA table_info(messages)'))
            rows = con.execute('SELECT role, content, tool_calls, tool_call_id, timestamp, id, '
                               + ('display_kind' if kinds else 'NULL') + ' FROM messages '
                               'WHERE session_id = ? ORDER BY id DESC LIMIT ?', (str(session_id), int(max_rows))).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return bad('unreadable_db')
    rows.reverse()
    if type(until) in (int, float):
        rows = [r for r in rows if _hermes_time(r[4]) is None or _hermes_time(r[4]) <= until]
    started = _hermes_time(started) if type(started) in (int, float) else None

    def opening(timed):
        for i in range(len(rows) - 1, -1, -1):
            role, content, _calls, _call_id, when, _id, kind = rows[i]
            if role != 'user' or not _hermes_opens(kind, str(content or ''), timed):
                continue
            if timed and (_hermes_time(when) is None or _hermes_time(when) > started):
                continue
            return i
        return None

    start = opening(True) if started else None
    turn_from = 'host' if start is not None else 'rows'
    if start is None:
        start = opening(False)
    if start is None:
        return bad('no_user_row')
    begun = _hermes_time(rows[start][4])
    if begun is None:                    # no clock on the opening row: the rows stored after it, as they stand
        inside, before = rows[start + 1:], rows[:start]
    else:                                # a compaction's copies keep their first times, so time order is the turn's
        timed_rows = [r for i, r in enumerate(rows) if i != start and _hermes_time(r[4]) is not None]
        order = lambda r: (_hermes_time(r[4]), r[5])
        inside = sorted((r for r in timed_rows if _hermes_time(r[4]) >= begun), key=order)
        before = sorted((r for r in timed_rows if _hermes_time(r[4]) < begun), key=order)
    request = str(rows[start][1] or '')
    calls, by_id, context, noted, last_text, stamp = [], {}, [], {request}, '', rows[start][4]
    for role, content, tool_calls, call_id, when, _id, _kind in inside:
        content, stamp = str(content or ''), when or stamp
        if role == 'user':
            if content not in noted:     # a prompt Hermes put into the run; the request's own copy is not a second one
                noted.add(content)
                context.append(content[:max_result])
        elif role == 'assistant':
            for item in _hermes_items(tool_calls):
                call, call_key = _hermes_call(item)
                if call_key and call_key in by_id:
                    continue             # the same call, stored again by a compaction
                if _hermes_time(when) is not None:
                    call['at'] = _hermes_time(when)
                calls.append(call)
                if call_key:
                    by_id[call_key] = call
            if content.lstrip().startswith(HERMES_COMPACTION):
                if content not in noted:
                    noted.add(content)
                    context.append(content[:max_result])
            elif content.strip():
                last_text = content
        elif role == 'tool' and by_id.get(call_id) is not None:
            result = plain(content)[:max_result]
            if len(result) > len(by_id[call_id]['result']):      # a compaction's copy can be one line in its place
                by_id[call_id]['result'] = result
    chunks, seen = [], set()
    for role, content, tool_calls, call_id, when, _id, _kind in before:
        if role in ('tool', 'user') and content:
            chunk = plain(str(content))[:max_result]
        elif role == 'assistant' and tool_calls:
            chunk = '\n'.join(plain(_hermes_call(item)[0]['input']) for item in _hermes_items(tool_calls))[:max_result]
        else:
            continue
        key = (role, when, call_id, len(chunk), chunk[:200])
        if chunk and key not in seen:
            seen.add(key)
            chunks.append((_hermes_time(when), chunk))
    text = final if isinstance(final, str) and final.strip() else last_text
    if not text.strip():
        return bad('no_final')

    def iso(value):
        value = _hermes_time(value)
        return None if value is None else datetime.datetime.fromtimestamp(value, datetime.timezone.utc).isoformat()

    return {'unreadable': False, 'user': request, 'calls': calls, 'final': text, 'context': context,
            'cwd': None, 'skipped_long_lines': 0, 'timestamp': iso(stamp), 'started': iso(rows[start][4]),
            'turn_from': turn_from, 'earlier': {'chunks': chunks[-HERMES_EARLIER:]} if chunks else None}


def _stamp(value) -> float | None:
    try:
        return datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00')).timestamp()
    except (TypeError, ValueError):
        return None


def check_transcript(path, cwd=None, today=None, deadline=None, end=None, now=None, final=None,
                     spawn: bool = False) -> dict:
    """read_claude_turn then evaluate; the request's cwd wins over the transcript's. A readable turn's result also
    carries the stated result's checks (hre_harness/result_checks.py, its `result` section). A `hermes:` target
    (hermes_target) reads the turn from that profile's state.db, with `final` as the message the stop hook held."""
    hermes = _hermes_parts(path)
    turn = (read_hermes_turn(hermes[0], hermes[1], final=final, started=hermes[2]) if hermes
            else read_claude_turn(path, end=end))
    _mark('turn_read')
    if not turn.get('unreadable') and isinstance(cwd, str) and cwd:
        turn['cwd'] = cwd
    result = evaluate(turn, today=today, deadline=deadline, now=now)
    _mark('rules')
    if hermes and not result.get('unreadable'):
        result['turn_from'], result['turn_started'] = turn.get('turn_from'), turn.get('started')
    if not result.get('unreadable'):
        result_checks = _sibling('result_checks')
        # A Hermes agent is never asked to state its result (the note that asks is delivered by the Claude Code hooks),
        # so a Hermes turn is not held for a result file it was never told to write.
        result_checks.attach(result, turn, deadline,
                             skip=lambda path: bool(BOOKKEEPING.search(str(path).replace('/', '\\'))),
                             asked=not hermes, spawn=spawn)
        _mark('result_checks')
        # The claim check: which sentences of the final message assert a cause, live state or done with nothing this
        # turn read behind them (hre_harness/claim_check.py). A record beside the rules above; it holds nothing, and it
        # runs last, in the time they left.
        _sibling('claim_check').attach(result, turn, classify, reads_back,
                                       lambda value: value if isinstance(value, str) else plain(value),
                                       deadline, mask=_mask_text)
        _mark('claim_check')
        delivery = (result.get('claims') or {}).get('delivery') or []
        if delivery and not result.get('unreadable'):
            # C1: a delivery claimed on a named target nothing this turn looked at (claim_check.delivery_unbacked)
            import hashlib
            result['failed'] = list(result.get('failed') or []) + ['C1']
            result['holding'] = list(result.get('holding') or []) + ['C1']
            result['delivery'] = delivery
            result['would_hold'] = True
            result['key'] = hashlib.sha256(json.dumps({'key': result.get('key'), 'C1': sorted(
                d['text'] for d in delivery)}, sort_keys=True).encode()).hexdigest()
    return result


# The gate's child writes one line per finished phase to stderr ("phase <name> <epoch>"), so a check killed at its
# limit still says how far it got (bounded() reads what arrived). 2026-11-26: 3 of 179 live stops timed out at 9 s
# with no trace, while the same transcripts check in 0.7-1.5 s; the record could not tell a slow start from a slow phase.
_MARK_OUT = None


def _mark(name: str) -> None:
    global _MARK_OUT
    if _MARK_OUT is None:
        return
    try:
        _MARK_OUT.write(f'phase {name} {time.time():.3f}\n')
        _MARK_OUT.flush()
    except (OSError, ValueError):
        _MARK_OUT = None                 # stderr is gone: the check runs on without marks


def _phase_marks(raw, spawned: float) -> list:
    """[[phase, seconds after spawn], ...] from the child's stderr; [] when it never finished starting."""
    out = []
    for line in (raw or b'').decode('utf-8', 'replace').splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == 'phase':
            try:
                out.append([parts[1][:40], round(float(parts[2]) - spawned, 2)])
            except ValueError:
                continue
    return out[-12:]


def _sibling(name: str):
    """A module of this package, also when this file runs as a script in the gate's child process."""
    import importlib
    if __package__:
        return importlib.import_module('.' + name, __package__)
    import importlib.util
    import sys
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '.py')
    key = '_hre_sibling:' + os.path.normcase(path)      # by file, so two checkouts loaded side by side stay apart
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


def _mask_text(text: str) -> str:
    """A stored sentence with its long hex and digit runs cut, as _mask cuts a stored item."""
    text = re.sub(r'(?<![0-9A-Za-z])[0-9a-fA-F]{13,}(?![0-9A-Za-z])', lambda m: m.group(0)[:8] + '...', str(text))
    return re.sub(r'(?<![\d,])[\d,]{9,}(?![\d,])', lambda m: m.group(0)[:3] + '...', text)


# --- bounded runs for the gate -----------------------------------------------------------------------------------
# The hold path's whole limit; past it the stop is allowed (`timed_out`), so undone work goes unjudged. 3.0 timed out 13
# of 60 live stops 2026-11-25 13:00-14:10 under load, while the same check took 0.9 s idle; the hook's own budget is
# STOP_TIMEOUT 11 s (adapters/hooks/hreh_hook.py), so 9 s leaves 2 s for the post and the writer hold. At 6 s, 1 of 46
# stops after the slot fix still timed out under load (19:45:14); the check takes about 1 s idle (0.35 s of it process
# start and compile), so a timeout now needs a nine-fold slowdown. Owner 2026-11-25: every stop judged.
HOLD_TIMEOUT = 9.0
SHADOW_TIMEOUT = 20.0                # the record-only path's limit
_slots = threading.BoundedSemaphore(2)   # at most two checks run at once; another is dropped (`busy`), never queued


def _python() -> str:
    """This interpreter, as python.exe when the gate runs under pythonw.exe (whose child output can be lost)."""
    import sys
    exe = sys.executable or 'python'
    folder, name = os.path.split(exe)
    if name.lower() == 'pythonw.exe' and os.path.exists(os.path.join(folder, 'python.exe')):
        return os.path.join(folder, 'python.exe')
    return exe


def bounded(path, cwd=None, timeout: float | None = None, final: str | None = None,
            spawn: bool | None = None) -> tuple[str, dict | None]:
    """check_transcript in a hidden child process (this file run as a script, standard library only), killed at
    `timeout` (None: SHADOW_TIMEOUT): ('ok', result), ('timed_out', None), ('busy', None) when two checks already run,
    or ('error', {'error': ...}). A child, not a thread: the check's text scans cannot stall the gate's other
    requests (independent review of 62bbcef: a 32 MB turn held every other gate thread for seconds), and its memory
    is returned when it exits."""
    # The hold path waits for a slot inside its own budget (half of it at most) and runs with what is left; the record
    # path never waits. Dropping at once let 4 of 104 live stops through unjudged ('busy', 2026-11-25 14:16-16:52):
    # each Claude stop runs the check twice (record and hold), so two stops together filled both slots.
    started = time.monotonic()
    got = _slots.acquire(timeout=float(timeout) / 2) if timeout is not None else _slots.acquire(blocking=False)
    if not got:
        return 'busy', None
    try:
        limit = SHADOW_TIMEOUT if timeout is None else \
            max(float(timeout) - (time.monotonic() - started), min(float(timeout), 0.5))   # never above the asked limit
        # an absolute end (wall clock), so the child's own git cut-off counts its start-up too
        args = [_python(), '-I', '-B', os.path.abspath(__file__), f'--check={path}',
                f'--until={time.time() + max(0.2, limit - 0.3):.3f}']
        if isinstance(cwd, str) and cwd:
            args.append(f'--cwd={cwd}')
        if spawn if spawn is not None else timeout is not None:
            args.append('--order-spawn')         # a stop that can be held may start a work order's verify
        feed = {'stdin': subprocess.DEVNULL}
        if isinstance(final, str):
            args.append('--final-stdin')         # the held final message of a Hermes stop goes in on stdin
            feed = {'input': final.encode('utf-8', 'replace')}
        spawned, waited = time.time(), time.monotonic() - started
        try:
            # AboveNormal like the gate itself (a child gets Normal by default, not its parent's class): 7 of 41 live
            # stops 2026-11-25 22:05-22:20 timed out at 9 s while test suites and a build loaded the machine.
            done = subprocess.run(args, capture_output=True, timeout=limit,
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                                  | getattr(subprocess, 'ABOVE_NORMAL_PRIORITY_CLASS', 0), **feed)
        except subprocess.TimeoutExpired as exc:
            # what the killed child reached: no 'started' mark = it never finished starting (process start, imports)
            return 'timed_out', {'marks': _phase_marks(exc.stderr, spawned), 'limit_s': round(limit, 2),
                                 'slot_wait_s': round(waited, 2)}
        except OSError as exc:
            return 'error', {'error': type(exc).__name__}
        if done.returncode != 0:
            return 'error', {'error': f'exit {done.returncode}'}
        try:
            result = json.loads(done.stdout.decode('utf-8'))
        except ValueError:
            return 'error', {'error': 'bad output'}
        return ('ok', result) if isinstance(result, dict) else ('error', {'error': 'bad output'})
    finally:
        _slots.release()


def _main(argv=None) -> int:
    """`python stop_evidence.py --check=<transcript> [--cwd=<dir>] [--until=<epoch seconds>]`: one JSON result."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog='stop_evidence')
    ap.add_argument('--check', required=True)
    ap.add_argument('--cwd')
    ap.add_argument('--until', type=float)
    ap.add_argument('--final-stdin', action='store_true')
    ap.add_argument('--order-spawn', action='store_true')
    ap.add_argument('--hold-text', action='store_true')   # the hook's own check when the gate is down: add the text
    a = ap.parse_args(argv)
    deadline = None if a.until is None else time.monotonic() + (a.until - time.time())
    if a.until is not None:
        global _MARK_OUT
        _MARK_OUT = sys.stderr
        _mark('started')
        # a watchdog: if the gate that started this child is gone (restarted), the child still ends near its limit
        stop = threading.Timer(max(1.0, a.until - time.time() + 1.0), lambda: os._exit(3))
        stop.daemon = True
        stop.start()
    try:
        final = sys.stdin.buffer.read().decode('utf-8', 'replace') if a.final_stdin else None
        result = check_transcript(a.check, a.cwd, deadline=deadline, final=final, spawn=a.order_spawn)
    except Exception as exc:             # a check that fails is no hold; the record says which error
        result = {'version': VERSION, 'unreadable': True, 'reason': 'error:' + type(exc).__name__,
                  'would_hold': False, 'failed': []}
    if a.hold_text and result.get('would_hold'):
        import hashlib
        section = result.get('result') or {}
        parts = [hold_text(result, closing=False)] if result.get('holding') else []
        if section.get('would_hold'):
            parts += _sibling('result_checks').directions(section)
        parts = [p for p in parts if p]
        result['hold_text'] = '\n'.join(parts + [CLOSING]) if parts else ''
        failed = sorted(c.get('label', '') for c in section.get('checks') or [] if c.get('status') == 'failed') \
            if section.get('would_hold') else []
        result['fallback_key'] = hashlib.sha256(json.dumps({'key': result.get('key') if result.get('holding') else '',
                                                            'result': failed}).encode()).hexdigest()
        result['order_open'] = any(c.get('kind') == 'order_verify' and c.get('status') == 'failed'
                                   for c in section.get('checks') or []) and bool(section.get('would_hold'))
    sys.stdout.write(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
