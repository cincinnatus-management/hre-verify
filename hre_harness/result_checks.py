"""Result checks: the agent states the result of its turn as checks a program can run. No model is called anywhere.

The result file is `<cwd>\\.hre\\result.json`: {"result": "<one sentence>", "checks": [ ... ]}. Check kinds:
  file_exists (path)                     file_contains (path, text)       file_changed_since_turn_start (path)
  port_listening (port, on 127.0.0.1)    http_ok (url on localhost or 127.0.0.1, optional text in the body)
  git_commit_on_branch (branch[, repo])  the branch's tip was committed in this turn
  git_pushed (branch[, repo])            the branch equals its upstream
No command is executed for a check except hidden `git` reads (rev-parse, log). Relative paths resolve against the
working directory; a path outside it and outside the user's profile is refused (a schema error).

`evaluate(cwd, turn_start, changed_targets)` reads and validates the file (64 KiB, 20 checks at most) and evaluates
every check within 2 s in all (0.5 s each). `directions(section)` gives the texts that name the next action, built
only from that result; `NOTE` is the after-tool steering note; `resume_lines(cwd)` the session-start lines.
`TurnMarks` is the gate's per-session "first change of the turn" marker.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

VERSION = 1
MAX_BYTES = 64 * 1024
MAX_CHECKS = 20
TOTAL_LIMIT = 2.0
CHECK_LIMIT = 0.5
MAX_BODY = 1024 * 1024               # bytes of an http_ok body read at most
MAX_SCAN = 4 * 1024 * 1024           # bytes of a file read for file_contains at most
RESULT_REL = os.path.join('.hre', 'result.json')
CHANGE_TOOLS = ('Edit', 'Write', 'MultiEdit', 'NotebookEdit')
KINDS = {
    'file_exists': {'path': str},
    'file_contains': {'path': str, 'text': str},
    'file_changed_since_turn_start': {'path': str},
    'port_listening': {'port': int},
    'http_ok': {'url': str},
    'git_commit_on_branch': {'branch': str},
    'git_pushed': {'branch': str},
    'order_verify': {'system': str, 'item': str},
}
OPTIONAL = {'http_ok': {'text': str}, 'git_commit_on_branch': {'repo': str}, 'git_pushed': {'repo': str},
            'order_verify': {'outcomes': str}}
SCHEMA_LINE = ('{"result": "<one sentence>", "checks": [{"kind": "file_contains", "path": "...", "text": "..."}]}; '
               'kinds: file_exists(path), file_contains(path, text), file_changed_since_turn_start(path), '
               'port_listening(port), http_ok(url[, text]), git_commit_on_branch(branch), git_pushed(branch), '
               'order_verify(system, item)')
NOTE = ('Before you say it is done, look at the result itself (run it, open it or read it back).\n'
        'Optional: state it as checks in .hre\\result.json: ' + SCHEMA_LINE + '.')
BRANCH = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$')
HIDDEN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


# --- validation --------------------------------------------------------------------------------------------------

def _profile() -> str:
    return os.path.abspath(os.environ.get('USERPROFILE') or os.path.expanduser('~'))


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([os.path.normcase(path), os.path.normcase(root)]) == os.path.normcase(root)
    except ValueError:                   # another drive
        return False


def resolve(cwd: str, path: str) -> str:
    return os.path.abspath(path if os.path.isabs(path) else os.path.join(cwd, path))


_DRIVE_TYPES: dict = {}


def _local(path: str) -> bool:
    """A path on a fixed local drive (the same rule as stop_evidence._local; this module also runs alone, as the
    gate's child, so it keeps its own copy). Shares, mapped and removable drives are never touched."""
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


def _allowed(cwd: str, path: str) -> bool:
    return _local(path) and (_inside(path, os.path.abspath(cwd)) or _inside(path, _profile()))


def validate(doc, cwd: str) -> tuple[str, list[dict]]:
    """('', checks) or (the exact error, []). Each check is the agent's object plus its resolved 'where'."""
    if not isinstance(doc, dict):
        return 'the file must hold one JSON object: {"result": ..., "checks": [...]}', []
    if not isinstance(doc.get('result'), str) or not doc['result'].strip():
        return '"result" must be a non-empty sentence', []
    checks = doc.get('checks')
    if not isinstance(checks, list) or not checks:
        return '"checks" must be a non-empty list', []
    if len(checks) > MAX_CHECKS:
        return f'"checks" has {len(checks)} entries; at most {MAX_CHECKS} are read', []
    out = []
    for i, check in enumerate(checks):
        where = f'checks[{i}]'
        if not isinstance(check, dict):
            return f'{where} must be an object', []
        kind = check.get('kind')
        if not isinstance(kind, str) or kind not in KINDS:
            return f'{where}.kind {str(kind)[:40]!r} is not one of: ' + ', '.join(KINDS), []
        for field, kind_type in {**KINDS[kind], **OPTIONAL.get(kind, {})}.items():
            value = check.get(field)
            required = field in KINDS[kind]
            if value is None and not required:
                continue
            if type(value) is not kind_type or (kind_type is str and not value.strip()):
                return f'{where}.{field} is required for {kind} and must be ' + \
                    ('a whole number' if kind_type is int else 'non-empty text'), []
        item = dict(check)
        if kind == 'order_verify':
            for field in ('system', 'item'):
                if not ORDER_NAME.match(check[field]):
                    return f'{where}.{field} {check[field][:40]!r} is not a system or item name', []
            folder = resolve(cwd, check['outcomes']) if check.get('outcomes') else orders_home()
            if not _local(folder) or not _inside(folder, _profile()):
                return f'{where}.outcomes must be a folder inside the user profile', []
            item['target'] = folder
            out.append(item)
            continue
        if 'path' in KINDS[kind] or 'repo' in check:
            raw = check.get('path') if 'path' in KINDS[kind] else check.get('repo')
            if not isinstance(raw, str) or not raw.strip() or '\x00' in raw:
                field = 'path' if 'path' in KINDS[kind] else 'repo'
                return f'{where}.{field} must be non-empty text', []
            target = resolve(cwd, raw)
            if not _allowed(cwd, target):
                # One check on a share or outside the profile is not checked; the file's other checks still run
                # (live 2026-11-25: a whole result was refused, and the agent's only answer was to rewrite the file).
                field = 'path' if 'path' in KINDS[kind] else 'repo'
                item['refused'] = f'{field} is outside the working folder and the user profile (not checked here)'
            item['target'] = target
        if kind.startswith('git_'):
            if not BRANCH.match(check['branch']) or '..' in check['branch']:
                return f'{where}.branch {check["branch"][:40]!r} is not a branch name', []
            item['target'] = item.get('target') or os.path.abspath(cwd)
        if kind == 'port_listening' and not 0 < check['port'] < 65536:
            return f'{where}.port must be between 1 and 65535', []
        if kind == 'http_ok':
            try:
                parts = urllib.parse.urlsplit(check['url'])
                port = parts.port  # Parse/range-check the optional port before any execution.
                if port == 0:
                    raise ValueError('an explicit port must be between 1 and 65535')
            except ValueError:
                return f'{where}.url must be a valid http(s) URL on localhost or 127.0.0.1', []
            if parts.scheme not in ('http', 'https') or (parts.hostname or '') not in ('localhost', '127.0.0.1'):
                return f'{where}.url must be http(s) on localhost or 127.0.0.1', []
        out.append(item)
    return '', out


def label(check: dict) -> str:
    """A short name of a check, for the direction texts (never stored in the record)."""
    kind = check.get('kind')
    detail = {'port_listening': lambda c: str(c.get('port')), 'http_ok': lambda c: str(c.get('url')),
              'git_commit_on_branch': lambda c: str(c.get('branch')),
              'git_pushed': lambda c: str(c.get('branch')),
              'order_verify': lambda c: f'{c.get("system")} {c.get("item")}'}.get(
                  kind, lambda c: str(c.get('path')))(check)
    return f'{kind} {detail[:100]}'


# --- the checks ----------------------------------------------------------------------------------------------------

def git_exe() -> str:
    """The real git.exe. Git for Windows' cmd\\git.exe is a launcher: killing it at a time limit leaves the real git
    holding the output pipes, and the wait for them has no limit (independent review, 2026-11-12)."""
    import shutil
    found = shutil.which('git') or 'git'
    if os.path.normcase(found).endswith(os.path.normcase(os.path.join('cmd', 'git.exe'))):
        root = os.path.dirname(os.path.dirname(found))
        for real in (os.path.join(root, 'mingw64', 'bin', 'git.exe'), os.path.join(root, 'bin', 'git.exe')):
            if os.path.exists(real):
                return real
    return found


def _git(repo: str, args: list[str], limit: float) -> tuple[int | None, str]:
    """(exit code, stdout) of a hidden git read, or (None, why) when it could not run within `limit`."""
    if not _local(repo):
        return None, 'the repository folder is not on a local drive'
    if not os.path.isdir(repo):
        return None, 'the repository folder does not exist'
    try:
        done = subprocess.run([git_exe(), '-C', repo, *args], capture_output=True, timeout=max(0.05, limit),
                              stdin=subprocess.DEVNULL, creationflags=HIDDEN)
    except subprocess.TimeoutExpired:
        return None, 'time'
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f'git could not run ({type(exc).__name__})'
    return done.returncode, done.stdout.decode('utf-8', 'replace').strip()


def _run_check(check: dict, turn_start: float | None, limit: float) -> tuple[str, str]:
    """('passed'|'failed'|'could_not_check', reason) of one check."""
    kind, target = check['kind'], check.get('target')
    if kind == 'file_exists':
        return ('passed', '') if os.path.exists(target) else ('failed', 'the file does not exist')
    if kind == 'file_contains':
        if not os.path.isfile(target):
            return 'failed', 'the file does not exist'
        try:
            with open(target, 'rb') as fh:
                data = fh.read(MAX_SCAN)
        except OSError as exc:
            return 'could_not_check', f'the file could not be read ({type(exc).__name__})'
        want = check['text']
        if want in data.decode('utf-8', 'replace'):
            return 'passed', ''
        return 'failed', 'the text is not in the file' + (' (first 4 MiB read)' if len(data) >= MAX_SCAN else '')
    if kind == 'file_changed_since_turn_start':
        if turn_start is None:
            return 'could_not_check', 'the turn start is not known'
        try:
            changed = os.stat(target).st_mtime
        except FileNotFoundError:
            return 'failed', 'the file does not exist'
        except OSError as exc:
            return 'could_not_check', f'the file could not be read ({type(exc).__name__})'
        return ('passed', '') if changed >= turn_start else ('failed', 'the file was not changed in this turn')
    if kind == 'port_listening':
        try:
            with socket.create_connection(('127.0.0.1', check['port']), timeout=limit):
                return 'passed', ''
        except socket.timeout:           # a listening loopback socket accepts at once; Windows retries a closed one
            return 'failed', f'nothing answered on 127.0.0.1:{check["port"]} within {limit:.1f} s'
        except OSError:
            return 'failed', f'nothing listens on 127.0.0.1:{check["port"]}'
    if kind == 'http_ok':
        # Straight to 127.0.0.1 (a "localhost" URL is not resolved by name), one request, no redirect followed, and
        # one deadline for the whole answer (a slow sender is cut off, not waited on read by read).
        import http.client
        import ssl
        parts = urllib.parse.urlsplit(check['url'])
        end = time.monotonic() + limit
        try:
            if parts.scheme == 'https':
                conn = http.client.HTTPSConnection('127.0.0.1', parts.port or 443, timeout=limit,
                                                   context=ssl._create_unverified_context())
            else:
                conn = http.client.HTTPConnection('127.0.0.1', parts.port or 80, timeout=limit)
            try:
                try:                     # no connection on loopback means nothing listens: a failure, not time
                    socket.create_connection(('127.0.0.1', parts.port or (443 if parts.scheme == 'https' else 80)),
                                             timeout=limit).close()
                except (socket.timeout, TimeoutError, OSError):
                    return 'failed', f'nothing listens on 127.0.0.1:{parts.port or 80}'
                conn.request('GET', (parts.path or '/') + (f'?{parts.query}' if parts.query else ''),
                             headers={'Host': parts.netloc})
                resp = conn.getresponse()
                status, chunks, size = resp.status, [], 0
                while size < MAX_BODY:
                    if time.monotonic() > end:
                        return 'could_not_check', 'time'
                    chunk = resp.read1(min(65536, MAX_BODY - size)) if hasattr(resp, 'read1') else resp.read(65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    size += len(chunk)
                body = b''.join(chunks)
            finally:
                conn.close()
        except (socket.timeout, TimeoutError):
            return 'could_not_check', 'time'
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return 'failed', f'the page did not answer ({type(exc).__name__})'
        if not 200 <= status < 400:
            return 'failed', f'the page answered {status}'
        if check.get('text') and check['text'] not in body.decode('utf-8', 'replace'):
            return 'failed', 'the page does not contain the text'
        return 'passed', ''
    if kind == 'git_commit_on_branch':
        if turn_start is None:
            return 'could_not_check', 'the turn start is not known'
        code, out = _git(target, ['log', '-1', '--format=%ct', 'refs/heads/' + check['branch'], '--'], limit)
        if code is None:
            return 'could_not_check', out
        if code != 0 or not out.isdigit():
            return 'failed', f'there is no branch {check["branch"]} here'
        return ('passed', '') if int(out) >= int(turn_start) else \
            ('failed', f'the tip of {check["branch"]} was not committed in this turn')
    if kind == 'git_pushed':
        code, out = _git(target, ['rev-parse', 'refs/heads/' + check['branch'], check['branch'] + '@{upstream}'],
                         limit)
        if code is None:
            return 'could_not_check', out
        heads = out.split()
        if code != 0 or len(heads) != 2:
            missing = _git(target, ['rev-parse', '--verify', '--quiet', 'refs/heads/' + check['branch']], limit)[0]
            if missing not in (0, None):
                return 'failed', f'there is no branch {check["branch"]} here'
            return 'failed', f'{check["branch"]} has no upstream'
        return ('passed', '') if heads[0] == heads[1] else ('failed', f'{check["branch"]} differs from its upstream')
    return 'could_not_check', 'unknown kind'


# --- order_verify: the session's own work order -----------------------------------------------------------------------
# A work order (~\.hreh\outcomes\_orders\<cluster>\<system>--<item>.md) is done when
# `outcome_watch.py --verify <system> <item>` prints VERIFY PASS. That verify takes 10-50 s (it re-checks the whole
# system, measured 2026-11-25: sops 11.6 s, hre 49 s), longer than any stop may wait, so it runs in a hidden runner of
# its own that writes its result to ~\.hreh\order-verify\<key>.slot<N>.json. A stop uses the newest run that started
# after the turn's last change (anything but a read, or the verify itself); with none, a hold stop starts one and waits
# for it up to ORDER_WAIT, and a run still going at the deadline holds as "still running" (the agent runs the verify
# itself, and its next stop finds the runner's result). A failing verify is released by the order's own receipt when it
# honestly says the rest is owner- or clock-bound: result blocked-owner (blocked-clock) with a named blocker, on an
# order whose Disposition is owner (clock). Shadow stops only read: they never start a run and never wait.
ORDER_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
ORDER_WAIT = 6.0                     # seconds a hold stop waits for a run, inside the stop check's own budget
ORDER_RUN_LIMIT = 600                # a verify run is cut off after this (outcome_watch's checks are capped at 300 s each)
ORDER_FRESH = 1800                   # a run older than this is never used
ORDER_SLOTS = 4                      # rotating result files per order (overwritten in place, never deleted)
ORDER_READS = {'Read', 'Grep', 'Glob', 'BashOutput', 'TaskOutput', 'Monitor', 'WebFetch', 'WebSearch', 'ToolSearch',
               'TodoWrite', 'LS', 'NotebookRead'}
VERIFY_RUN = re.compile(r'(?i)outcome_watch\.py["\']?\s+--verify\b')


def orders_home() -> str:
    return os.path.join(_profile(), '.hreh', 'outcomes')


def _order_cache() -> str:
    return os.environ.get('HREH_ORDER_VERIFY_CACHE') or os.path.join(_profile(), '.hreh', 'order-verify')


def _verify_python() -> str:
    pinned = os.path.join(_profile(), 'AppData', 'Local', 'Programs', 'Python', 'Python314', 'python.exe')
    if os.path.isfile(pinned):
        return pinned
    import sys
    return sys.executable


def order_command(system: str, item: str) -> list[str]:
    script = os.environ.get('HRE_ORDER_VERIFY_SCRIPT') or ''
    if not script:
        return []
    return [_verify_python(), '-I', script, '--verify', system, item]


def order_hint(check: dict) -> str:
    """The verify as the agent can run it itself (with the outcomes folder the check names, when it is not the
    default one)."""
    # forward slashes and no quotes (these paths hold no spaces): the same line runs in PowerShell and in the bash a
    # Hermes terminal uses (live 2026-11-25 22:58: the PowerShell form failed in Hermes's bash twice)
    argv = [a.replace('\\', '/') for a in order_command(check['system'], check['item'])]
    cmd = ' '.join(argv)
    target = check.get('target') or orders_home()
    if os.path.normcase(os.path.abspath(target)) != os.path.normcase(orders_home()):
        cmd += f" (with the environment variable OUTCOME_WATCH_OUTCOMES set to {target.replace(chr(92), '/')})"
    return cmd


def _order_key(system: str, item: str, outcomes: str) -> str:
    key = f'{system}--{item}'
    if os.path.normcase(os.path.abspath(outcomes)) != os.path.normcase(orders_home()):
        key += '-' + hashlib.sha256(os.path.normcase(os.path.abspath(outcomes)).encode()).hexdigest()[:8]
    return key


def _read_json(path: str):
    for attempt in range(6):
        try:
            with open(path, 'rb') as fh:
                return json.loads(fh.read(256 * 1024).decode('utf-8-sig'))
        except PermissionError:
            if attempt == 5:
                return None
            time.sleep(0.02)
        except (OSError, ValueError):
            return None


def _write_json(path: str, doc) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp-{os.getpid()}-{threading.get_ident()}'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02)


def order_runs(key: str) -> list[dict]:
    out = []
    for n in range(ORDER_SLOTS):
        doc = _read_json(os.path.join(_order_cache(), f'{key}.slot{n}.json'))
        if isinstance(doc, dict) and isinstance(doc.get('started'), (int, float)):
            out.append({**doc, 'slot': n})
    return out


def _order_spawn(system: str, item: str, outcomes: str, key: str, runs: list[dict]) -> dict | None:
    """Start one hidden runner for this order in a free slot (else the oldest one) and return its start record."""
    import sys
    used = {r['slot']: r for r in runs}
    free = [n for n in range(ORDER_SLOTS) if n not in used]
    slot = free[0] if free else min(used.values(), key=lambda r: r['started'])['slot']
    path = os.path.join(_order_cache(), f'{key}.slot{slot}.json')
    record = {'system': system, 'item': item, 'outcomes': outcomes, 'started': time.time(), 'finished': None,
              'spawned_by': os.getpid()}
    try:
        _write_json(path, record)
        args = [sys.executable, '-I', '-B', os.path.abspath(__file__), f'--order-verify={system}', f'--item={item}',
                f'--slot={path}', f'--outcomes={outcomes}', f'--started={record["started"]:.3f}']
        flags = HIDDEN | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=flags, close_fds=True)
    except OSError:
        return None
    return {**record, 'slot': slot}


def run_order_verify(system: str, item: str, slot: str, outcomes: str, started: float) -> dict:
    """The runner: one verify, its result written to `slot` (atomically, in place)."""
    env = dict(os.environ)
    if os.path.normcase(os.path.abspath(outcomes)) != os.path.normcase(orders_home()):
        env['OUTCOME_WATCH_OUTCOMES'] = outcomes
    env['OUTCOME_WATCH_NO_HEALTH'] = '1'
    record = {'system': system, 'item': item, 'outcomes': outcomes, 'started': started, 'pid': os.getpid(),
              'finished': None}
    _write_json(slot, record)
    cmd = order_command(system, item)
    if not cmd:
        record.update(exit=None, passed=False, tail=['HRE_ORDER_VERIFY_SCRIPT is not configured'])
        record['finished'] = time.time()
        _write_json(slot, record)
        return record
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=ORDER_RUN_LIMIT, env=env,
                              stdin=subprocess.DEVNULL, creationflags=HIDDEN)
        text = done.stdout.decode('utf-8', 'replace')
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        record.update(exit=done.returncode, passed=done.returncode == 0 and 'VERIFY PASS' in text, tail=lines[-8:])
    except subprocess.TimeoutExpired:
        record.update(exit=None, passed=False, tail=[f'the verify did not finish within {ORDER_RUN_LIMIT} s'])
    except OSError as exc:
        record.update(exit=None, passed=False, tail=[f'the verify could not start ({type(exc).__name__})'])
    record['finished'] = time.time()
    _write_json(slot, record)
    return record


def order_receipt(system: str, item: str, outcomes: str) -> dict:
    """The order's receipt and Disposition: {'release': bool, 'why': str}. Released only when the receipt says
    blocked-owner or blocked-clock, names its blocker, and the order's own Disposition is that same kind."""
    import glob
    base = os.path.join(outcomes, '_orders')
    receipts = sorted(glob.glob(os.path.join(base, '*', f'{system}--{item}.receipt.json')),
                      key=lambda p: os.stat(p).st_mtime, reverse=True)
    if not receipts:
        return {'release': False, 'why': 'no receipt beside the order'}
    doc = _read_json(receipts[0])
    result = str((doc or {}).get('result') or '')
    blocker = (doc or {}).get('blocker')
    named = bool(blocker) and len(json.dumps(blocker, ensure_ascii=False)) >= 12
    if result not in ('blocked-owner', 'blocked-clock'):
        return {'release': False, 'why': f'its receipt says {result or "nothing"}'}
    if not named:
        return {'release': False, 'why': f'its receipt says {result} but names no blocker'}
    order = os.path.join(os.path.dirname(receipts[0]), f'{system}--{item}.md')
    disposition = ''
    try:
        with open(order, encoding='utf-8', errors='replace') as fh:
            m = re.search(r'(?im)^-\s*Disposition:\s*(\w+)', fh.read(64 * 1024))
            disposition = m.group(1).lower() if m else ''
    except OSError:
        disposition = ''
    if disposition and disposition != result.split('-', 1)[1]:
        return {'release': False, 'why': f'its receipt says {result} but the order\'s Disposition is {disposition}'}
    text = blocker if isinstance(blocker, str) else json.dumps(blocker, ensure_ascii=False)
    return {'release': True, 'why': f'its receipt says {result}: {text[:200]}'}


def _order_verdict(check: dict, run: dict) -> tuple[str, str]:
    if run.get('passed'):
        return 'passed', ''
    receipt = order_receipt(check['system'], check['item'], check['target'])
    if receipt['release']:
        return 'passed', 'released: ' + receipt['why']
    tail = '; '.join(str(x) for x in (run.get('tail') or [])[-3:])[:400]
    return 'failed', f'its verify fails ({tail}); see it with: {order_hint(check)}'


def order_check(check: dict, since: float, budget: float, spawn: bool) -> dict:
    """{'status', 'reason', 'run'} for one order_verify check (see the block comment above)."""
    key = _order_key(check['system'], check['item'], check['target'])
    end = time.monotonic() + max(0.0, budget)
    spawned = False
    spawned_at = 0.0
    while True:
        now = time.time()
        runs = order_runs(key)
        current = [r for r in runs if r['started'] >= since - 0.5 and now - r['started'] < ORDER_FRESH]
        done = [r for r in current if r.get('finished')]
        if done:
            run = max(done, key=lambda r: r['started'])
            status, reason = _order_verdict(check, run)
            return {'status': status, 'reason': reason, 'run': {'started': run['started'], 'secs': round(
                run['finished'] - run['started'], 1), 'passed': bool(run.get('passed')), 'spawned': spawned}}
        running = [r for r in current if now - r['started'] < ORDER_RUN_LIMIT + 30]
        if not running:
            if not spawn:
                return {'status': 'could_not_check', 'reason': 'no verify run since the last change (recorded only)'}
            if spawned:
                # On Windows, a concurrent os.replace of the slot file by the child can briefly hide it.
                if time.monotonic() - spawned_at < 2.0 and time.monotonic() < end:
                    time.sleep(0.05)
                    continue
                return {'status': 'could_not_check', 'reason': 'the verify runner could not start'}
            if _order_spawn(check['system'], check['item'], check['target'], key, runs) is None:
                return {'status': 'could_not_check', 'reason': 'the verify runner could not start'}
            spawned = True
            spawned_at = time.monotonic()
            continue
        if time.monotonic() >= end:
            first = min(running, key=lambda r: r['started'])
            last = [r for r in runs if r.get('finished')]
            took = (f' (its last run took {round(max(last, key=lambda r: r["started"])["finished"] - max(last, key=lambda r: r["started"])["started"])} s)'
                    if last else '')
            return {'status': 'failed', 'pending': True,
                    'reason': f'its verify has been running for {round(now - first["started"])} s since your last '
                              f'change{took}; run it yourself now ({order_hint(check)}) and act on what it prints',
                    'run': {'started': first['started'], 'spawned': spawned}}
        time.sleep(min(0.25, max(0.01, end - time.monotonic())))


def _verify_only(command: str) -> bool:
    """A shell command that only runs a work order's verify (its output may be piped to a selector)."""
    if not command or not VERIFY_RUN.search(command):
        return False
    # leading environment settings, PowerShell ($env:X='..';) or POSIX (export X='..'; / X='..' cmd / set X=..&&),
    # as an agent sets OUTCOME_WATCH_OUTCOMES (a live Hermes agent 2026-11-25 22:59 wrote `export X='...'; python ...`,
    # which counted as a change and restarted the verify at every stop)
    value = r'(?:\'[^\']*\'|"[^"]*"|[^\s;&|]+)'
    rest = re.sub(r'^(?:\s*(?:\$[\w:]+\s*=\s*' + value + r'|export\s+\w+=' + value + r'|set\s+\w+=[^&;|]*)\s*(?:;|&&))+',
                  ' ', command.replace('2>&1', ' '))
    rest = re.sub(r'^\s*(?:\w+=' + value + r'\s+)+', ' ', rest)
    rest = re.sub(r'(?i)\bcd\s+(?:\'[^\']*\'|"[^"]*"|\S+)\s*(?:;|&&)', ' ', rest)
    parts = rest.split('|')
    if re.search(r'[;>]|&&|\n', parts[0]):
        return False
    return all(re.match(r'(?i)\s*(select-object|select|out-string|select-string|findstr|more)\b', p) for p in parts[1:])


def last_change_at(calls) -> float | None:
    """When this turn last did anything but read: the newest call with a time ('at') that is not a read, a Hermes
    observation, or a run of the work order's verify itself."""
    newest = None
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        at = _epoch(call.get('at'))
        if at is None:
            continue
        name = str(call.get('name') or '')
        args = call.get('input') if isinstance(call.get('input'), dict) else {}
        command = str(args.get('command') or args.get('cmd') or '')
        if name in ORDER_READS or call.get('class') == 'observe' or name.startswith('mcp__ccd_turn__') or \
                _verify_only(command):
            continue
        newest = at if newest is None else max(newest, at)
    return newest


def _related(check: dict, targets: list[str]) -> bool | None:
    """Whether a check refers to something this turn changed; None when it cannot say (ports, pages)."""
    kind, target = check['kind'], check.get('target')
    if kind in ('port_listening', 'http_ok', 'order_verify') or not target:
        return None
    if kind.startswith('git_'):
        return any(_inside(t, target) for t in targets)
    return any(os.path.normcase(t) == os.path.normcase(target) or _inside(t, target) for t in targets)


def changed_targets(calls, cwd: str | None, skip=None) -> list[str]:
    """The absolute paths of this turn's Edit, Write, MultiEdit and NotebookEdit calls (in order, unique). `skip`
    (a path -> bool) leaves out the agent's own bookkeeping (stop_evidence.BOOKKEEPING: memory notes, scratchpads,
    hand-over notes), the same paths the look-after-change rule does not count."""
    out = []
    for call in calls or []:
        if not isinstance(call, dict) or call.get('name') not in CHANGE_TOOLS:
            continue
        args = call.get('input') if isinstance(call.get('input'), dict) else {}
        path = args.get('file_path') or args.get('notebook_path') or args.get('path')
        if isinstance(path, str) and path:
            path = resolve(cwd or os.getcwd(), path)
            if os.path.basename(os.path.dirname(path)).lower() == '.hre':
                continue                 # writing the stated result itself is not a change it must account for
            if skip is not None and skip(path):
                continue
            if path not in out:
                out.append(path)
        elif not isinstance(path, str):
            out.append('')               # a change with no path still counts as a change
    return out


def result_path(cwd: str) -> str:
    return os.path.join(os.path.abspath(cwd), RESULT_REL)


RESULT_NAME = re.compile(r'(?i)(?:^|[\\/\s"\'`=(])\.hre[\\/]result\.json')
WRITES = re.compile(r'(?i)\b(?:set-content|out-file|add-content|new-item|copy-item|move-item|tee-object|write_text|'
                    r'writealltext|json\.dump|open\([^)]*[\'"][wa]\+?[\'"])')
REDIRECT = re.compile(r'(?i)>{1,2}\s*["\']?[^\s"\';|]*\.hre[\\/]result\.json')
STATEMENT = re.compile(r'[;\n|]|&&')


def _writes_result(text: str) -> bool:
    """One shell statement that names a .hre\\result.json and writes it: a write command in that statement, or a
    redirect into that path. A '>' elsewhere (an e-mail trailer, 2>&1) or a mention in a message is not a write."""
    for stmt in STATEMENT.split(text[:200000]):
        if RESULT_NAME.search(stmt) and (WRITES.search(stmt) or REDIRECT.search(stmt)):
            return True
    return False


def wrote_result(calls, cwd) -> bool:
    """Whether this turn wrote `<cwd>\\.hre\\result.json`: an Edit/Write/MultiEdit of that file, or a shell command
    that both names a `.hre\\result.json` and writes (Set-Content, Out-File, a redirect, json.dump, ...). Naming it
    alone is not writing it (live 2026-11-25 14:2x: a commit message that mentioned the file made another session's
    stale result this turn's own). A file in a folder several sessions share is another session's statement unless
    this turn wrote it."""
    if not isinstance(cwd, str) or not cwd:
        return False
    target = os.path.normcase(result_path(cwd))
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        args = call.get('input') if isinstance(call.get('input'), dict) else {}
        if call.get('name') in CHANGE_TOOLS:
            path = args.get('file_path') or args.get('notebook_path') or args.get('path')
            if isinstance(path, str) and path and os.path.normcase(resolve(cwd, path)) == target:
                return True
            continue
        for value in args.values():
            if isinstance(value, str) and _writes_result(value):
                return True
    return False


def evaluate(cwd, turn_start, changed, total: float = TOTAL_LIMIT, per_check: float = CHECK_LIMIT,
             owned: bool | None = None, order: dict | None = None) -> dict:
    """The result section of one stop. `turn_start` is epoch seconds or None; `changed` this turn's change paths;
    `owned` whether this turn wrote the file (None: not known, the file's time alone decides). `order` is how the
    order_verify checks run: {'last_change': epoch or None, 'budget': seconds they may wait, 'spawn': bool}
    (None: they only read the runner's results)."""
    started = time.monotonic()
    changed = [c for c in (changed or [])]
    section = {'version': VERSION, 'present': False, 'declared': False, 'schema_error': '', 'changed': len(changed),
               'checks': [], 'passed': 0, 'failed': 0, 'could_not_check': 0, 'unrelated': 0, 'failed_kinds': [],
               'would_hold': False, 'path': ''}
    if owned is not None:
        section['owned'] = bool(owned)
    if not isinstance(cwd, str) or not os.path.isabs(cwd) or not _local(cwd):
        section['no_cwd'] = True         # nowhere (local) to look for the file: recorded, never a hold
        return _finish(section, started)
    path = result_path(cwd)
    section['path'] = path
    try:
        info = os.stat(path)
        section['stat'] = [info.st_mtime_ns, info.st_size]       # what was read; finish() renames only this file
    except FileNotFoundError:
        section['undeclared'] = bool(changed)   # recorded only: no file is never a hold (see the rule below)
        return _finish(section, started)
    except OSError as exc:
        section.update(present=True, schema_error=f'.hre\\result.json could not be read ({type(exc).__name__})')
        return _finish(section, started)
    section['present'] = True
    section['declared'] = (turn_start is None or info.st_mtime >= turn_start) and owned is not False
    section['age_s'] = max(0, round(time.time() - info.st_mtime))
    if info.st_size > MAX_BYTES:
        section['schema_error'] = f'.hre\\result.json is {info.st_size} bytes; the limit is {MAX_BYTES}'
    else:
        try:
            with open(path, 'rb') as fh:
                doc = json.loads(fh.read(MAX_BYTES + 1).decode('utf-8-sig'))
        except UnicodeDecodeError:
            doc, section['schema_error'] = None, '.hre\\result.json is not UTF-8 text'
        except ValueError as exc:
            doc, section['schema_error'] = None, f'.hre\\result.json is not valid JSON: {exc}'
        except OSError as exc:
            doc, section['schema_error'] = None, f'.hre\\result.json could not be read ({type(exc).__name__})'
        if not section['schema_error']:
            error, checks = validate(doc, cwd)
            section['schema_error'] = error
            if not error:
                section['sentence'] = doc['result'].strip()[:300]
                order = dict(order or {})
                # a run counts only if it started after the turn's last change and after the result was stated
                order['since'] = max([t for t in (turn_start, order.get('last_change'), info.st_mtime)
                                      if isinstance(t, (int, float))] or [info.st_mtime])
                if not (section['declared'] and (turn_start is not None or owned is True)):
                    order.update(spawn=False, budget=0)      # another turn's statement: read its runs, start none
                section['checks'] = _run_all(checks, turn_start, changed, started, total, per_check,
                                             stale=not section['declared'], order=order)
    for item in section['checks']:
        section[item['status']] += 1
        section['unrelated'] += bool(item.get('unrelated'))
    section['failed_kinds'] = sorted({c['kind'] for c in section['checks'] if c['status'] == 'failed'})
    # The one hold of this section: a result this turn stated (wrote, in this turn) whose checks fail on the target is
    # work not done (owner 2026-11-25, "account for work that is not done that produces tangible beneficial results").
    # Not holding, only recorded: no result file (measured 2026-11-18..25: 52 such holds, and in every one read the
    # agent's answer was to write .hre\result.json and change nothing else), a file that cannot be read (the answer
    # was to rewrite the file), and a file another session or an earlier turn wrote (live 2026-11-25 12:36: a file
    # in hermes-agent written by another session held this one).
    section['undeclared'] = bool(changed) and not section['declared']
    # Stated in this turn: dated after the turn start, or written by this turn's own calls when its start is not known
    # (live 2026-11-25 14:05: a turn with no readable start wrote a failing result and was let through).
    stated_now = section['declared'] and (turn_start is not None or owned is True)
    section['would_hold'] = bool(stated_now and section['failed'] > 0)
    section['all_passed'] = bool(section['checks']) and section['passed'] == len(section['checks'])
    return _finish(section, started)


TURN_KINDS = ('file_changed_since_turn_start', 'git_commit_on_branch')


def _run_all(checks, turn_start, changed, started, total, per_check, stale=False, order=None) -> list[dict]:
    out, deadline = [], started + total
    order = order or {}
    for check in checks:
        left = deadline - time.monotonic()
        item = {'kind': check['kind'], 'label': label(check)}
        if check['kind'] == 'order_verify':
            # its own budget (the stop check's time left, at most ORDER_WAIT), not the 2 s of the file checks
            try:
                got = order_check(check, float(order.get('since') or 0), float(order.get('budget') or 0),
                                  bool(order.get('spawn')))
            except Exception as exc:
                got = {'status': 'could_not_check', 'reason': f'the check broke ({type(exc).__name__})'}
            item.update(status=got['status'], reason=got['reason'])
            if got.get('pending'):
                item['pending'] = True
            if got.get('run'):
                item['run'] = got['run']
            out.append(item)
            continue
        if check.get('refused'):
            item.update(status='could_not_check', reason=check['refused'])
        elif stale and check['kind'] in TURN_KINDS:
            # A file from an earlier turn: "changed in this turn" refers to the turn that wrote it, which is not
            # known, so it is not checked against this one (review of 1b19c56: in shadow, where files are never
            # renamed, such a file failed and held every later turn in its folder that changed anything).
            item.update(status='could_not_check', reason='the stated result is from an earlier turn')
        elif left <= 0.01:
            item.update(status='could_not_check', reason='time')
        else:
            try:
                item['status'], item['reason'] = _run_check(check, turn_start, min(per_check, left))
            except Exception as exc:      # one check that breaks is not checked; the others still run
                item['status'], item['reason'] = 'could_not_check', f'the check broke ({type(exc).__name__})'
        related = _related(check, [c for c in changed if c])
        if changed and related is False:
            item['unrelated'] = True
        out.append(item)
    return out


def _finish(section: dict, started: float) -> dict:
    section['ms'] = round((time.monotonic() - started) * 1000, 1)
    return section


# --- texts ----------------------------------------------------------------------------------------------------------

def directions(section: dict | None) -> list[str]:
    """The texts that name the next action, built only from the result section."""
    if not section:
        return []
    lines = []                           # a schema error or no file is recorded, never a direction (see evaluate)
    for item in section.get('checks') or []:
        if item['status'] == 'failed':
            lines.append(f'The result you stated is not shown yet: {item["label"]} failed: {item["reason"]}. '
                         'Do that, or correct the stated result and say why.')
    for item in section.get('checks') or []:
        if item['status'] == 'could_not_check':
            lines.append(f'Could not check {item["label"]}: {item["reason"]}.')
    return lines


def hold_text(result: dict) -> str:
    """The text of a hold: the evidence rules' fixed text when one of them failed, then the result directions."""
    from . import stop_evidence
    parts = []
    if result.get('failed'):
        parts.append(stop_evidence.hold_text({**result, 'would_hold': True}, closing=False))
    section = result.get('result')
    if section and section.get('would_hold'):
        parts.extend(directions(section))
    if any(parts):
        parts.append(stop_evidence.CLOSING)
    return '\n'.join(p for p in parts if p)


def failure_key(result: dict) -> str:
    """The evidence rules' failure key extended with the result's failures (which checks, which error)."""
    from . import stop_evidence
    section = result.get('result') or {}
    # Only what holds goes in the key: writing or rewording the result file never makes a fresh set of failures to
    # hold again (live 2026-11-25 11:25/11:26: the same undone line held twice because the file was written between).
    parts = {'evidence': stop_evidence.failure_key(result) if result.get('holding', result.get('failed')) else '',
             'result': {'failed': sorted(c.get('label', '') for c in section.get('checks') or []
                                         if c.get('status') == 'failed')} if section.get('would_hold') else {}}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode('utf-8')).hexdigest()


def row_view(result):
    """The evidence result as recorded: the result section reduced to counts and kinds (no labels, no contents)."""
    if not isinstance(result, dict) or not isinstance(result.get('result'), dict):
        return result
    s = result['result']
    keep = {k: s.get(k) for k in ('version', 'present', 'declared', 'changed', 'passed', 'failed', 'could_not_check',
                                  'unrelated', 'failed_kinds', 'would_hold', 'all_passed', 'ms', 'renamed',
                                  'undeclared_no_claim', 'undeclared', 'owned', 'skipped') if k in s}
    keep['schema_error'] = bool(s.get('schema_error'))
    keep['checks'] = len(s.get('checks') or [])
    orders = [c for c in s.get('checks') or [] if c.get('kind') == 'order_verify']
    if orders:                           # which work order, and how its verify stood (the order names are not secret)
        keep['orders'] = [{'order': c.get('label', '').replace('order_verify ', '', 1), 'status': c.get('status'),
                           'pending': bool(c.get('pending')), 'released': str(c.get('reason', '')).startswith(
                               'released:'), 'run': c.get('run')} for c in orders]
    return {**result, 'result': keep}


# --- attach to the stop evidence result, finish, resume --------------------------------------------------------------

def _epoch(stamp) -> float | None:
    if isinstance(stamp, (int, float)):
        return float(stamp)
    if not isinstance(stamp, str) or not stamp:
        return None
    try:
        return datetime.datetime.fromisoformat(stamp.replace('Z', '+00:00')).timestamp()
    except ValueError:
        return None


def attach(result: dict, turn: dict, deadline: float | None = None, skip=None, asked: bool = True,
           spawn: bool = False) -> dict:
    """Add the `result` section to an evidence result of a readable turn; would_hold also holds for it.

    `asked` False: the turn's host never asks its agents to state a result (NOTE reaches an agent through the Claude
    Code hooks only), so the section counts what the turn changed and holds nothing, unless the turn wrote the file
    itself (a Hermes agent given a work order states it the same way). Measured 2026-11-13 on the newest
    turn of 113 Council sessions, with the seats' working folder as the plugin sends it: 22 held by an evidence rule,
    26 more held only because no result file was written, and no result file anywhere.
    `spawn` True (a stop that can be held): an order_verify check may start its verify and wait for it."""
    left = TOTAL_LIMIT if deadline is None else min(TOTAL_LIMIT, deadline - time.monotonic() - 0.2)
    cwd = turn.get('cwd')
    changed = changed_targets(turn.get('calls'), cwd if isinstance(cwd, str) else None, skip)
    owned = wrote_result(turn.get('calls'), cwd if isinstance(cwd, str) else None)
    order = {'last_change': last_change_at(turn.get('calls')), 'spawn': bool(spawn),
             'budget': 0.0 if not spawn else (ORDER_WAIT if deadline is None else
                                              max(0.0, min(ORDER_WAIT, deadline - time.monotonic() - 0.6)))}
    if not asked and owned:
        asked = True
    if not asked:
        section = {'version': VERSION, 'changed': len(changed), 'checks': [], 'skipped': 'not_asked',
                   'would_hold': False}
    elif left <= 0.01:
        section = {'version': VERSION, 'changed': len(changed), 'checks': [], 'skipped': 'time', 'would_hold': False}
    else:
        section = evaluate(cwd, _epoch(turn.get('started')), changed, total=left, owned=owned, order=order)
    result['result'] = section
    if section.get('would_hold'):
        result['would_hold'] = True
    return result


def finish(result) -> str:
    """When every check of the stated result passes, rename the file to .hre\\result.done-<timestamp>.json (kept,
    never deleted), so a finished result never resurfaces. Returns the new path or ''."""
    section = result.get('result') if isinstance(result, dict) else None
    if not section or not section.get('all_passed') or not section.get('path') or section.get('owned') is False:
        return ''                        # another session's file is left for that session
    path = section['path']
    try:                                 # the file must be the one that was checked: a newer turn's result stays
        info = os.stat(path)
        if [info.st_mtime_ns, info.st_size] != section.get('stat'):
            return ''
    except OSError:
        return ''
    stamp = time.strftime('%Y%m%d-%H%M%S')
    target = os.path.join(os.path.dirname(path), f'result.done-{stamp}.json')
    n = 1
    while os.path.exists(target):
        n += 1
        target = os.path.join(os.path.dirname(path), f'result.done-{stamp}-{n}.json')
    try:
        os.replace(path, target)
    except OSError:
        return ''
    section['renamed'] = True
    return target


def _age(seconds: float) -> str:
    seconds = int(max(0, seconds))
    if seconds < 120:
        return f'{seconds} s'
    if seconds < 7200:
        return f'{seconds // 60} min'
    if seconds < 172800:
        return f'{seconds // 3600} h'
    return f'{seconds // 86400} days'


def resume_lines(cwd) -> list[str]:
    """At session start: at most two lines when `<cwd>\\.hre\\result.json` exists and a check does not pass now (or
    the file cannot be read); nothing when all pass or there is no file. Checks that need the turn start (unknown
    here) cannot be checked and alone say nothing."""
    if not isinstance(cwd, str) or not os.path.isabs(cwd) or not os.path.exists(result_path(cwd)):
        return []
    section = evaluate(cwd, None, [])
    age = _age(section.get('age_s') or 0)
    if section.get('schema_error'):
        return [f'An unfinished result from {age} ago in .hre\\result.json cannot be read: '
                f'{section["schema_error"][:200]}.']
    failing = [c for c in section['checks'] if c['status'] == 'failed']
    if not failing:
        return []
    shown = '; '.join(f'{c["label"]} ({c["reason"]})' for c in failing[:3])
    more = f' and {len(failing) - 3} more' if len(failing) > 3 else ''
    return [f'Unfinished result from {age} ago: {section.get("sentence", "")[:200]}',
            f'Still failing: {shown}{more}.'[:600]]


# --- the gate's first-change marker ----------------------------------------------------------------------------------

class TurnMarks:
    """Per session: whether this turn already got its note. A turn starts when the session is first seen, when the
    event's turn start differs from the marker's, or after reset() (a stop that is let through, a prompt)."""

    LIMIT = 2000

    def __init__(self):
        self._marks: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def note(self, session: str, tool, turn_start=None) -> str:
        """NOTE for the first state-changing call of a turn, '' otherwise (later calls, other tools)."""
        if tool not in CHANGE_TOOLS:
            return ''
        session = str(session)[:200]
        turn = turn_start if isinstance(turn_start, (int, float, str)) and turn_start != '' else None
        if isinstance(turn, str):
            turn = turn[:64]
        with self._lock:
            mark = self._marks.get(session)
            if mark is not None and (turn is None or mark[0] == turn):
                return ''
            if len(self._marks) >= self.LIMIT and session not in self._marks:
                self._marks.pop(next(iter(self._marks)))
            self._marks[session] = (turn,)
        return NOTE

    def reset(self, session: str) -> None:
        with self._lock:
            self._marks.pop(str(session)[:200], None)


# --- resume in a child process -------------------------------------------------------------------------------------

def resume_bounded(cwd, timeout: float = 2.5) -> list[str]:
    """resume_lines in a hidden child process killed at `timeout`, so a slow page, share or git never holds a gate
    thread (independent review, 2026-11-12). [] when it could not finish."""
    if not isinstance(cwd, str) or not os.path.isabs(cwd) or not _local(cwd) or not os.path.exists(result_path(cwd)):
        return []                        # no file: no child is started
    from . import stop_evidence
    try:
        done = subprocess.run([stop_evidence._python(), '-I', '-B', os.path.abspath(__file__), f'--resume={cwd}'],
                              capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, creationflags=HIDDEN)
        lines = json.loads(done.stdout.decode('utf-8')) if done.returncode == 0 else []
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return []
    return [str(line) for line in lines if isinstance(line, str)][:2] if isinstance(lines, list) else []


def _main(argv=None) -> int:
    """`python result_checks.py --resume=<cwd>`: the resume lines as one JSON list on stdout.
    `--order-verify=<system> --item=<item> --slot=<file> --outcomes=<folder> --started=<epoch>`: the order_verify
    runner (started hidden by a stop check)."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(prog='result_checks')
    ap.add_argument('--resume')
    ap.add_argument('--order-verify')
    ap.add_argument('--item')
    ap.add_argument('--slot')
    ap.add_argument('--outcomes')
    ap.add_argument('--started', type=float)
    a = ap.parse_args(argv)
    if a.order_verify:
        if not (a.item and a.slot and a.outcomes and ORDER_NAME.match(a.order_verify) and ORDER_NAME.match(a.item)):
            return 2
        run_order_verify(a.order_verify, a.item, a.slot, a.outcomes, a.started or time.time())
        return 0
    if not a.resume:
        return 2
    try:
        lines = resume_lines(a.resume)
    except Exception:                    # resume is a courtesy: a failure shows nothing
        lines = []
    sys.stdout.write(json.dumps(lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
