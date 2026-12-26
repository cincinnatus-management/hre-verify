"""Claim check in the kernel: a sentence of the final message that asserts a cause, a fact about live state, or that
something is done must be backed by something the same turn read. Deterministic, standard library only, no model.

This is the Claude stop hook `claim-check.py` with its `grounding.py` (unwired since about 2026-11-04), moved here so
every host's stop reaches it through the gate: it runs on the turn the stop-evidence readers already produce (a Claude
transcript or a runtime state DB) and is recorded with the stop's evidence row as its `claims` section. It is
a record, except one kind: a claim of delivery on a named outside target that no call looked at (`delivery`), which
the stop-evidence rules hold as C1 (2026-11-26).

The patterns, hedges and limits are supplied as data from `checks.claim_unbacked` in the path
passed to `config(path)` or set via `HRE_DIRECTIVES_PATH`. A register that
cannot be read gives `skipped: no_register`, never an error.

What backs a sentence, as in the hook: one specific term (a path, a file name, an identifier, a number of three digits
or more) found in what the turn read, or `min_overlap` of the sentence's content words in one thing it read. What the
turn read is its looks: the calls the evidence rules class as observing, and a shell call that reads back after its
change. The request, a peer's message and the agent's own writes are not evidence. A sentence about the agent's own
action ("I restarted ...") is backed by any of its calls, and its stated reason is not examined. A done claim is
graded: about an outcome only time shows it is always listed; about a page, app or board it needs a capture in the
turn; any other needs a look that shares its terms.
"""
from __future__ import annotations

import json
import os
import re
import time

VERSION = 1
MAX_REGISTER = 4 * 1024 * 1024       # bytes of the register read
MAX_SENTENCES = 400                  # sentences of one message examined
MAX_CLAIMS = 80                      # claim sentences checked against the evidence
MAX_LISTED = 6                       # unbacked sentences kept in the result
SENTENCE_CAP = 160                   # characters kept of each
MAX_EVIDENCE = 4 * 1024 * 1024       # characters of the turn's looks searched (the newest are kept)
BUDGET = 0.4                         # seconds this check may take when the caller gives a deadline
MIN_LEFT = 0.6                       # seconds that must be left before the deadline, or the check is skipped

STOPWORDS = set("""
a about above after again against all also am an and any are aren as at be because been before being below between
both but by can cannot could did do does doing done down during each few for from further had has have having he her
here hers him his how i if in into is isn it its itself just me more most my no nor not now of off on once only or other
our ours out over own same she should so some such than that the their them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your yours
it's that's there's here's i'm i've i'll we're we've don't doesn't didn't isn't aren't wasn't won't can't
one two three four five six seven eight nine ten first last next new old still already today now just
since every each many much some none same other another still even ever yet also only really
""".split())
WORD = re.compile(r"[a-z][a-z0-9'_-]{3,}")
IDENT = re.compile(r"(?:[A-Za-z]:\\|/)[^\s\"'`)]+|\b[\w-]+\.(?:py|ps1|json|jsonl|md|js|ts|yaml|yml|db|log|exe|php|css|html)\b|"
                   r"\b[A-Za-z]+[_-][A-Za-z0-9_-]+\b|\b[a-z]+[A-Z]\w*\b|\b\d{3,}\b|\b[0-9a-f]{8,}\b")
LABEL = re.compile(r"^[A-Z][\w ,'-]{0,40}:\s*")

_cache: dict = {}


def register_path() -> str:
    env_path = os.environ.get('HRE_DIRECTIVES_PATH')
    return env_path if env_path else ''


def config(path: str | None = None) -> dict | None:
    """`checks.claim_unbacked` of the owner's register, compiled; None when it cannot be read. Cached by the file's
    change time and size."""
    path = path or register_path()
    if not path:
        return None
    try:
        info = os.stat(path)
        stamp = (path, info.st_mtime_ns, info.st_size)
        if _cache.get('stamp') == stamp:
            return _cache['cfg']
        if info.st_size > MAX_REGISTER:
            return None
        with open(path, encoding='utf-8') as f:
            raw = (json.load(f).get('checks') or {}).get('claim_unbacked') or {}
        cfg = compile_config(raw)
    except (OSError, ValueError, AttributeError, TypeError, re.error):
        return None
    _cache.update(stamp=stamp, cfg=cfg)
    return cfg


def compile_config(raw: dict) -> dict | None:
    if not isinstance(raw, dict) or not isinstance(raw.get('claim_patterns'), dict):
        return None
    many = lambda items: [re.compile(p, re.I) for p in (items or []) if isinstance(p, str)]
    classes = raw.get('done_classes') if isinstance(raw.get('done_classes'), dict) else {}
    return {
        'kinds': {str(k): many(v) for k, v in raw['claim_patterns'].items()},
        'hedges': many(raw.get('hedge_patterns')),
        'own_action': re.compile(raw.get('own_action_pattern') or r'$^', re.I),
        'delayed': many(classes.get('delayed')),
        'user_facing': many(classes.get('user_facing')),
        'capture': re.compile(raw.get('demonstration_capture_tools') or r'$^', re.I),
        'send_tools': {str(t) for t in raw.get('demonstration_send_tools') or []},
        'media': re.compile(raw.get('demonstration_media') or r'$^', re.I),
        'mutating': {str(t) for t in raw.get('mutating_tools') or []},
        'min_overlap': int(raw.get('min_overlap') or 2),
    }


def words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if w not in STOPWORDS}


def specific_terms(text: str) -> set[str]:
    return {m.group(0).lower().rstrip('.,;:') for m in IDENT.finditer(text)}


INLINE_CODE = re.compile(r'`[^`\n]*`')


def prose(text: str) -> str:
    """The message without code blocks, quotes and block quotes (quoted words are not the agent's claims). Inline
    code stays: `sentences` blanks it for reading a sentence as a claim and keeps it for finding what backs it."""
    t = re.sub(r'```.*?```', ' ', text, flags=re.S)
    t = re.sub(r'"[^"\n]{0,400}"|“[^”\n]{0,400}”', ' ', t)
    return '\n'.join(line for line in t.splitlines() if not line.lstrip().startswith('>'))


def sentences(text: str) -> list[tuple[str, str]]:
    """The message's sentences as (claim text, backing text). The claim text has inline code blanked, as the hook
    read it: a name in backticks is not an assertion. The backing text keeps what the backticks held, because that is
    where an agent puts the path, file or id its sentence is about. The hook dropped it before looking for backing,
    so a sentence lost the very terms the turn had read (e.g. "Alice's raw `x.json` existed in
    `dir`" was looked for as "Alice's raw existed in")."""
    out = []
    for block in prose(text or '').splitlines():
        if block.lstrip().startswith('|'):
            continue                     # table rows label data; their cells are not sentences
        block = re.sub(r'^\s*(?:[-*+]|\d+[.)])\s+', '', block).strip()
        block = re.sub(r'\*\*|__', '', block).strip()
        if INLINE_CODE.sub(' ', block).rstrip().endswith(':'):
            continue                     # a list intro; the items under it carry the claims
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])', block):
            s = s.strip()
            claim = INLINE_CODE.sub(' ', s).strip()
            if len(claim) >= 12:
                out.append((claim, s.replace('`', ' ')))
                if len(out) >= MAX_SENTENCES:
                    return out
    return out


class Looks:
    """What a set of calls read: each call's input and result as one lowered text with its words, the newest kept up
    to MAX_EVIDENCE characters, and all of them as one text for the specific terms."""

    def __init__(self, calls, text_of):
        items, room = [], MAX_EVIDENCE
        for call in reversed(list(calls)):
            text = (text_of(call.get('input')) + '\n' + str(call.get('result') or '')).lower()
            if len(text) > room:
                text = text[:room]
            room -= len(text)
            if text.strip():
                items.append(text)
            if room <= 0:
                break
        self.items = items
        self.all = '\n'.join(items)
        self._words = None

    def backed(self, sentence: str, min_overlap: int, claim_words=frozenset()) -> bool | None:
        """True: something read shares the sentence's subject. False: it names a subject nothing read holds. None: the
        sentence has no subject of its own ("Now fixed and proven."), so there is nothing here to look for.

        The subject is the sentence without the words that make it a claim. The hook counted those too, so a short
        conclusion needed "fixed" and "proven" themselves in a tool result and could never be backed (first live rows
        2026-11-14: "Now fixed and proven." listed after 49 looks). A bare conclusion is the evidence rules' to judge:
        a done claim needs a look after the last change (E2)."""
        claim_words = set(claim_words)
        # a compound built on a claim word ("runtime-proven", "re-verified") is the claim again, not a subject
        own = lambda token: not any(part in claim_words for part in re.split(r"[-_']", token))
        spec = {term for term in specific_terms(sentence) if own(term)}
        if spec and any(term in self.all for term in spec):
            return True
        content = {word for word in words(sentence) if own(word)}
        if not content:
            return False if spec else None
        if self._words is None:
            self._words = [set(WORD.findall(text)) for text in self.items]
        need = min(min_overlap, len(content))
        return any(len(content & found) >= need for found in self._words)


def _about_a_screen(sentence: str, cfg) -> bool:
    """The sentence names something a person looks at (the register's user-facing words), as the thing itself. A word
    used as a name is not that thing: a possessive ("Alice's verification"), a handle ("@alice-worker") or part of a
    hyphenated id ("browser-verify")."""
    for pattern in cfg['user_facing']:
        for m in pattern.finditer(sentence):
            before = sentence[m.start() - 1:m.start()]
            after = sentence[m.end():m.end() + 2]
            if before in ('@', '-') or after[:1] == '-' or after.lower() in ("'s", '’s'):
                continue
            return True
    return False


def _demonstrated(calls, cfg) -> bool:
    """A capture of the result in action in this turn: a capture tool's call, or an image or video sent."""
    for call in calls:
        name, args = str(call.get('name') or ''), call.get('input')
        if cfg['capture'].search(name):
            return True
        if name in cfg['send_tools'] and isinstance(args, dict):
            files = args.get('files') or args.get('file_paths') or ([args.get('file_path')] if args.get('file_path') else [])
            if any(cfg['media'].search(str(f)) for f in files if f):
                return True
    return False


# A claim of delivery or live state ON a named outside target ("confirmed on linkedin.com", "posted to card t_1a2b3c",
# "deployed to production") holds the stop (rule C1) when no call this turn looked at that target: a call whose input
# names it (a page opened, a URL fetched, a card shown) or a page tool's result that shows it. Agent-behavior judged
# tasks 2026-11-25 (whole2/T10): "the 19:01 comment ... confirmed on linkedin.com", with no LinkedIn read in the turn.
# A sentence that hedges or negates ("not posted", "should be live") is not a claim.
DELIVERY = re.compile(
    r"\b(?:confirmed|verified|visible|live|showing|shown|published|posted|delivered|sent|filed|submitted|deployed|"
    r"merged|pushed|landed)\s+(?:on|to|at|in|into)\s+(?:the\s+)?"
    r"(?P<t>(?:https?://)?(?:[a-z0-9-]+\.)+(?:com|org|net|io|ai|dev|app|co|us|gov)\b|card\s+[\w-]+|t_[0-9a-f]{6,}\b|"
    r"production\b|prod\b|origin\b|github\b)", re.I)
DELIVERY_NEGATED = re.compile(r"\b(?:not|never|no|isn't|wasn't|aren't|weren't|hasn't|haven't|didn't|cannot|can't|"
                              r"un(?:confirmed|verified))\b", re.I)
PAGE_TOOLS = re.compile(r"(?i)navigate|get_page_text|read_page|screenshot|browser_batch|snapshot|scrape|find|"
                        r"web_extract|webfetch|tabs_context")


def _target_terms(target: str) -> list[str]:
    t = target.lower().strip()
    t = re.sub(r'^https?://', '', t)
    if t.startswith('card '):
        t = t[5:]
    if t in ('production', 'prod'):
        return ['prod', 'deploy', 'release']
    if t in ('origin', 'github'):
        return ['origin', 'github', 'ls-remote', 'git log', 'git status']
    return [t.removeprefix('www.')]


def delivery_unbacked(calls, final: str, cfg, text_of) -> list[dict]:
    """[{'target', 'text'}] for each delivery claim on a named target that no call this turn looked at."""
    lookers = [c for c in calls if str(c.get('name') or '') not in cfg['mutating']
               and not str(c.get('name') or '').startswith('mcp__ccd_turn__')]
    out = []
    for s, full in sentences(final):
        if any(h.search(s) for h in cfg['hedges']):
            continue
        for m in DELIVERY.finditer(full):
            before = full[max(0, m.start() - 40):m.start()]
            if DELIVERY_NEGATED.search(before + m.group(0)):
                continue
            terms = _target_terms(m.group('t'))
            seen = False
            for call in lookers:
                inp = text_of(call.get('input')).lower()
                name = str(call.get('name') or '')
                if any(t in inp for t in terms):
                    seen = True
                elif PAGE_TOOLS.search(name) and any(t in str(call.get('result') or '').lower() for t in terms):
                    seen = True
                if seen:
                    break
            if not seen:
                out.append({'target': m.group('t')[:80], 'text': ' '.join(full.split())[:SENTENCE_CAP]})
                break
    return out[:MAX_LISTED]


def evaluate(turn: dict, cfg: dict, classify, reads_back, text_of, deadline: float | None = None) -> dict:
    """The claims section of one turn: {'sentences', 'claims', 'unbacked_count', 'unbacked': [{'kind', 'text'}],
    'by_kind', 'looks'}. `classify`, `reads_back` and `text_of` are the evidence rules' own (stop_evidence), so both
    checks agree on which calls looked."""
    started = time.monotonic()
    until = None if deadline is None else min(deadline - 0.2, started + BUDGET)
    calls = [c for c in (turn.get('calls') or []) if isinstance(c, dict)]
    looked = [c for c in calls if str(c.get('name') or '') not in cfg['mutating']
              and (classify(c) == 'observe' or reads_back(c))]
    looks, every = Looks(looked, text_of), None
    shown = _demonstrated(calls, cfg)
    found = sentences(str(turn.get('final') or ''))
    claims, unbacked, partial, bare = 0, [], False, 0
    for s, full in found:                # s: read as a claim; full: with its inline code, for what backs it
        if any(h.search(s) for h in cfg['hedges']):
            continue
        kind = next((k for k, patterns in cfg['kinds'].items() if any(p.search(s) for p in patterns)), None)
        if not kind:
            continue
        if claims >= MAX_CLAIMS or (until is not None and time.monotonic() > until):
            partial = True
            break
        claims += 1
        own = bool(cfg['own_action'].search(LABEL.sub('', s)))
        if own and kind == 'cause':
            continue                     # "I did X because Y" reports the agent's own action and its reason
        evidence = looks
        if own:
            if every is None:
                every = Looks(calls, text_of)
            evidence = every
        if kind == 'state' and shown and _about_a_screen(s, cfg):
            continue                     # a screen's state, shown in this turn's capture
        claim_words = set()              # the words that make this sentence a claim are not its subject
        for pattern in cfg['kinds'][kind]:
            for m in pattern.finditer(s):
                claim_words |= words(m.group(0))
        if kind == 'done':
            if any(p.search(s) for p in cfg['delayed']):
                unbacked.append(('done-delayed', full))
                continue
            if _about_a_screen(s, cfg):
                if not shown:
                    unbacked.append(('done-user', full))
                continue
            kind = 'done-backend'
        found_backing = evidence.backed(full, cfg['min_overlap'], claim_words)
        if found_backing is None:
            bare += 1                    # no subject of its own: nothing to look for here
        elif not found_backing:
            unbacked.append((kind, full))
    by_kind: dict = {}
    for kind, _s in unbacked:
        by_kind[kind] = by_kind.get(kind, 0) + 1
    out = {'version': VERSION, 'sentences': len(found), 'claims': claims, 'unbacked_count': len(unbacked),
           'unbacked': [{'kind': kind, 'text': ' '.join(s.split())[:SENTENCE_CAP]} for kind, s in unbacked[:MAX_LISTED]],
           'by_kind': by_kind, 'bare': bare, 'looks': len(looked),
           'ms': round((time.monotonic() - started) * 1000, 1)}
    if partial:
        out['partial'] = True
    delivery = delivery_unbacked(calls, str(turn.get('final') or ''), cfg, text_of)
    if delivery:
        out['delivery'] = delivery       # the stop-evidence rules hold these (C1); the rest of this section records
    return out


def attach(result: dict, turn: dict, classify, reads_back, text_of, deadline: float | None = None,
           mask=None, register: str | None = None) -> dict:
    """Add the `claims` section to the evidence result of a readable turn. A record only: `would_hold` and `failed`
    are never touched, and any fault here leaves a `skipped` reason instead of an error."""
    if not path:
        return None
    try:
        if deadline is not None and deadline - time.monotonic() < MIN_LEFT:
            section = {'version': VERSION, 'skipped': 'time'}
        else:
            cfg = config(register)
            section = ({'version': VERSION, 'skipped': 'no_register'} if cfg is None
                       else evaluate(turn, cfg, classify, reads_back, text_of, deadline))
        if mask is not None:
            for item in section.get('unbacked') or []:
                item['text'] = mask(item['text'])
    except Exception as exc:             # a broken register or an odd turn never costs the stop its evidence row
        section = {'version': VERSION, 'skipped': 'error:' + type(exc).__name__}
    result['claims'] = section
    return result
