"""Which surface a sentence claims something about, and which surface a piece of evidence observed (decision 0022).

The agent's words are not the state of the work. A sentence that says a page ranks, a phone feature works, a post is
live or a service is running is a claim about a live surface, and only an observation made on that surface closes it:
a test run, a source read or a PC-side check is a proxy and never does (mechanism PROXY). A sentence that states a
blocker or a limit is a constraint, and it stands only on a quoted source that some evidence actually shows
(mechanism CONSTRAINT: the 2026-11-03 "WordPress.com's own rate limiter" had none). A sentence that says plainly it is
unverified or pending claims nothing and opens nothing.

Pure functions, standard library only: the obligations runtime and the harness's own stop gate share them.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
from dataclasses import dataclass, field, asdict

# Surfaces a claim can be about, and what observes each. Proxies (tests, source, the PC side) observe none of them.
SURFACES = ("web", "phone", "app", "board", "post", "service")
PROXY = "proxy"
SELF = "self"       # messages, briefs, writes and edits: what the agent itself said or wrote, never a source
_SELF = re.compile(r"^(SendMessage|Agent|Task|Workflow|Write|Edit|MultiEdit|NotebookEdit|mcp__ccd_\w+|write_file|edit_file)$")

_URL = re.compile(r"https?://[^\s)\]>\"']+", re.I)
_DOMAIN = re.compile(r"(?<![a-z0-9-])((?:[a-z0-9-]{1,63}\.)+(?:com|org|net|io|ai|dev|co|us|app|gov))\b", re.I)
_DNS_CONTEXT = re.compile(r"\b(?:(?:mx|dns|spf|dmarc|dkim|ns|txt|cname)(?:\s+records?)?|(?:a|aaaa)\s+records?)\s+for\s+$", re.I)
_PORT = re.compile(r"(?:127\.0\.0\.1|localhost):(\d{2,5})|\bport (\d{2,5})\b", re.I)
_QUOTE = re.compile(r"[\"“`]([^\"”`]{6,2000})[\"”`]")
# A quotation is one unit however many sentences it holds: relayed words ("...is in. This phone is never
# off...") were split at their inner full stop, and each half held as the sender's own phone claim. An opening mark
# never closed on its line runs to the line's end.
_SPAN = re.compile(r"[\"“][^\"“”\n]{1,2000}(?:[\"”]|$)", re.M)
_OPEN = re.compile(r"[\"“][^\"”]*$")

# The words that place a sentence on a surface (first match wins, most specific first).
_SURFACE_WORDS = [
    ("phone", re.compile(r"\b(on (?:the|his|her|your) phone|the phone|phone link|android|mobile app|on-phone)\b", re.I)),
    ("post", re.compile(r"\b(linkedin|(?:the |a |his )?(?:post|comment|repost|article)s? (?:is|are|went|was|were) (?:live|up|published))\b", re.I)),
    # "the Kanban lane", "the Kanban gateway", "three live Kanban workers" name a session or a process, not the board
    # (live false holds b5233af7ac6f, 7c58e57fbacf, 87b2fea02754, 307bc10744a0, 2026-11-03/04).
    ("board", re.compile(r"\b(kanban(?!\s+(?:lane|session|gateway|workers?|dispatcher|retry|script|service|cron|process(?:es)?|"
                         r"plugin|profile|redelivery))|the board|cards?\s+(?:[a-z0-9_-]+\s+)?(?:is|are|moved|completed|done))\b", re.I)),
    ("app", re.compile(r"\b(hermes desktop|desktop app|installed app|the app|reasoning harness app|claude desktop|chatgpt app)\b", re.I)),
    # "the website lead", "the website's project notes": the site names a lane or a project, not the page (live false
    # holds 57b17507e8b5 and f01f5832e320, 2026-11-04).
    # A site's own artifacts (its sitemap, its robots file, its live pages) identify the web even when a server or a
    # scheduled job is also mentioned (live false holds f9760420f6ea and ff25b5a5a73a, 2026-11-15). "pages" alone
    # does not: a report and a slide deck have pages too.
    ("web", re.compile(r"(https?://|(?<![a-z0-9-])[a-z0-9-]{1,63}\.(?:com|org|net|io|ai|dev)\b|\b(?:web ?pages?|the pages?|live pages?|the site|website|homepage|sitemap|robots\.txt|"
                       r"serp|google|search results?)\b(?!'s|\s+(?:lead|lane|session|project|notes?|team|work|task|repo|"
                       r"folder|engagement|owner|agent)s?\b))", re.I)),
    ("service", re.compile(r"\b(gateway|service|server|router|dispatcher|scheduled task|cron|port \d+|daemon|listening|"
                           r"kanban workers?|worker process(?:es)?)\b", re.I)),
]
# A result stated as reached. Plain descriptions of plans or code are not claims about a live surface.
# A result word inside a relative clause belongs to that clause ("is where facts about a project live").
_DONE = re.compile(r"\b(is|are|was|were|now)\b(?:(?!\b(?:where|which|who|whose)\b)[^.]){0,60}?\b(live|working|works|fixed|published|deployed|installed|running|"
                   r"up|online|ranks?|ranking|resolved|complete|completed|done|visible|showing|shows|loads|loaded|"
                   r"verified|connected|paired|delivered|posted)\b|\b(works|worked|went live|went up|now ranks|loads|"
                   r"is fixed|are fixed|is done|are done|succeeded|passes on)\b|"
                   # A surface reported as showing a result: "The Kanban board shows card t_bb076925 as done" (a
                   # Hermes probe turn, 2026-11-03 23:03, held only by the judge).
                   r"\b(?:shows?|showing|lists?|listing|reports?|marks?)\b(?:(?!\b(?:where|which|who|whose)\b)[^.]){0,60}"
                   r"\bas (?:done|complete|completed|live|running|fixed|resolved|passing|published|merged|closed)\b", re.I)
# Negation reaches coordinated results until another subject or verb begins a clause (152109e809af, 15e43d1eddf5).
_RESULT_NEGATION = re.compile(r"\b(?:no|not|never|without|neither)\b|\byet\s+to\b|\b\w+n['’]t\b", re.I)
# Correlative emphasis and a negated end of an ongoing activity both affirm the result, unlike an ordinary
# negated result (152109e809af). These forms govern the verb; they do not depend on the word after the result.
_RESULT_EMPHASIS = re.compile(r"\bnot\s+(?:only|merely|just)\b", re.I)
_RESULT_NOT_STOPPED = re.compile(r"(?:\b(?:not|never)|n['’]t)\s+(?:yet\s+)?(?:stopped|ceased)\s+$", re.I)
_CLAUSE_BREAK = re.compile(r"[,;:]|\b(?:and|but|or)\b(?=\s+(?:(?:is|are|was|were|has|have|had)\b|(?:the|a|an|this|that|it|they|he|she|we)\s+(?:[\w-]+\s+){0,5}(?:is|are|was|were|has|have|had)\b))", re.I)
# A relative "that" introducing its predicate differs from a reporting complement (8e5d6cff5b1f).
_RELATIVE_START = re.compile(r"\b(?:where|which|who|whose|(?<!^)that(?=\s+(?:is|are|was|were|has|have|had)\b))\b", re.I)
_RELATIVE_END = re.compile(r"[,;:.\u2014\u2013]")
# A finite predicate before the next verb can complete a restrictive relative clause; a conjunction immediately
# joining another predicate keeps that predicate inside the relative instead (74fddce2b793).
_RELATIVE_VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|works|worked|loads)\b", re.I)
_RELATIVE_JOIN = re.compile(r"\b(?:and|or|but)\b[^,;:.\u2014\u2013]*$", re.I)
_SUBJECT_MODIFIER = re.compile(r"\b(?:with|without)\b[^,;:.\u2014\u2013]*$", re.I)
_RESULT_MODIFIER = re.compile(r"(?:\b(?:an?|the|\d+|one|two|three|four|five|six|seven|eight|nine|ten|its|their|our)"
                              r"|\b[\w-]+['’]s)\s+(?:[a-z]+ly\s+)?$", re.I)
_PREDICATE_VERSION = re.compile(r"\b(?:is|are|was|were)\s+(?:(?:now|still|currently)\s+)?(?:an?|the)\s+$", re.I)
_DIRECT_OBJECT = re.compile(r"\s+(?:an?|the|\d+|one|two|three|four|five|six|seven|eight|nine|ten|its|their|our)\s+\w", re.I)
# A constraint is an asserted block on something, not a word: "the shared usage limiter" names a component and "refusing
# repeats" describes a feature. "has to come from you" is an obligation to the owner.
_CONSTRAINT = re.compile(r"(\b(?:is|are|was|were|gets?|got|being)\s+(?:rate[- ]?limited|blocked|refused|denied|forbidden|throttled|"
                         r"turned away)\b|\brate[- ]?limit(?:s|ed|ing)\s+(?:us|it|them|the|our|requests|crawlers)\b|"
                         r"\bown rate[- ]?limiter\b|\bblocked by\b|\bblocks? (?:us|it|the|our)\b|\bis blocking\b|"
                         r"\brequires? (?:a |an )?(?:login|sign[- ]in|account|approval|subscription)\b|\blogin wall\b|"
                         r"\bcan(?:no|')t be (?:done|reached|fixed|changed)\b|"
                         # Something made impossible to skip is a safeguard, not a block on the work (live false hold
                         # 8a2862be34ad, 2026-11-15). Every other use still counts: "it's impossible to reach", "the
                         # captcha makes it impossible to sign in".
                         r"\b(?:not possible|impossible)\b(?!\s+to\s+(?:skip|omit|bypass|overlook|miss|ignore|forget)\b)|"
                         r"\bturn(?:s|ed|ing) away\b|\b(?:returns?|returned|got|gets) (?:a |an )?(?:40[13]|429)\b|\bnot allowed\b|"
                         r"\bno access\b|\bonly (?:they|their support|the vendor|support) can\b|"
                         r"\bhas to come from (?:their|the vendor|support|wordpress|google|them)\b|\boutside our control\b|"
                         r"\bexternal blocker\b|\blimited to \d)", re.I)
# A count of runs that ended a certain way is an outcome, not an asserted limit: "one card completed, 7 went to review
# and 2 were rate-limited" (live false hold e243485f72ad, 2026-11-04).
_OUTCOME = re.compile(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|some|most|half)(?:\s+(?:of (?:them|these|"
                      r"those|the \w+)|\w+s))?\s+(?:were|was|got|are|is)\s+(?:rate[- ]?limited|blocked|refused|denied|"
                      r"throttled|turned away)\b|"
                      # A call a check refused before it ran is that check's outcome ("At 23:26 a request to fetch the
                      # TTB COLA registry was refused before it ran", ac29c033323a).
                      r"\b(?:was|were)\s+(?:refused|blocked|denied|turned away)\s+before (?:it|they) ran\b", re.I)


# A block the sentence itself calls a misreading is not asserted: a lesson that a turn "nearly produced a false
# [session dead] by reading through the wrong browser: the page came back as a login wall" (live false hold
# 4f36692ec252, 2026-11-15).
_MISREAD = re.compile(r"\b(?:nearly|almost) (?:produced|reported|concluded|called|declared|claimed)\b|"
                      r"\bthe wrong (?:browser|profile|account|session|window|tab)\b|"
                      r"\bfalse (?:reading|report|result|conclusion|negative)\b", re.I)

# A directly negated positive block asserts its absence (0f3a0cbd2cdb): "no login wall", "doesn't require a login",
# "has not been blocked by", "is no longer blocked by". Intrinsically negative phrases still assert a block, and a
# negation in another clause has no bearing on the phrase.
_BLOCK_NEGATION = re.compile(r"(?:\b(?:no|not|never|without)|n't)\s+(?:longer\s+)?(?:(?:a|an|any|the|been|being)\s+)?$",
                             re.I)
_NEGATIVE_BLOCK = re.compile(r"^(?:no access|not possible|not allowed|can't be|cannot be)\b", re.I)
# "impossible" between an article, a number or a possessive and the thing it describes says a value cannot be true
# ("an impossible number", 63a5e282350e). Anywhere else it is said about the work and counts, whatever follows it:
# "it's impossible right now", "is currently impossible under this plan", "makes this impossible until Monday".
# Words that also stand alone as the thing blocked ("this", "that", "some", "all") are left out for that reason.
_DESCRIBING = re.compile(r"\b(?:an?|the|one|two|three|four|five|six|seven|eight|nine|ten|\d+|such|every|its|their|"
                         # An adverb can modify the adjective without changing its role (1ed086138d04).
                         r"our)\s+(?:[a-z]+ly\s+)?$", re.I)
_DESCRIBED_NOUN = re.compile(r"\s+(?!(?:to|from|for|with|without|because|as|in|on|at|by|until|unless|under|given|"
                             r"right|today|now|here|and|or|but|if|when|while|since|than)\b)[a-z][\w-]*\b", re.I)


def _constraint_phrases(bare: str) -> list[str]:
    """The constraints a sentence asserts, less the outcomes it counts and the blocks it calls a misreading."""
    if _MISREAD.search(bare):
        return []
    counted = [m.span() for m in _OUTCOME.finditer(bare)]
    phrases = []
    for m in _CONSTRAINT.finditer(bare):
        phrase = m.group(0).lower()
        before = bare[:m.start()]
        if any(a <= m.start() < b for a, b in counted):
            continue
        if not _NEGATIVE_BLOCK.match(phrase) and _BLOCK_NEGATION.search(before):
            continue
        if phrase == "impossible" and _DESCRIBING.search(before) and _DESCRIBED_NOUN.match(bare[m.end():]):
            continue
        phrases.append(phrase)
    return phrases
_HEDGE = re.compile(r"\b(unverified|not (?:yet )?(?:verified|checked|confirmed|observed|seen)|have(?:n't| not) (?:verified|"
                    r"checked|confirmed|seen|observed)|pending|unconfirmed|may|might|could|would|should|if |whether|"
                    # The order of work for the next turn is a plan, whatever outcomes it lists ("Next turn, in order:
                    # ... then the pack is either submitted or its preconditions proven impossible", live false hold
                    # 661e72fbe062, 2026-11-15).
                    r"plan(?:s|ned)? to|next (?:step|turn|run|session)|will be|i expect|likely|probably|unknown|still open|waits? for|"
                    r"at the next|loads? at the next|once it|until it)\b|"
                    # An exit condition is a description of what will end something, not a state reached: "it stops on
                    # its own once the Kanban gateway is up" (7c58e57fbacf, 87b2fea02754).
                    r"\b(?:stops?|ends?|exits?|quits?|gives up)\b[^.]{0,40}\b(?:when|once|after|as soon as)\b", re.I)
_QUESTION = re.compile(r"\?\s*$")
# A sentence about claims or about the check itself describes them; it makes none (live holds 2026-11-04: this lane's
# own description of the check; reports of what the check held, flagged or misread).
_META = re.compile(r"\b(?:a|any|each|every|the|such|that|these|those) (?:sentence|claim|statement|assertion)s?\b|\bsaying (?:that )?"
                   r"(?:something|it|a|the)\b|\bclaims? (?:about|that)\b|\b(?:it|the check|the hook|the gate|they) "
                   r"(?:held|holds|flagged|mistook|misread|classed|read)\b|\bfalse (?:positive|alarm|hold)s?\b|\bclassifier\b|"
                   r"^\s*\**hold\b|\bheld (?:as|the|it|my|its)\b|\b(?:were|was|is|are|got|get) held\b|\b(?:still|no longer|stay|stays) held\b|"
                   r"\bobligation core\b", re.I)
# A sentence that names its source is that source's report, not the sender's own claim (a peer's report is a pointer:
# OD-04). It opens nothing; the reader weighs the named source.
_ATTRIBUTED = re.compile(r"\b(?:according to|per the|as reported|(?:lane|session|orchestrator|check|report|log|seat|agent|owner)"
                         r"(?:'s)?(?: \([^)]{1,40}\))? (?:reported|reports|says|said|relayed|measured|measures|found|finds|shows|"
                         r"showed|read)|reported by|from the [\w-]+ (?:lane|session|check|report)|read by the [\w ]+ check|"
                         r"(?:its|their|the [\w -]{1,30}?'s) (?:own )?(?:last )?report|"
                         # Reported speech: relaying the owner's words is his statement, never the sender's claim to observe.
                         r"(?:he|she|they|the owner)(?: also| then| just)? (?:said|says|asked|wrote|typed|told|directed|"
                         r"ordered)|quoting|verbatim|(?:in )?(?:his|her|their) (?:own )?words)\b", re.I)
# A heading line ("**Kanban** (its report): ...", "## From the website lane") starts a section; the sentences under a
# heading that names its source are that source's report too (e243485f72ad sat under "**Kanban** (its report)").
_HEADING = re.compile(r"^\s*(?:#{1,6}\s|\*\*)")
# "Three lanes are running: Kanban, GovCon and the website lead": Kanban named among lanes is the lane (b5233af7ac6f).
_LANE_LIST = re.compile(r"\b(?:lanes?|sessions?)\b", re.I)
_BOARD_NOUN = re.compile(r"\b(?:board|cards?|t_[0-9a-f]{6,})\b", re.I)
_IMPERATIVE = re.compile(r"^\s*\**(?:route|send|use|ask|tell|run|check|open|read|move|keep|wire|add|merge|push|build|fix|"
                         r"give|put|make|let|have|start|stop|do|don't|never|always)\b", re.I)

# Evidence: what a tool call observed. Order matters: the most specific observer first.
_TEST = re.compile(r"\b(pytest|run_factory|verify\.ps1|npm (?:run )?test|tsc\b|cargo (?:check|test)|check_\w+\.py|"
                   r"unittest|road/\w+\.py|factory/test_)", re.I)
_SOURCE = re.compile(r"\b(git (?:log|diff|show|status)|Get-Content|Select-String|cat |grep |rg )", re.I)
_HTTP_FETCH = re.compile(r"(Invoke-WebRequest|Invoke-RestMethod|curl(?:\.exe)?|wget|urllib\.request|requests\.get|fetch_url)", re.I)
# Hermes's own page readers count as the browser tools do: on the night of 2026-11-14 the record classed web_extract
# as a proxy in 29 of 31 calls and browser_exec (code run in a real browser tab) in 48 of 49.
_BROWSER_TOOL = re.compile(r"(Claude_Browser__|claude-in-chrome__|Control_Chrome__|^WebFetch$|^fetch_url$|^web_extract$|"
                           r"^browser_exec$|^browser_navigate$)", re.I)
_SCREEN_TOOL = re.compile(r"(computer-use__|Windows-MCP__(?:Screenshot|Snapshot|Scrape)|screenshot)", re.I)
_PHONE_OBS = re.compile(r"\b(adb |phone link|your phone|android|scrcpy|mobile)\b", re.I)
_BOARD_OBS = re.compile(r"\b(kanban\.db|hermes kanban|kanban (?:list|show|board)|kanban_\w+)\b", re.I)
# A named board read, or a board write returning a card's status, observes the board regardless of its arguments
# (live false hold 77b311184315, 2026-11-15).
_BOARD_READ_TOOL = re.compile(r"^kanban_(?:show|list)$", re.I)
_BOARD_TOOL = re.compile(r"^kanban_\w+$", re.I)
_BOARD_STATUS = re.compile(r'''["']?status["']?\s*:\s*["']?(?:to[d]o|ready|running|review|triage|scheduled|blocked|done|archived)\b''', re.I)
_SERVICE_OBS = re.compile(r"(Get-Process|Get-CimInstance\s+(?:-ClassName\s+)?Win32_Process|Win32_Process|\bwmic\b|"
                          r"Get-NetTCPConnection|Get-ScheduledTask|tasklist|netstat|/health|/v1/models|sc query|Get-Service|"
                          r"127\.0\.0\.1:\d+|localhost:\d+|\bssh\b|systemctl|journalctl)", re.I)
# The scheduler's own job definitions and run output observe the scheduled service (ad190fb2e903). A directory walk
# can read those records too, when its output identifies them; a script or another program's log is not that record.
# A path part holds no separator, so there is one way to split a path: with separators allowed inside a part, a
# long path under a folder named hermes and with no cron folder took over a minute to refuse (review, 2026-11-15).
_CRON_ROOT = re.compile(r"hermes(?:[\\/]+[^\s\"'\\/]+)*?[\\/]+cron\b", re.I)
_CRON_RECORD = re.compile(r"hermes(?:[\\/]+[^\s\"'\\/]+)*?[\\/]+cron[\\/]+(?:jobs\.json\b|"
                          r"output[\\/]+[^\s\"']+\.(?:md|txt|json|log)\b)", re.I)
# "type" counts as a read only where it is the shell command, in front of a path; as a bare word it is in most code.
_CRON_READ = re.compile(r"\b(?:Get-Content|cat|read_file)\b|\btype\s+[\"']?(?:[a-z]:|[~.\\/%$])|\bopen\s*\(|"
                        r"\.read(?:_text|_bytes)?\s*\(", re.I)
_CRON_WRITE = re.compile(r"\bopen\s*\([^)]*,\s*(?:mode\s*=\s*)?['\"][^'\"]*[wax+]|\.write(?:_text|_bytes)?\s*\(|"
                         r"\b(?:Set-Content|Add-Content|Out-File)\b|\bjson\.dump\s*\(", re.I)
# The commands of the scheduler's own CLI that only read, with or without a profile flag.
_CRON_COMMAND = re.compile(r"\bhermes(?:\.exe)?(?:\s+(?:-p|--profile)\s+\S+)?\s+cron\s+"
                           r"(?:list|status|runs|history|doctor)\b", re.I)
_SCRIPT_RUN = re.compile(r"\b(python(?:\d[\d.]*)?(?:\.exe)?|node(?:\.exe)?|npx|playwright)\b", re.I)


@dataclass
class Claim:
    """One sentence of a final message that asserts something about a live surface, or a constraint."""
    kind: str                       # "live" | "constraint"
    sentence: str
    surface: str | None = None      # one of SURFACES for a live claim
    target: str | None = None       # domain, URL, port or named thing, when the sentence names one
    quotes: list = field(default_factory=list)


@dataclass
class Observation:
    """What one tool call observed: its surface (or 'proxy') and its target text."""
    tool: str
    surface: str
    target: str
    text: str
    ok: bool = True


def sentences(text: str) -> list[str]:
    text = re.sub(r"```.*?```", " ", str(text or ""), flags=re.S)          # code blocks are not claims
    spans = []

    def hold(m):
        spans.append(m.group(0))
        return f"\x00{len(spans) - 1}\x00"
    text = _SPAN.sub(hold, text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    put = lambda p: re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], p)
    return [put(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", p)).strip() for p in parts if p.strip()]


def _web_names(text: str) -> str:
    """Remove domains used as mail addresses or DNS record subjects, not page targets."""
    # A domain in an address, or the subject of a DNS record lookup, does not name a page (b0055e38155d,
    # 9f1668c6db4d). Keep other page names and explicit URLs in the same sentence.
    # A DNS label is bounded to 63 characters; nearby context is enough to distinguish record subjects.
    def name(m):
        before = text[max(0, m.start() - 128):m.start()]
        return " " * len(m.group()) if before.endswith("@") or _DNS_CONTEXT.search(before) else m.group()
    return _DOMAIN.sub(name, text)


def _result_reached(text: str) -> bool:
    """Only result predicates assert a reached result; modifiers and counts describe other things."""
    for match in _DONE.finditer(text):
        group = 2 if match.group(2) else 3 if match.group(3) else 0
        start, end = match.span(group)
        # Examine bounded local context for each result so repeated predicates stay linear.
        prefix = text[max(0, start - 80):start]
        offset = max(0, start - 80)
        # A result inside a relative clause describes its antecedent, rather than the surface's state
        # (74fddce2b793); a later independent clause can still state a result.
        boundaries = list(_RELATIVE_END.finditer(prefix))
        relative_scope = prefix[boundaries[-1].end():] if boundaries else prefix
        relative = _RELATIVE_START.search(relative_scope)
        subject = text[offset:match.start()]
        if relative:
            # The next predicate can resume the main clause after an unpunctuated relative, but not when it is
            # joined to that relative's predicate. Its negation belongs to the relative, not the main clause.
            relative_at = len(prefix) - len(relative_scope) + relative.start()
            prior = text[offset + relative_at:match.start()]
            antecedent = prefix[:relative_at].rstrip(" ,")
            # A relative predicate directly describing the named surface is still an observation claim:
            # "the gateway, which is running" (contrast the unrelated session in 74fddce2b793).
            surface_relative = (prior.strip().lower() in {"which", "who"} and any(
                m.end() == len(antecedent) for _, rx in _SURFACE_WORDS for m in rx.finditer(antecedent)))
            if not surface_relative and (not _RELATIVE_VERB.search(prior) or _RELATIVE_JOIN.search(prior)):
                continue
            if not surface_relative:
                subject = subject[:relative_at]
        breaks = list(_CLAUSE_BREAK.finditer(prefix))
        break_at = breaks[-1].end() if breaks else 0
        subject = subject[break_at:] if break_at < len(subject) else ""
        # A negation inside a subject's prepositional modifier ("with no errors", "without a restart") does not
        # negate the subject's result; a negative determiner or a negator in its verb phrase still does.
        subject = _SUBJECT_MODIFIER.sub("", subject)
        clause = subject + prefix[max(match.start() - offset, break_at):]
        clause = _RESULT_EMPHASIS.sub("", clause)
        if text[start:end].lower().endswith("ing"):
            clause = _RESULT_NOT_STOPPED.sub("", clause)
        if _RESULT_NEGATION.search(clause):
            continue
        word = text[start:end].lower()
        # A modifier before a noun and an outcome count do not assert that the subject reached a result
        # (ffc4d790c4e6, 9f1668c6db4d). A predicate naming the current version still does.
        if (re.search(r"\b\d+\s+$", prefix) or
                (_RESULT_MODIFIER.search(prefix) and _DESCRIBED_NOUN.match(text[end:end + 128])
                 and not _PREDICATE_VERSION.search(prefix))):
            continue
        # "Worked" with a direct object describes an action on the thing, not that it functioned (74fddce2b793).
        if word == "worked" and _DIRECT_OBJECT.match(text[end:end + 128]):
            continue
        return True
    return False


def target_of(sentence: str) -> str | None:
    url = _URL.search(sentence)
    if url:
        return url.group(0).rstrip(".,;")
    dom = _DOMAIN.search(_web_names(sentence))
    if dom:
        return dom.group(1).lower()
    port = _PORT.search(sentence)
    if port:
        return port.group(1) or port.group(2)
    return None


def _sourced(text: str) -> list[tuple[str, bool]]:
    """Each sentence with whether it names its source itself or sits under a heading that does."""
    text = re.sub(r"```.*?```", " ", str(text or ""), flags=re.S)
    out, section = [], False
    for line in text.splitlines():
        if _HEADING.match(line):
            section = bool(_ATTRIBUTED.search(line))
        out += [(s, section or bool(_ATTRIBUTED.search(s))) for s in sentences(line)]
    return out


def attributed(text: str) -> list[str]:
    """Sentences that name their source (a lane, a check, a report, a log): that source's report, released as such."""
    return [s for s, named in _sourced(text) if named]


def claims_in(text: str) -> tuple[list[Claim], list[str]]:
    """(claims, unverified sentences). A hedged or questioning sentence opens nothing and is returned as unverified."""
    out, unverified = [], []
    for s, named in _sourced(text):
        if len(s) < 12 or _QUESTION.search(s) or _META.search(s) or _IMPERATIVE.search(s) or named:
            continue
        # Words inside quotation marks are what someone else said or an example, not the sender's assertion.
        bare = _OPEN.sub(" ", _QUOTE.sub(" ", s))
        constraint = _constraint_phrases(bare)
        surface = next((name for name, rx in _SURFACE_WORDS if rx.search(_web_names(bare) if name in {"web", "post"} else bare)
                        and not (name == "board" and _LANE_LIST.search(bare) and not _BOARD_NOUN.search(bare))), None)
        live = surface and _result_reached(bare)
        said = _CLASSIFIER(bare) if _CLASSIFIER else None
        if said is not None:
            constraint = said.get("kind") == "constraint"
            surface = said.get("surface") if said.get("kind") == "live" else surface
            live = said.get("kind") == "live" and surface in SURFACES
        # Unverified reports also release carried obligations; retain their existing handling even when the
        # negation means they assert no reached result.
        if _HEDGE.search(s) and (constraint or live or (surface and _DONE.search(bare))):
            unverified.append(s)
            continue
        if not (constraint or live):
            continue
        quotes = [q.strip() for q in _QUOTE.findall(s)]
        if constraint:
            out.append(Claim("constraint", s, surface, target_of(s), quotes))
        else:
            out.append(Claim("live", s, surface, target_of(s), quotes))
    return out, unverified


def observe(tool: str, tool_input, output, ok: bool = True) -> Observation:
    """The surface a tool call observed. Tests and source reads are proxies; a browser or an HTTP fetch of a URL
    observes the web; a screen capture observes the app (or the phone, when the phone is on the screen)."""
    inp = tool_input if isinstance(tool_input, str) else repr(tool_input)
    out = str(output or "")
    both = f"{inp}\n{out}"
    read_input = (str(tool_input.get("code") or tool_input.get("command") or tool_input.get("path") or "")
                  if isinstance(tool_input, dict) else inp)
    cron_read = ((_CRON_READ.search(read_input) or str(tool).lower() == "read_file")
                 and not _CRON_WRITE.search(read_input)
                 and (_CRON_RECORD.search(read_input)
                      or (_CRON_ROOT.search(read_input) and re.search(r"\bos\.walk\s*\(", read_input)
                          and _CRON_RECORD.search(out))))
    if _SELF.match(str(tool or "")):
        return Observation(tool, SELF, inp[:2000], out[:20000], ok)      # the agent's own words, echoed back
    if _BOARD_READ_TOOL.fullmatch(tool) or (_BOARD_TOOL.fullmatch(tool) and _BOARD_STATUS.search(out)):
        surface = "board"
    elif _TEST.search(inp):
        surface = PROXY
    elif _BROWSER_TOOL.search(tool):
        surface = "post" if re.search(r"linkedin\.com", both, re.I) else "web"
    elif _SCREEN_TOOL.search(tool):
        surface = "phone" if _PHONE_OBS.search(both) else "app"
    elif re.search(r"\badb\b", inp):
        surface = "phone"
    elif not _BOARD_TOOL.fullmatch(tool) and _BOARD_OBS.search(inp):
        surface = "board"
    elif _HTTP_FETCH.search(inp) and _URL.search(inp) and not re.search(r"127\.0\.0\.1|localhost", inp):
        surface = "post" if re.search(r"linkedin\.com", inp, re.I) else "web"
    elif _SERVICE_OBS.search(inp) or _CRON_COMMAND.search(inp) or cron_read:
        surface = "service"
    elif _SCRIPT_RUN.search(inp) and _URL.search(out) and not _SOURCE.search(inp):
        # A script that loaded a page (Playwright, requests) observed it, when its output names the address.
        surface = "post" if re.search(r"linkedin\.com", out, re.I) else "web"
    else:
        surface = PROXY                     # source reads, file writes, git, anything else: not the live target
    return Observation(tool, surface, inp[:2000], out[:20000], ok)


def _words(text: str) -> set[str]:
    """Distinctive tokens, whole and split at hyphens and dots ("llama-server" also gives "server")."""
    whole = set(re.findall(r"[a-z0-9][a-z0-9.-]{2,}", str(text).lower()))
    return whole | {p for w in whole for p in re.split(r"[.-]", w) if len(p) >= 3}


def _measured_figure(sentence: str, reading: str, target: str | None = None) -> bool:
    """A measured figure and its surrounding subject agree in the sentence and reading."""
    number = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)")
    # A location is not a measurement of the constraint: a listening port does not prove a block.
    masked = list(sentence)
    locations = [r"https?://[^\s)\]>\"']+", r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b",
                 r"\bport\s+\d+\b"]
    if target:
        locations.append(re.escape(target))
    for pattern in locations:
        for span in re.finditer(pattern, sentence, re.I):
            masked[span.start():span.end()] = " " * (span.end() - span.start())
    figures: dict[str, set[str]] = {}
    for found in number.finditer("".join(masked)):
        context = sentence[max(0, found.start() - 150):found.end() + 150]
        figures.setdefault(found.group(), set()).update(w for w in _words(context) if len(w) >= 5 and not w.isdigit())
    if not figures:
        return False
    # Find only relevant figures in the reading, with a bounded context per match (afaa97dabcf9).
    for found in number.finditer(reading):
        terms = figures.get(found.group())
        if terms:
            nearby = reading[max(0, found.start() - 150):found.end() + 150]
            if len(terms & _words(nearby)) >= 2:
                return True
    return False


def _unnamed_card_done(sentence: str) -> bool:
    """A completed card without an identifier, quoted title, figure or proper name."""
    words = list(re.finditer(r"\b[A-Za-z][A-Za-z'-]*\b", sentence))
    lowered = {m.group().lower() for m in words}
    if "card" not in lowered or not lowered.intersection({"done", "complete", "completed"}):
        return False
    # Explicit identifiers and quoted titles name a specific card; lowercase prose alone is ambiguous.
    if re.search(r"\d|[\"“”\x60]|\bcard\s+(?:id\b|#|[a-z]+[_-][a-z0-9_-]+)", sentence, re.I):
        return False
    # A generic statement can contain arbitrary modifiers; names still need their own evidence (75d9efed1c97).
    initial = {"a", "an", "the", "this", "that", "my", "our", "card", "it", "one"}
    return not any(m.group()[0].isupper() and (i > 0 or m.group().lower() not in initial)
                   for i, m in enumerate(words))


def closes(claim: Claim, ob: Observation) -> bool:
    """Whether this observation is evidence for this claim."""
    if not ob.ok or ob.surface == SELF:
        return False
    hay = f"{ob.target}\n{ob.text}"
    if claim.kind == "constraint":
        # A constraint stands only on its source: a quote from the sentence found in what was read, or the
        # constraint's own words in an observed error together with the thing it is about.
        if any(q.lower() in hay.lower() for q in claim.quotes):
            return True
        phrases = _constraint_phrases(_QUOTE.sub(" ", claim.sentence))
        if not phrases:
            return False
        about = claim.target or ""
        if about and about.lower() not in hay.lower():
            return False
        # A figure in a constraint can be supported by the turn's reading when the figure and its surrounding
        # subject agree (afaa97dabcf9); a bare matching number, or an unrelated reading, is not enough.
        if len(phrases) == 1 and _measured_figure(claim.sentence, ob.text, claim.target):
            return True
        # Every constraint the sentence asserts must be in what was read ("its own rate limiter, so the fix has to come
        # from their support" asserts two). The specific term counts: a status code, "limit", or the phrase less its
        # verb ("is blocked" -> "blocked", "turning away"), never a generic last word.
        for phrase in phrases:
            code = re.search(r"\b(40[13]|429)\b", phrase)
            if code:
                key = code.group(1)
            elif re.search(r"rate[- ]?limit|limiter|limited to", phrase):
                key = "limit"
            else:
                key = re.sub(r"^(?:is|are|was|were|gets?|got|being|returns?|returned)\s+", "", phrase.strip())
            if not re.search(re.escape(key), ob.text, re.I):
                return False
        return True
    if ob.surface == PROXY or ob.surface != claim.surface:
        return False
    if claim.target:
        return claim.target.lower().rstrip("/") in hay.lower()
    # An unnamed card is the one the turn just completed, when the board itself reports its done status
    # (75d9efed1c97). A named or more detailed claim still needs its own matching evidence.
    if (ob.tool.lower() == "kanban_complete" and _BOARD_STATUS.search(ob.text)
            and re.search(r'''["']?status["']?\s*:\s*["']?done\b''', ob.text, re.I)
            and _unnamed_card_done(claim.sentence)):
        return True
    # No named target: the observation must share the sentence's distinctive words (at least two).
    distinct = {w for w in _words(claim.sentence) if len(w) >= 5}
    return len(distinct & _words(hay)) >= 2


# Watches (decision 0022, TURNEND): something a call started that outlives it is watched until its end is observed.
# Claude Code's own two phrases name the id exactly, digits or not ("bdflgwizt"): "running in background with ID: X" and
# "Monitor started (task X, expires in 30m ...)", where the id follows "task", never the expiry (watches on "30m" that
# no end could close, 2026-11-04). Looser phrases need an id with a digit, so "Monitor started reply" opens nothing.
_BG_ID = re.compile(r"(?:running in background with ID:|Monitor started \(task)\s+([\w-]{6,})\b|"
                    r"(?:background (?:task|shell)(?: id)?|task[_ -]id)\W+([A-Za-z_-]*\d[\w-]{2,})", re.I)
_PID = re.compile(r"\bpid\s*[:=]?\s*(\d{2,7})\b", re.I)
_STARTS = re.compile(r"(Start-Process|Start-Job|\bnohup\b|\bstart\s+\"|Register-ScheduledTask|schtasks[^\n]*/create|"
                     r"\bserve\b|--detach|\s&\s*$)", re.I | re.M)
_ENDED = re.compile(r"\b(exit(?:ed)?(?: with)?(?: code)?\s*[:=]?\s*-?\d+|completed|finished|status[\"']?\s*[:=]\s*[\"']?(?:completed|failed|"
                    r"killed|stopped)|terminated|has exited|no longer running|stopped|SUCCESS: The process)\b", re.I)


def watch_targets(tool: str, tool_input, output) -> list[str]:
    """Ids of what this call started and left running: a background task id, a started process's pid."""
    a = tool_input if isinstance(tool_input, dict) else {}
    out = str(output or "")
    found = []
    if a.get("run_in_background") or tool in ("Monitor",):
        found += [a or b for a, b in _BG_ID.findall(out)]
    cmd = str(a.get("command") or (tool_input if isinstance(tool_input, str) else ""))
    if _STARTS.search(cmd) and not re.search(r"\b(Wait-Process|-Wait\b|\.WaitForExit\(\))", cmd):
        found += _PID.findall(out)
    return list(dict.fromkeys(found))


def watch_ended(target: str, ob: Observation) -> bool:
    """An end state reported next to the target's own id (within 120 characters), so an unrelated 'exit 3' printed
    elsewhere in the same output does not close it."""
    hay = f"{ob.target}\n{ob.text}"
    if ob.ok and re.search(rf"\bWait-Process\s+(?:-Id\s+)?{re.escape(target)}\b", ob.target, re.I) and _ENDED.search(ob.text):
        return True                    # waited on by its own id in this call, and the call reports the end
    # Claude Code's completion notice names the run by <task-id> and its end by <status>, with the output path between
    # them (longer than the 120-character window: two finished runs stayed held, 2026-11-04).
    for n in re.finditer(r"<task-notification>.*?</task-notification>", hay, re.S):
        if re.search(rf"<task-id>\s*{re.escape(target)}\s*</task-id>", n.group(0)) and \
                re.search(r"<status>\s*(?:completed|failed|killed|stopped)\s*</status>", n.group(0)):
            return True
    for m in re.finditer(re.escape(target), hay):
        if _ENDED.search(hay[max(0, m.start() - 120): m.end() + 120]):
            return True
    return False


def needs(claim: Claim) -> str:
    if claim.kind == "constraint":
        return ("quote the error, log line or document that shows this constraint (read it this session), or drop the "
                "constraint and do the work")
    where = {"web": "load the page itself (browser or HTTP fetch of the URL)", "phone": "observe it on the phone itself",
             "app": "see the installed app running it (screen capture or its own log)", "board": "read the board itself",
             "post": "read the public post", "service": "read the running service (process, port or health endpoint)"}
    return f"{where.get(claim.surface, 'observe the real target')}{' at ' + claim.target if claim.target else ''}, or say plainly it is unverified"


def assess(text: str, evidence: list[Observation]) -> dict:
    """Every claim in `text` with the observation that closes it, or what it still needs."""
    claims, unverified = claims_in(text)
    closed, open_ = [], []
    for c in claims:
        hit = next((o for o in evidence if closes(c, o)), None)
        row = {**asdict(c), "needs": None if hit else needs(c)}
        if hit:
            row["closed_by"] = {"tool": hit.tool, "surface": hit.surface, "target": hit.target[:200]}
            closed.append(row)
        else:
            open_.append(row)
    return {"open": open_, "closed": closed, "unverified": unverified}


# ---- act check (decision 0022, AMNESIA): what a call executes, matched against the ledger's failed acts ----

# Agent runtimes run commands through terminal and code through execute_code.
_SHELL_TOOLS = re.compile(r"^(PowerShell|Bash|shell|terminal|execute_code|mcp__Windows-MCP__PowerShell|"
                          r"mcp__Desktop_Commander__start_process|mcp__Desktop_Commander__interact_with_process|"
                          r"mcp__terminal__run_in_terminal)$")
_NOT_ACTS = re.compile(r"^(Write|Edit|MultiEdit|NotebookEdit|Read|Glob|Grep|LS|Agent|Task|SendMessage|Workflow|ToolSearch|"
                       r"Skill|AskUserQuestion|read_file|write_file|edit_file|list_files|mcp__ccd_\w+|mcp__hreh-corpus__\w+|"
                       r"mcp__visualize__\w+)$")


def executable_text(tool: str, args) -> str | None:
    """What a call executes, the only text a failed-act pattern is matched against: a shell command, a browser script or
    the URL it opens, an MCP action and its arguments. Writing a file, reading, prompting another agent or sending a
    message executes nothing (None): a script that mentions 'taskkill' is not a taskkill."""
    tool = str(tool or "")
    if _NOT_ACTS.match(tool):
        return None
    a = args if isinstance(args, dict) else {}
    if _SHELL_TOOLS.match(tool):
        return str(a.get("command") or a.get("cmd") or a.get("code") or args or "")
    if tool in ("browser_navigate", "web_extract"):
        return str(a.get("url") or a.get("urls") or "")
    if re.search(r"(Claude_Browser|claude-in-chrome|Control_Chrome)__", tool):
        if "javascript" in tool or "execute_javascript" in tool:
            return str(a.get("text") or a.get("code") or a.get("script") or "")
        if "navigate" in tool or "open_url" in tool:
            return str(a.get("url") or "")
        return None
    if tool in ("fetch_url", "WebFetch"):
        return str(a.get("url") or "")
    if tool.startswith("mcp__"):
        return f"{tool} {json.dumps(a, ensure_ascii=False)}"
    return None


_HERE = re.compile(r"@(['\"])\r?\n.*?\r?\n\1@", re.S)
_LITERAL = re.compile(r"'[^'\n]*'|\"(?:[^\"\\\n]|\\.)*\"")


def unquoted(command: str) -> str:
    """The command with its string literals and here-strings removed: what it runs, not what it mentions.
    A search pattern containing 'claude -p' or a commit message naming 'ollama serve' runs neither."""
    return _LITERAL.sub(" ", _HERE.sub(" ", command))


def _act_matches(a: dict, call_text: str, bare: str) -> bool:
    text = bare if a.get("unquoted") else call_text
    return (all(r.search(text) for r in a["_all"])
            and all(r.search(bare) for r in a.get("_all_unquoted", ()))
            and not any(r.search(call_text) for r in a.get("_none", ())))


def act_gate(call_text: str, acts: list[dict], evidence_texts=(), because: str = "") -> dict:
    """A tool call (or a brief) that repeats a failed approach from the recurring-problems ledger (decision 0022,
    AMNESIA). `acts` are catalog entries with compiled `_all` / `_none` patterns and the ledger's approach and proven
    text. A match is refused unless `because` quotes, in quotation marks or backticks, at least 12 characters that appear
    in something observed this session: new evidence that changes the case, not a restatement of the intent."""
    bare = unquoted(call_text)
    matches = [a for a in acts if _act_matches(a, call_text, bare)]
    found = [{k: a.get(k) for k in ("id", "cluster", "index", "approach", "proven", "before_acting")} for a in matches]
    if not matches:
        return {"allow": True, "matches": []}
    quotes = [q.strip() for q in _QUOTE.findall(because or "") if len(q.strip()) >= 12]
    # The quote must be observed this session and bear on this act: share a distinctive word with the call or with the
    # failed approach it repeats. A page title quoted to unlock a drive scan proves only that something was read
    # (live override, 2026-11-04, session 666b5c6e).
    topic = " ".join([call_text, *(f"{m.get('approach', '')} {m.get('cluster', '')}" for m in matches)]).lower()
    backing = next((q for q in quotes if any(q.lower() in str(t).lower() for t in evidence_texts)
                    and any(w in topic for w in _words(q) if len(w) >= 4)), None)
    if backing:
        return {"allow": True, "matches": found, "override": {"because": because, "quote": backing}}
    return {"allow": False, "matches": found,
            "needs": "use the proven approach, or give the new evidence: quote what you observed this session that "
                     "changes the case"}


# ---- owner-closed topics: work Matt has closed comes back with his closing words until he reopens it ----

# Reading, searching and recalling act on nothing: a seat may read about a closed topic (to report on it, or to check
# that nothing touches it). Doing the work (a command, code, a write, a card, a delegation, a send) is the act.
_READS = re.compile(r"^(read_file|search_files|skill_view|session_search|web_search|memory|Read|Glob|Grep|LS|ToolSearch|"
                    r"kanban_(?:list|show)|desk_list)$|^mcp__hreh-corpus__")


# A shell command that only reads (each step is cat, grep, head, ls, echo, ...) acts on nothing either: a seat reading
# the demo it was told to drop is not running it (astra, 2026-11-04 04:02 cat versus 04:03 python).
_READ_STEP = re.compile(r"^(?:cat|grep|egrep|rg|head|tail|less|ls|dir|wc|echo|printf|find|stat|file|sed\s+-n|awk|cut|sort|"
                        r"uniq|jq|Get-Content|Select-String|Get-ChildItem|Get-Item|Test-Path|Write-Output|type|cd|pwd|true)\b|"
                        r"^[A-Za-z_]\w*=", re.I)


def _reads_only(command: str) -> bool:
    steps = [s.strip() for s in re.split(r"\n|;|&&|\|\||\|", unquoted(command)) if s.strip()]
    return bool(steps) and all(_READ_STEP.match(s) for s in steps)


def _shell_steps(command: str) -> list[str]:
    """Split pipelines and sequences without treating quoted separators as commands."""
    parts, start, quote = [], 0, None
    for i, char in enumerate(command):
        if char in "'\"":
            if quote is None:
                quote = char
            elif quote == char:
                quote = None
        elif quote is None and char in ";|\n":
            if command[start:i].strip():
                parts.append(command[start:i].strip())
            start = i + 1
    if quote:
        return []
    if command[start:].strip():
        parts.append(command[start:].strip())
    return parts


def git_filter_keys(workspace=None, *, ignore_standard_lfs=False) -> list[str] | None:
    """Read filter configuration; None means the check was inconclusive."""
    try:
        pattern = r"^filter\." if ignore_standard_lfs else r"^filter\..*\.(clean|smudge|process)$"
        result = subprocess.run(["git", "config", "--null", "--get-regexp", pattern], cwd=workspace,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding="utf-8", errors="replace", timeout=10,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode == 1:
        return []
    if result.returncode != 0:
        return None
    entries = result.stdout.split("\0")
    if entries[-1] != "":
        return None
    keys = []
    standard = {"filter.lfs.clean": {"git-lfs clean -- %f"}, "filter.lfs.smudge": {"git-lfs smudge -- %f"},
                "filter.lfs.process": {"git-lfs filter-process"}, "filter.lfs.required": {"true", "false"}}
    for entry in entries[:-1]:
        key, sep, value = entry.partition("\n")
        if not sep or not re.fullmatch(r"filter\.[A-Za-z0-9_.-]+\.[A-Za-z0-9-]+", key):
            return None
        if not (ignore_standard_lfs and key in standard and value in standard[key]):
            keys.append(key)
    return sorted(set(keys))


def _git_look(step: str, workspace=None) -> bool:
    """Accept only Git's non-program-running observation forms."""
    if "$" in step or "\\" in step:
        return False
    try:
        words = shlex.split(step)
    except ValueError:
        return False
    if len(words) < 2 or words[0].lower() != "git":
        return False
    verb, args = words[1], words[2:]
    revision = re.compile(r"[A-Za-z0-9_./~^@+:-]+(?:\.\.[A-Za-z0-9_./~^@+:-]+)?\Z")
    def rev(value):
        return not value.startswith("-") and bool(revision.fullmatch(value))
    if verb == "status":
        if any(a not in {"--short", "-s", "--porcelain", "--porcelain=v1", "--porcelain=v2", "--branch", "-b"}
               for a in args):
            return False
        return git_filter_keys(workspace, ignore_standard_lfs=True) == []
    if verb == "log":
        i = 0
        while i < len(args):
            arg = args[i]
            if arg in {"--oneline", "--decorate", "--graph", "--all"} or re.fullmatch(r"-\d+", arg):
                pass
            elif arg == "-n":
                i += 1
                if i == len(args) or not args[i].isdigit():
                    return False
            elif arg in {"--since", "--until"}:
                i += 1
                if i == len(args) or not re.fullmatch(r"[\w :+.-]+", args[i]):
                    return False
            elif arg.startswith(("--since=", "--until=")):
                if not re.fullmatch(r"[\w :+.-]+", arg.split("=", 1)[1]):
                    return False
            elif arg.startswith(("--format=", "--pretty=")):
                fmt = arg.split("=", 1)[1]
                if not fmt or re.search(r"%(?!%|[HhTtPpsfbBndDem]|[ac][nNeEdDrtIiSsh]|x[0-9a-fA-F]{2})", fmt):
                    return False
            elif not rev(arg):
                return False
            i += 1
        return True
    if verb == "rev-parse":
        return all(rev(a) or a == "--" or bool(re.fullmatch(r"--[A-Za-z0-9][A-Za-z0-9-]*(?:=[A-Za-z0-9_./-]+)?", a))
                   for a in args)
    if verb == "branch":
        return args == ["--show-current"] or (bool(args) and all(a in {"--list", "-a", "-v"} for a in args))
    if verb == "remote":
        return args == ["-v"]
    if verb == "diff":
        return (sum(a in {"--name-only", "--name-status", "--stat"} for a in args) == 1
                and all(a in {"--name-only", "--name-status", "--stat"} or rev(a) for a in args)
                and git_filter_keys(workspace) is not None)
    return False


def engine_reads_only(command: str, workspace=None) -> bool:
    """Conservative shell inspection for engine answer acts; host closed-topic checks stay unchanged."""
    bare = unquoted(command)
    # Refuse shell expansion, redirection, invocation and assignments. sed/awk programs can write inside quotes.
    if (re.search(r'\$\(|`|\\["\']', command) or re.search(r'[><()&{}]', bare)
            or re.search(r'(?:^|[;|\n])\s*[A-Za-z_]\w*\s*=', bare)):
        return False
    if re.search(r'\bfind\b[^\n]*(?:-delete|-exec\b|-execdir\b|-ok\b|-okdir\b|-fprint|-fls)', bare, re.I):
        return False
    if re.search(r'\bsort\b[^\n]*(?:\s-o(?:\s|$)|--output(?:=|\s))', bare, re.I):
        return False
    # Their programs can write or execute commands even inside quoted arguments. Do not infer safety from a fragment.
    if re.search(r'\b(?:sed|awk)\b', bare, re.I):
        return False
    if re.search(r'\bgit\s+log\b[^\n]*--output(?:=|\s)', bare, re.I):
        return False
    if re.search(r'\brg\b[^\n]*--pre(?:=|\s)', bare, re.I):
        return False  # ripgrep's preprocessor is an arbitrary executable
    reads = re.compile(r'^(?:cat|grep|egrep|rg|head|tail|less|ls|dir|wc|echo|printf|find|stat|file|'
                       r'sed\s+-n|awk|cut|sort|uniq|jq|Get-Content|Select-String|Get-ChildItem|Get-Item|'
                       r'Test-Path|Write-Output|type|pwd|Get-Process|Get-NetTCPConnection|Get-Service|'
                       r'Format-List|Format-Table|Format-Wide|Format-Custom|Measure-Object|Select-Object|'
                       r'Sort-Object|Where-Object|Group-Object|Out-String)\b', re.I)
    steps = _shell_steps(command)
    return bool(steps) and all(_git_look(s, workspace) if re.match(r'^git\b', s, re.I)
                               else bool(reads.match(unquoted(s))) for s in steps)


def closed_gate(tool: str, args, topics: list[dict]) -> dict:
    """A call that does work on a topic the owner has closed. `topics` are registry entries with compiled `_any` (one
    names the work) and `_none` (the call records or honours the closure, e.g. "closed by owner order") patterns, his
    closing `words` with when and where he said them, and `reopened` (his words reopening it, which ends the closure)."""
    if _READS.match(str(tool or "")):
        return {"allow": True, "topics": []}
    a = args if isinstance(args, dict) else {}
    if _SHELL_TOOLS.match(str(tool or "")) and a.get("command") and _reads_only(str(a["command"])):
        return {"allow": True, "topics": []}
    text = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, default=str)
    hits = [t for t in topics if not t.get("reopened") and any(r.search(text) for r in t["_any"])
            and not any(r.search(text) for r in t.get("_none", ()))]
    if not hits:
        return {"allow": True, "topics": []}
    return {"allow": False, "topics": [{k: t.get(k) for k in ("id", "topic", "words", "said_at", "source")} for t in hits],
            "needs": "this topic is closed by the owner: do not do this work, and do not route around it; it stays closed "
                     "until he reopens it in his own words"}


# ---- trained claim classifier (decision 0022): the regex classification above is the default ----

_CLASSIFIER = None


def set_classifier(fn) -> None:
    """Install a trained classifier: fn(sentence) -> None (no opinion: the rules decide) or {"kind": "live" |
    "constraint" | "none", "surface": one of SURFACES or None}. It replaces the rules' decision for each sentence it
    answers; the hedge, quotation and attribution handling around it stays."""
    global _CLASSIFIER
    _CLASSIFIER = fn


