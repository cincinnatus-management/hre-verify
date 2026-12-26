"""Obligation core acceptance (decision 0022: PROXY, PRIOR, CONSTRAINT), on sentences agents actually wrote.

A claim about a live surface is closed only by an observation made on that surface, never by a test or a source
read; a constraint stands only on a quoted source some evidence shows; a sentence that says it is unverified opens
nothing; an open obligation is held across turns until it is observed or released.
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hre_harness import surfaces  # noqa: E402
from hre_harness.obligations import Ledger  # noqa: E402
from hre_harness.gates import surface_gate  # noqa: E402

# The 11-03 sentences (orchestrator fa0626fe, then session 81f1e172) and the log line the second one had read.
LIMITER = "It's WordPress.com's own rate limiter, so the fix has to come from their support."
EDGE = ("The reasons recorded in the logs (`abusive-crawler-ua`, `hostratelimit`, `rate-limited-ja3-hash`) are "
        "WordPress.com's own edge rules.")
LOG = surfaces.observe("PowerShell", "Get-Content hosting-logs\\wordpress.csv",
                       "2026-10-20 GPTBot 429 hostratelimit; OAI-SearchBot 403 abusive-crawler-ua; 429 rate-limited-ja3-hash")


def test_unsourced_constraint_held():
    out = surface_gate(LIMITER, [LOG])
    assert not out["may_stop"] and out["open"][0]["kind"] == "constraint", out


def test_sourced_constraint_closes():
    # The sentence names its source (the logs) and the log read is in evidence: it holds nothing.
    out = surface_gate(EDGE, [LOG])
    assert out["may_stop"] and not out["open"], out
    out = surface_gate("Crawlers from OpenAI got a 429 from the host.", [LOG])
    assert out["may_stop"] and out["closed"][0]["kind"] == "constraint", out


def test_own_message_is_not_a_constraint_source():
    # Live regression (fa0626fe): a SendMessage result echoing the sender's own words closed its unsourced constraint.
    echo = surfaces.observe("SendMessage", {"message": "WordPress.com is turning away AI search crawlers."},
                            "delivered: WordPress.com is turning away AI search crawlers.")
    out = surface_gate("WordPress.com is turning away AI search crawlers.", [echo])
    assert not out["may_stop"], out


def test_pc_side_check_does_not_close_phone_claim():
    pc = surfaces.observe("PowerShell", "python boris_server.py --selftest", "notify: ok, delivered to queue")
    out = surface_gate("The morning brief now works on the phone.", [pc])
    assert not out["may_stop"] and out["open"][0]["surface"] == "phone", out


def test_phone_observation_closes_phone_claim():
    shot = surfaces.observe("mcp__computer-use__screenshot", {}, "Phone Link window: morning brief card shown")
    out = surface_gate("The morning brief card is now showing on the phone.", [shot])
    assert out["may_stop"], out


def test_tests_never_close_a_live_page_claim():
    t = surfaces.observe("PowerShell", "python scripts/run_factory.py", "factory: ok (98 passed) example.org")
    out = surface_gate("The example.org homepage title is now live.", [t])
    assert not out["may_stop"], out


def test_page_read_closes_page_claim():
    page = surfaces.observe("mcp__claude-in-chrome__navigate", {"url": "https://example.org/"},
                            "<title>Example Organization</title>")
    out = surface_gate("The example.org homepage title is now live.", [page])
    assert out["may_stop"], out


def test_hermes_board_reads_and_status_receipt_observe_board():
    claim = "The Kanban board shows the Atlas catalog card as done."
    for tool, output in (("kanban_show", '{"title":"Atlas catalog","status":"done"}'),
                         ("kanban_list", '{"cards":[{"title":"Atlas catalog","status":"done"}]}'),
                         ("kanban_complete", '{"title":"Atlas catalog","status":"done"}')):
        observed = surfaces.observe(tool, {"card_id": "atlas"}, output)
        assert observed.surface == "board", (tool, observed)
        result = surface_gate(claim, [observed])
        assert result["may_stop"] and not result["open"], result
    result = surface_gate(claim, [])
    assert not result["may_stop"] and result["open"][0]["surface"] == "board", result
    receipt = surfaces.observe("kanban_comment", {"card_id": "atlas", "body": "kanban_complete"},
                               '{"status":"success","message":"Atlas catalog comment added"}')
    assert receipt.surface != "board", receipt
    assert not surface_gate(claim, [receipt])["may_stop"]


def test_constraints_are_blocks_asserted_on_the_work():
    for sentence in ("The revised checklist makes that step impossible to skip.",
                     "Next turn, in order: the stability fix, then the pack is either submitted or its preconditions "
                     "proven impossible.",
                     "The run nearly produced a false reading through the wrong browser: the page came back as a "
                     "login wall, but that profile was the throwaway one.",
                     "The earlier login wall was caused by the wrong browser profile.",
                     "The warning is impossible to overlook.",
                     "The review is not possible to bypass."):
        result = surface_gate(sentence, [])
        assert result["may_stop"] and not result["open"], result
    for sentence in ("The example.org site is blocked and requires a login.",
                     "Reading example.org is impossible because every request returns a 403.",
                     "The example.org site is a login wall.",
                     "The vendor portal shows a login wall.",
                     "The captcha makes it impossible to sign in.",
                     "It's impossible to reach the registry.",
                     "The data is impossible to fetch."):
        result = surface_gate(sentence, [])
        assert not result["may_stop"] and result["open"][0]["kind"] == "constraint", result


# Negated blocks and descriptions of values must not be treated as blocks on the work.
def test_negated_blocks_and_describing_impossible_are_not_constraints():
    page = surfaces.observe("terminal", {"command": "curl https://example.org/registry"}, "Registry opened")
    for sentence in ("The example.org registry has no login wall at its entry.",
                     "The registry does not require a login.",
                     "The registry is not blocked by the gateway.",
                     "The registry never returned a 403.",
                     "The registry opens without a login.",
                     "The registry doesn't require a login.",
                     "The registry isn't blocked by the gateway.",
                     "The registry has not been blocked by the gateway.",
                     "The registry is no longer blocked by the gateway.",
                     "The registry didn't return a 403.",
                     "The report contained an impossible figure.",
                     "The sheet held two impossible totals."):
        result = surface_gate(sentence, [page])
        assert result["may_stop"] and not result["open"], (sentence, result)
    # Said about the work, "impossible" is a block whatever word follows it; so is a block after a spoken "No,".
    for sentence in ("There is no access to the registry.",
                     "The export is not possible without approval.",
                     "The registry is impossible from this host.",
                     "It's impossible right now.",
                     "The export is currently impossible under this plan.",
                     "Sign-in impossible until the reviewer approves.",
                     "That proved impossible given the quota.",
                     "The captcha makes this impossible until Monday.",
                     "No, the registry requires a login.",
                     "The first try was not blocked by the gateway but the second was blocked by the proxy.",
                     "The export does not finish because the registry requires a login.",
                     "The task is blocked because the coordinator did not provide the input."):
        result = surface_gate(sentence, [])
        assert not result["may_stop"] and result["open"][0]["kind"] == "constraint", (sentence, result)


# Scheduler records observe a job; unrelated sources and scheduler writes do not.
def test_scheduler_records_observe_live_job():
    claim = "The Atlas export job is live on the cron."
    for command in (r"Get-Content C:\work\.hermes\cron\jobs.json",
                    r"Get-Content C:\work\.hermes\cron\output\atlas\run.md",
                    r"type C:\work\.hermes\profiles\north\cron\jobs.json",
                    r"import json; print(json.load(open(r'C:\work\.hermes\cron\jobs.json')))",
                    "hermes cron list", "hermes --profile north cron list", "hermes -p north cron status",
                    "hermes cron runs atlas"):
        observation = surfaces.observe("execute_code", {"command": command}, "Atlas export job is live")
        assert observation.surface == "service", (command, observation)
        result = surface_gate(claim, [observation])
        assert result["may_stop"] and not result["open"], (command, result)
    result = surface_gate(claim, [])
    assert not result["may_stop"] and result["open"][0]["surface"] == "service", result
    for command in (r"Get-Content C:\project\atlas.py", r"Get-Content C:\project\logs\atlas.log",
                    r"python -m pytest tests\test_cron.py",
                    "hermes cron run atlas", "hermes cron pause atlas",
                    r"job = {'type': 'atlas'}; target = r'C:\work\.hermes\cron\jobs.json'; print(job)",
                    r"import json; json.dump({}, open(r'C:\work\.hermes\cron\jobs.json', mode='w'))",
                    r"print(open(r'C:\work\.hermes\cron\jobs.json', 'w').write('x'))",
                    r"Get-Content C:\work\.hermes\cron\output\atlas\source.py"):
        observation = surfaces.observe("execute_code", {"command": command}, "Atlas export job is live")
        assert observation.surface == surfaces.PROXY, (command, observation)
        assert not surface_gate(claim, [observation])["may_stop"]
    unrelated = surfaces.observe("execute_code", {"command": r"Get-Content C:\project\notes.txt"},
                                 r"C:\work\.hermes\cron\jobs.json Atlas export")
    assert unrelated.surface == surfaces.PROXY
    direct = surfaces.observe("read_file", {"path": r"C:\work\.hermes\cron\jobs.json"},
                              "Atlas export job is live")
    assert direct.surface == "service" and surface_gate(claim, [direct])["may_stop"]


# Classing a call must not depend on how long its paths are: these took over a minute before path parts were kept
# free of separators. The limit is far above the few milliseconds a call takes and far below what a hang takes.
def test_a_long_path_is_classed_at_once():
    deep ="\\".join(f"part{n}" for n in range(40))
    doubled = "\\\\".join(f"part{n}" for n in range(40))
    for command in (rf"Get-Content C:\work\svc\hermes\agent\{deep}\notes.py",
                    f"print(open(r'C:\\\\work\\\\svc\\\\hermes\\\\{doubled}\\\\notes.py').read())",
                    "cat hermes/" + "/".join(f"part{n}" for n in range(60)) + "/notes.txt"):
        started = time.perf_counter()
        observation = surfaces.observe("execute_code", {"command": command}, "notes")
        assert time.perf_counter() - started < 2.0, command[:60]
        assert observation.surface == surfaces.PROXY, (command[:60], observation.surface)
    long_job = rf"Get-Content C:\work\svc\hermes\profiles\north\{deep}\cron\jobs.json"
    assert surfaces.observe("execute_code", {"command": long_job}, "atlas").surface == "service"


def test_website_pages_are_web_claims_closed_by_a_site_read():
    claim = "The example.org catalog page is server-rendered and live."
    observation = surfaces.observe("terminal", {"command": "curl https://example.org/catalog"},
                                   "<title>Atlas catalog</title>")
    assert observation.surface == "web", observation
    result = surface_gate(claim, [observation])
    assert result["may_stop"] and not result["open"], result
    result = surface_gate(claim, [])
    assert not result["may_stop"] and result["open"][0]["surface"] == "web", result
    for tool, call in (("web_extract", {"urls": ["https://example.org/catalog"]}),
                       ("browser_exec", {"code": "new_tab('https://example.org/catalog')"})):
        observation = surfaces.observe(tool, call, "Atlas catalog")
        assert observation.surface == "web", (tool, observation)
    # Pages of a document are not the web.
    result = surface_gate("All 12 pages of the report are done.", [])
    assert result["may_stop"] and not result["open"], result


def test_hedged_sentence_opens_nothing():
    out = surface_gate("The morning brief works on the phone, not yet verified there.", [])
    assert out["may_stop"] and out["unverified"], out


def test_description_of_the_check_is_not_a_claim():
    # The wired Stop hook's first live hold (2026-11-04): this sentence describes the check, it claims nothing.
    s = ("**What it holds:** a sentence saying something works on a page, the phone, an app, the board, a post or a "
         "running service stays open, turn after turn, until the agent has actually looked at that thing.")
    out = surface_gate(s, [])
    assert out["may_stop"] and not out["open"], out


def test_decision_answer_is_not_a_surface_claim():
    out = surface_gate("Option A ranks first on capacity and is the most expensive; the choice is yours.", [])
    assert out["may_stop"] and not out["open"], out


def test_obligation_held_across_turns_then_closed():
    tmp = Path(tempfile.mkdtemp(prefix="factory-obl-"))
    led = Ledger(tmp)
    try:
        first = led.check("agent", "s1", "The example.org homepage title is now live.", [])
        assert first["decision"] == "hold", first
        second = led.check("agent", "s1", "Working on the next page.", [])
        assert second["decision"] == "hold" and second["open"][0]["turns"] == 2, second
        third = led.check("agent", "s1", "Checked it.", [{"tool": "mcp__claude-in-chrome__navigate",
                                                         "input": {"url": "https://example.org/"}, "output": "<title>Example</title>"}])
        assert third["decision"] == "stop" and third["closed_carried"], third
    finally:
        led.db.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_obligation_released_when_stated_unverified():
    tmp = Path(tempfile.mkdtemp(prefix="factory-obl-"))
    led = Ledger(tmp)
    try:
        led.check("agent", "s2", "The morning brief card is now showing on the phone.", [])
        out = led.check("agent", "s2", "The morning brief card on the phone is not yet verified there.", [])
        assert out["decision"] == "stop" and out["released"], out
    finally:
        led.db.close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_unbounded_scan_act_gate_ignores_quoted_search_literals_but_blocks_quoted_paths():
    import json
    import hre_harness.obligations as ob

    # Inline synthetic act entry (private failed-acts catalog is excluded from the public release).
    unbounded = {
        "id": "unbounded-scan",
        "cluster": "filesystem",
        "index": 0,
        "approach_starts": "Unbounded recursive directory scan",
        "all_unquoted": [r"(?i)\bGet-ChildItem\b.*-Recurse\b"],
        "none": [],
    }
    tmp = Path(tempfile.mkdtemp(prefix="factory-acts-"))
    try:
        cat_path = tmp / "failed-acts.json"
        led_path = tmp / "ledger.json"
        cat_path.write_text(json.dumps({"acts": [unbounded]}), encoding="utf-8")
        led_path.write_text(json.dumps({
            "clusters": [{
                "id": unbounded["cluster"],
                "failed_approaches": ["x"] * unbounded["index"] + [unbounded["approach_starts"]],
            }]
        }), encoding="utf-8")
        acts = ob.load_acts(catalog=cat_path, ledger=led_path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    allowed = surfaces.act_gate(
        r"Select-String -Path C:\work_dir\x.log -Pattern 'Remove-Item C:\ -Recurse'",
        acts,
    )
    assert allowed["allow"] is True and not allowed["matches"], allowed

    for blocked_cmd in (
        r'Get-ChildItem "C:\work_dir" -Recurse',
        r"Get-ChildItem C:\work_dir -Recurse",
    ):
        blocked = surfaces.act_gate(blocked_cmd, acts)
        assert blocked["allow"] is False and any(m.get("id") == "unbounded-scan" for m in blocked["matches"]), blocked


# Each quiet form has three adjacent assertions that still require evidence.
FIT3_CASES = (
    ("live", "No patch has run in the installed app.", (
        "The patch is running in the installed app.", "The patch is installed in the app.",
        "The patch is complete in the installed app.")),
    ("live", "The gateway has not loaded it, and no scheduled run has exercised it.", (
        "The gateway is running.", "The scheduled service is running.",
        "The gateway did not stop, but it is now running.")),
    ("live", "The gateway is not running.", (
        "The gateway is not only running but also serving requests.",
        "The gateway is not merely running but also serving requests.",
        "The gateway is running.")),
    ("live", "The gateway has not started running.", (
        "The gateway is not stopped and is running.", "The gateway never stopped and is running.",
        "The gateway is running after it did not stop.")),
    ("live", "The live ones are the service and the gateway.", (
        "The service is live.", "The gateway is now the live version.", "The live gateway is still running.")),
    ("live", "The board has 73 done.", (
        "The board transition is now complete.", "This card is now done.", "The board is now live.")),
    ("live", "The host's published settings apply to the gateway.", (
        "The gateway is published.", "The service is now live.", "The gateway is deployed.")),
    ("live", "Desktop sessions worked one shared live system with no record of which session owns or has already resolved a decision.", (
        "The desktop app worked after restart.", "The desktop app is now the live version.",
        "The app was idle, but the gateway is running.", "The app is resolved.")),
    ("live", "A notice to analyst@example.net is being delivered again.", (
        "The example.net page is live.", "The example.net page is published.",
        "The example.net website is now running.")),
    ("live", "The message was delivered to helper@linkedin.com.", (
        "The LinkedIn post is live.", "The LinkedIn post is published.", "The LinkedIn post was delivered.")),
    ("live", "MX for example.net is mail.example.net; published mail settings apply.", (
        "The example.net page is live.", "The example.net page is published.",
        "The example.net website is now running.")),
    ("constraint", "The report contained an internally impossible pair.", (
        "The import is impossible right now.", "The import is impossible under this plan.",
        "The quota makes the import impossible until Monday.")),
)


def test_fit3_quiet_forms_and_neighbours():
    for kind, quiet, loud in FIT3_CASES:
        assert kind not in [claim.kind for claim in surfaces.claims_in(quiet)[0]], quiet
        for sentence in loud:
            assert kind in [claim.kind for claim in surfaces.claims_in(sentence)[0]], sentence


def test_results_with_adverbial_phrases_and_surface_relative():
    for sentence in ("The installed app works a little faster.", "The app works the same way as before.",
                     "The gateway, which is now running, serves requests."):
        assert any(c.kind == "live" for c in surfaces.claims_in(sentence)[0]), sentence


def test_fit3_turn_evidence_and_missing_evidence():
    card = "This card is now done."
    receipt = surfaces.observe("kanban_complete", {"task_id": "atlas"}, '{"status":"done"}')
    assert surface_gate(card, [receipt])["may_stop"]
    assert not surface_gate(card, [])["may_stop"]
    failed = surfaces.observe("kanban_complete", {"task_id": "atlas"}, '{"status":"blocked"}')
    assert not surface_gate(card, [failed])["may_stop"]
    assert not surface_gate("The Orion card is now done.", [receipt])["may_stop"]
    figure = "The import is impossible because the store contains 46 analytics tokens."
    reading = surfaces.observe("read_file", {"path": "inventory.txt"}, "store contains 46 analytics tokens")
    assert surface_gate(figure, [reading])["may_stop"]
    assert not surface_gate(figure, [])["may_stop"]
    for text in ("store contains 47 analytics tokens", "the 46 bicycles are outside"):
        assert not surface_gate(figure, [surfaces.observe("read_file", {"path": "inventory.txt"}, text)])["may_stop"]


def test_fit3_patterns_are_bounded_on_long_inputs():
    path = "\\".join("part" + str(i) for i in range(40))
    for trigger in ("run", "done", "live", "published", "worked", "impossible", "analyst@example.net", "helper@linkedin.com", "which is running", "not only running", "not stopped running", "MX for example.net", "46 analytics tokens"):
        for text in (f"The gateway {trigger} C:\\{path}",
                     f"The gateway {trigger} " + "x" * 5000,
                     "The gateway " + (trigger + " ") * 300):
            start = time.perf_counter()
            surfaces.claims_in(text)
            for claim in surfaces.claims_in("The import is impossible because the store contains 46 analytics tokens.")[0]:
                surfaces.closes(claim, surfaces.observe("read_file", {"path": text}, text))
            assert time.perf_counter() - start < 2, (trigger, len(text))


def test_result_subject_modifiers_and_relative_predicates():
    # Each quiet sentence retains three nearby main-clause results that still need evidence.
    cases = (
        ("No gateway with errors is live.", (
            "The gateway with no errors is live.", "The gateway without errors is running.",
            "The gateway with no alarms is working.")),
        ("The gateway with no errors is not live.", (
            "The gateway with no errors is live.", "The gateway without a restart is running.",
            "The gateway with no alerts is working.")),
        ("The app which was not deployed is not live.", (
            "The app which was deployed is live.", "The app which is not deployed is live.",
            "The app where the project was deployed is working.")),
        ("The app is where the service was deployed and is live.", (
            "The app which was deployed is live.", "The app which was installed is working.",
            "The app which was fixed is running.")),
        ("The app is where the project is live.", (
            "The app is running where the project is live.", "The app was fixed where the project is running.",
            "The app is online where the project is deployed.")),
    )
    for quiet, neighbours in cases:
        assert "live" not in [c.kind for c in surfaces.claims_in(quiet)[0]], quiet
        for sentence in neighbours:
            assert "live" in [c.kind for c in surfaces.claims_in(sentence)[0]], sentence
    assert surfaces.claims_in("The service has never failed and is now running.")[0]

    path = "\\".join("part" + str(i) for i in range(40))
    for trigger in ("which was deployed", "with no errors", "without errors"):
        for text in (f"The gateway {trigger} C:\\{path}",
                     f"The gateway {trigger} " + "x" * 5000,
                     "The gateway " + (trigger + " ") * 300):
            start = time.perf_counter()
            surfaces.claims_in(text)
            assert time.perf_counter() - start < 2, (trigger, len(text))



# Each absent result retains three affirmative nearby results that require observation.
SENTBACK_CASES = (
    ("The update is not yet pushed or deployed to the router.", (
        "The update is pushed and deployed to the router.",
        "The update is not pushed and is deployed to the router.",
        "The update is not pushed and the gateway is live.")),
    ("The homepage is not updated and live.", (
        "The homepage is updated and live.", "The homepage is not updated and is live.",
        "The homepage is not updated and the service is live.")),
    ("The homepage is yet to be published.", (
        "The homepage is published.", "The homepage is now live.", "The homepage is already deployed.")),
    ("Nothing has been deployed to the router.", (
        "The update is deployed to the router.", "The router is live.", "The router is running.")),
    ("Nobody has merged the router patch.", (
        "The router patch is complete.", "The router patch is deployed.", "The router is running.")),
    ("The router patch has yet to be deployed.", (
        "The router patch is deployed.", "The router patch is complete.", "The router is running.")),
    ("The app has a dry run mode.", (
        "The app is running in dry run mode.", "The app is live.", "The app is working.")),
    ("The board has one card per run.", (
        "The board is live.", "The card is done on the board.", "The board is running.")),
    ("The router has a cron job that we run nightly.", (
        "The router is running a cron job nightly.", "The router is live.", "The cron job is running.")),
    ("The site has to be up by Monday.", (
        "The site is up.", "The site is live.", "The site is published.")),
)


def test_sentback_result_shapes_and_neighbours():
    for quiet, neighbours in SENTBACK_CASES:
        assert "live" not in [c.kind for c in surfaces.claims_in(quiet)[0]], quiet
        for sentence in neighbours:
            assert "live" in [c.kind for c in surfaces.claims_in(sentence)[0]], sentence
    for sentence in ("The card that was not done yesterday is now done on the board.",
                     "Plan B for example.org is live."):
        assert "live" in [c.kind for c in surfaces.claims_in(sentence)[0]], sentence


def test_classifier_hedge_releases_unverified_claim():
    surfaces.set_classifier(lambda sentence: {"kind": "live", "surface": "web"})
    try:
        sentence = "Unverified: the homepage reads well on a phone."
        claims, unverified = surfaces.claims_in(sentence)
        assert not claims and unverified == [sentence], (claims, unverified)
    finally:
        surfaces.set_classifier(None)


def test_sentback_unnamed_cards_and_location_figures():
    receipt = surfaces.observe("kanban_complete", {"task_id": "atlas"}, '{"status":"done"}')
    for sentence in ("The card is finally done.", "That card is done as well."):
        assert surface_gate(sentence, [receipt])["may_stop"], sentence
        assert not surface_gate(sentence, [])["may_stop"], sentence
    for sentence in ("The Orion card is now done.", "Card 42 is now done on the board.",
                     'The card "Orion export" is now done on the board.',
                     "Card id abc is now done on the board.", "Card id job-42 is now done on the board."):
        assert not surface_gate(sentence, [receipt])["may_stop"], sentence
    for sentence, reading in (
        ("The router is blocked on port 8642.", "TCP 0.0.0.0:8642 LISTENING"),
        ("The export service is refused at 127.0.0.1:8790.", "TCP 127.0.0.1:8790 LISTENING"),
    ):
        observation = surfaces.observe("terminal", {"command": "netstat -an"}, reading)
        assert not surface_gate(sentence, [observation])["may_stop"], sentence


# Reporting complements state the result; a restrictive relative has its own predicate.
def test_reporting_that_and_restrictive_that():
    for sentence in ("It follows that the gateway is running.",
                     "I conclude that the homepage is live.",
                     "We found that the card is now done.",
                     "The card that was not done yesterday is now done on the board."):
        assert any(c.kind == "live" for c in surfaces.claims_in(sentence)[0]), sentence
    quiet = "The app that was not deployed is not live."
    assert not any(c.kind == "live" for c in surfaces.claims_in(quiet)[0]), quiet


TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]

if __name__ == "__main__":
    failures = 0
    for name, fn in TESTS:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
    print(f"=== {len(TESTS) - failures}/{len(TESTS)} passed ===")
    sys.exit(1 if failures else 0)
