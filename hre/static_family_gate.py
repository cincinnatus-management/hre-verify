"""Static family-satisfiability gate, engine-side (v2 rules).
Derived from the engine's own operator signatures (default_registry): a
family is UNSATISFIABLE-BY-CONSTRUCTION when a REQUIRED parameter is
numeric-binding and the text supplies neither digits nor degree hedges.
Hedge words keep fuzzy satisfiable via the documented hedge->degree
convention (owner spec: "Terms like 'mostly' and 'somewhat' are part of
the logic") - a documented translation convention, not invented evidence;
bare invention is what grounding correctly strips (v9/v10 evidence,
card t_bb076925 atts 1287/1288 + v9_verdict.json b56fc0d3381fa6b9).
"""
import re

DIGIT = re.compile(r"\d")

# v15: the abduction shape contract (the 47248 failure class, card t_bb076925).
# v14 measured the delivery point is decisive: the same rejection delivered by
# the operators (execution loop) cycled 3 repair turns without conversion, while
# validation-loop structural rejections ("Structural pre-check:") convert in 1-2
# turns (v13: 6/7). Single-source the text here so the operator-level guard and
# the pre-validation gate say exactly the same thing.
ABDUCTION_OBS_MSG = (
    'observations as a list must contain only observation NAMES (plain '
    'strings): likelihoods belong beside each hypothesis, not inside the '
    'list. Required shape: observations: {"<observation name>": '
    '{"<hypothesis>": <likelihood 0..1>}}, one entry per hypothesis; or '
    'pass a bare list of names when no likelihoods were supplied (ranking '
    'rests on coverage alone). Flatten each row {"observation": o, '
    '"hypothesis": h, "likelihood": p} into that nested mapping, or name '
    'the numbers the text never supplied in assumptions.missing_inputs.')
ABDUCTION_HYP_MSG = (
    'hypotheses as a list must contain only hypothesis NAMES (plain '
    'strings), e.g. ["jailbreak_detection_triggered", "rate_limit_exceeded"]. '
    'Priors belong in the mapping form hypotheses: {"<name>": <prior 0..1>} '
    'from the human text; a list of row objects cannot be used. Name any '
    'priors the text never supplied in assumptions.missing_inputs.')


def abduction_shape_verdict(abduction_section):
    """Return a rejection string when the abduction section carries row-shaped
    lists (observations/hypotheses as lists of dicts), else None. Pre-validation
    gate: fires BEFORE any operator executes (v14 evidence: execution-loop
    delivery of the identical text does not convert; validation-loop does)."""
    if not isinstance(abduction_section, dict):
        return None
    obs = abduction_section.get("observations")
    if isinstance(obs, list) and any(not isinstance(x, str) for x in obs):
        return ABDUCTION_OBS_MSG
    hyp = abduction_section.get("hypotheses")
    if isinstance(hyp, list) and any(not isinstance(x, str) for x in hyp):
        return ABDUCTION_HYP_MSG
    return None


HEDGES = re.compile(
    r"\b(mostly|somewhat|likely|unlikely|probably|possibly|rarely|often|"
    r"usually|sometimes|always|never|high|low|weak|strong|partial|"
    r"frequent|severe|minor|major|slight|nearly|about|approximately|"
    r"uncertain|doubtful|probable|improbable|tend|tends|generally|"
    r"largely|mainly|fairly|quite|very|extremely|moderately)\b", re.I)

NUMERIC_REQUIRED = ("bayes", "dempster_shafer", "fuzzy", "model_based")

ALTERNATIVE_HINTS = (
    ("truth", re.compile(r"\b(is|are|was|were|fails?|failed|should|must|cannot|not)\b", re.I)),
    ("temporal", re.compile(r"\b(when|after|before|then|during|until|while|since|now|crash(es|ed)?|start(s|ed)?|stop(s|ped)?)\b", re.I)),
    ("qualitative", re.compile(r"\b(rising|falling|steady|improve|worsen|degrad|slower|faster|better|worse|increase|decrease)\b", re.I)),
    ("many_valued", re.compile(r"\b(unknown|unclear|conflict|contradict|both|neither|maybe)\b", re.I)),
)


def unsatisfiable_before_call(text):
    """Return {family: reason} for families the TEXT cannot satisfy. Empty = all clear."""
    verdicts = {}
    if DIGIT.search(text):
        return verdicts
    hedged = bool(HEDGES.search(text))
    reason_core = ("text has no digits or degree hedges: required numeric "
                   "parameters have no grounded source; the translator would "
                   "have to invent values that grounding correctly strips")
    for fam in NUMERIC_REQUIRED:
        if fam == "fuzzy" and hedged:
            continue
        verdicts[fam] = reason_core
    if verdicts:
        alts = [name for name, pat in ALTERNATIVE_HINTS if pat.search(text)]
        suffix = (" Encode instead from text-supplied structure: "
                  + (", ".join(alts) if alts
                     else "truth/revision (assertions) or argumentation (claims)")
                  + "; or mark assumptions.missing_inputs.")
        verdicts = {k: v + suffix for k, v in verdicts.items()}
    return verdicts
