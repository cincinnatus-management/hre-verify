"""Condition-driven composition for the shared human-input reasoner.

This combines transparent applicability rules with optional outcome-learned
execution ordering. It is not an LLM or a general autonomous reasoning policy.
It consumes explicitly supplied task intent and typed evidence. It preserves the
meanings of truth, probability, ignorance, norm, and preference rather than
averaging them into an ungrounded confidence score. Concrete operators are
injected, so the existing workbench and sibling implementations remain owners
of their reasoning algorithms.
"""
from __future__ import annotations

import argparse
import copy
import json
import urllib.error
import urllib.request
from pathlib import Path
from hre.truth import assertion_polarities


# The task intent describes what the person wants, not which algorithm to run.
INTENTS = {'assess', 'choose', 'explain', 'revise', 'learn', 'explore'}
FAMILIES = {
    'truth': 'four-valued evidence',
    'fuzzy': 'graded membership',
    'bayes': 'probability distribution',
    'bayesian_network': 'joint-model conditional probability',
    'many_valued': 'Kleene/Belnap connective result',
    'dempster_shafer': 'belief/plausibility interval',
    'possibility': 'possibility/necessity',
    'defeasible': 'withdrawable symbolic conclusions',
    'defeasible_arguments': 'priority-aware grounded defeasible conclusions',
    'revision': 'revised belief base',
    'argumentation': 'argument acceptability',
    'deontic': 'conditional normative status',
    'temporal': 'time-indexed fluents',
    'abduction': 'ranked explanatory hypotheses',
    'causal': 'model-conditional intervention/counterfactual',
    'model_based': 'model-conditional diagnosis',
    'qualitative': 'directional consequences',
    'pareto': 'nondominated alternatives',
    'inductive': 'learned predictive distribution',
    'case_based': 'retrieved/adapted case and retained outcome',
    'analogical': 'structural mapping',
    'reinforcement': 'learned action values',
    'exploration': 'diverse feasible possibilities with coverage',
}


def _active_assertions(data):
    """Read source polarity at the human-supplied time; preserve both supports."""
    section = data['truth'] if 'truth' in data else data.get('defeasible', {})
    return assertion_polarities(section.get('assertions', []), section.get('at', 0))


def plan(request, available):
    """Select algorithms from problem conditions with inspectable reasons.

    request = {intent, question, data, assumptions?}. `data` uses the same named
    input contracts as the shared operators. An existing section is evidence
    availability, not an instruction to execute it. For example, causal data
    are used for explanation, and predictive training data for learning or
    choice; the same request data can therefore yield a different execution
    plan when its intent changes.
    """
    if not isinstance(request, dict) or request.get('intent') not in INTENTS:
        raise ValueError('Supply intent: assess, choose, explain, revise, or learn.')
    if not isinstance(request.get('question'), str) or not request['question'].strip():
        raise ValueError('Keep the human question in a nonempty question field.')
    if type(request.get('sequence_from_feedback', False)) is not bool:
        raise ValueError('sequence_from_feedback must be an explicit Boolean.')
    data = request.get('data', {})
    if not isinstance(data, dict):
        raise ValueError('Typed human evidence belongs in a data object.')
    unknown = set(data) - set(FAMILIES)
    if unknown:
        raise ValueError('Unknown evidence contract(s): ' + ', '.join(sorted(unknown)))
    if any(not isinstance(value, dict) for value in data.values()):
        raise ValueError('Each typed evidence section must be an object.')
    intent = request['intent']
    assumptions = request.get('assumptions', {})
    if not isinstance(assumptions, dict):
        raise ValueError('Assumptions must be an object of explicitly supplied conditions.')
    available = set(available)
    steps, omitted = [], []

    def add(name, reason, arguments=None, requirements=()):
        missing = list(requirements)
        if name not in available:
            missing.append('operator integration: ' + name)
        steps.append({'method': name, 'semantic_type': FAMILIES[name],
                      'reason': reason, 'status': 'needs_input' if missing else 'ready',
                      'missing': missing,
                      'arguments': copy.deepcopy(data.get(name, {}) if arguments is None else arguments)})

    polarities = _active_assertions(data)
    contradictions = sorted(claim for claim, values in polarities.items() if len(values) == 2)
    truth_assertions = (data.get('truth') or {}).get('assertions')
    supplied = bool(truth_assertions)
    # A present-but-empty assertions list is not evidence: truth over nothing would
    # report a completed computation on values the person never gave,
    # and an empty section must not poison the turn status
    # either (measured 2026-11-02: defeasible answered correctly, status incomplete,
    # because the empty truth section added a needs_input step). Only a truth step
    # with actual source assertions belongs in the plan.
    if supplied:
        add('truth', 'Source assertions require explicit unknown/false/both handling' +
            ('; conflicting sources observed: ' + ', '.join(contradictions) if contradictions else ''),
            {key: (data['truth'][key]) for key in ('assertions', 'at', 'queries') if key in data['truth']})
    if 'temporal' in data:
        add('temporal', 'Time-indexed events change the applicability of human claims')
    if 'fuzzy' in data and intent in {'assess', 'choose'}:
        add('fuzzy', 'Degree-valued human preferences require membership rather than Boolean acceptance')
    if 'bayes' in data and intent in {'assess', 'choose', 'explain'}:
        add('bayes', 'A supplied probabilistic model and evidence permit belief updating')
    if 'bayesian_network' in data and intent in {'assess', 'choose', 'explain'}:
        add('bayesian_network', 'Dependency-conditioned evidence requires inference in the supplied Bayesian network')
    if 'many_valued' in data:
        add('many_valued', 'An explicit logical expression requires the supplied unknown/contradiction-preserving connective semantics')
    if 'dempster_shafer' in data and intent in {'assess', 'choose', 'explain'}:
        sources = data['dempster_shafer'].get('sources', [])
        requirements = []
        if len(sources) > 1 and assumptions.get('evidence_sources_independent') is not True:
            requirements.append('Establish evidence-source independence before orthogonal combination; correlated repeats are not new evidence')
        add('dempster_shafer', 'Set-valued evidence separates uncommitted ignorance from balanced belief',
            requirements=requirements)
    if 'possibility' in data and intent in {'assess', 'choose', 'explain'}:
        add('possibility', 'Incomplete nonrandom information has possibility/necessity semantics')
    if 'defeasible' in data:
        args = copy.deepcopy(data['defeasible'])
        if 'truth' in data:
            # Reuse exactly the same source assertions: avoid contradictory snapshots.
            for key in ('assertions', 'at'):
                if key in data['truth']:
                    if key in args and args[key] != data['truth'][key]:
                        raise ValueError('Truth and defeasible inputs must share the same ' + key + ' snapshot.')
                    args[key] = copy.deepcopy(data['truth'][key])
        add('defeasible', 'Defaults and exceptions need recomputation with withdrawal, not additive facts', args)
    if 'defeasible_arguments' in data:
        add('defeasible_arguments', 'Ground rules with priorities and defeaters require proof-level defeat propagation')
    if 'revision' in data and intent == 'revise':
        add('revision', 'A requested belief change requires explicit retention/contraction policy')
    elif 'revision' in data and intent == 'assess' and 'queries' in data['revision']:
        add('revision', 'Conditional formula queries require unchanged-theory model checking, not assertion of their antecedents')
        steps[-1]['semantic_type'] = 'unchanged-theory entailment'
    if 'argumentation' in data:
        add('argumentation', 'Explicit attacks require computed defense and acceptability')
    if 'deontic' in data:
        add('deontic', 'Normative obligations/permissions/prohibitions remain distinct from desirability')
    for name, reason in (
            ('abduction', 'Observed outcomes need competing explanations'),
            ('causal', 'A supplied structural model distinguishes intervention from observation'),
            ('model_based', 'A supplied system model supports model-based diagnosis'),
            ('qualitative', 'Direction-valued information supports change without invented magnitudes')):
        if name in data and intent == 'explain':
            add(name, reason)
    if 'pareto' in data and intent in {'assess', 'choose', 'revise'}:
        from hre.operators import _validate_pareto_inputs

        requirements = []
        try:
            _validate_pareto_inputs(data['pareto'].get('alternatives'),
                                    data['pareto'].get('directions'))
        except ValueError as exc:
            requirements.append(str(exc))
        add('pareto', 'Multiple objectives require nondominated trade-offs; the person retains final choice',
            requirements=requirements)
    if 'inductive' in data and intent in {'learn', 'choose'}:
        add('inductive', 'Source-labeled human examples permit learning generalizations')
    if 'case_based' in data and intent in {'learn', 'choose', 'revise'}:
        add('case_based', 'Previous cases support retrieve/reuse/revise/retain with attributed outcomes')
    if 'analogical' in data and intent in {'explain', 'choose'}:
        add('analogical', 'Relation structure supports a mapping, not automatic factual transfer')
    if 'exploration' in data and intent in {'explore', 'choose'}:
        add('exploration', 'The answer can be many things: search the space for distinct feasible possibilities')
    if 'reinforcement' in data and intent in {'learn', 'choose'}:
        add('reinforcement', 'Attributed action outcomes permit action-value updates')
    selected = {step['method'] for step in steps}
    for name in data:
        if name not in selected:
            omitted.append({'method': name, 'reason': 'Evidence available but not relevant to intent ' + intent})

    # Intent-fit signal (strict-superset check).
    # If an alternative intent would consume ALL families the chosen intent uses
    # PLUS at least one currently omitted family, raise a structured signal
    # that the bridge repair loop can catch and re-translate with the better intent.
    # This targets the title-1 shape: learn/steps=[] when assess would use the data.
    intent_fit_signal = None
    if not request.get('assumptions', {}).get('intent_lock'):
        # Compute families for each intent without recursion by reusing selection logic
        def families_for_intent(test_intent):
            test_selected = set()
            # Replicate the selection logic from above
            polarities = _active_assertions(data)
            test_contradictions = sorted(claim for claim, values in polarities.items() if len(values) == 2)
            assertions = data['truth'] if 'truth' in data else data.get('defeasible', {})
            test_supplied = bool(assertions.get('assertions'))
            if 'truth' in data or test_supplied:
                test_selected.add('truth')
            if 'temporal' in data:
                test_selected.add('temporal')
            if 'fuzzy' in data and test_intent in {'assess', 'choose'}:
                test_selected.add('fuzzy')
            if 'bayes' in data and test_intent in {'assess', 'choose', 'explain'}:
                test_selected.add('bayes')
            if 'bayesian_network' in data and test_intent in {'assess', 'choose', 'explain'}:
                test_selected.add('bayesian_network')
            if 'many_valued' in data:
                test_selected.add('many_valued')
            if 'dempster_shafer' in data and test_intent in {'assess', 'choose', 'explain'}:
                test_selected.add('dempster_shafer')
            if 'possibility' in data and test_intent in {'assess', 'choose', 'explain'}:
                test_selected.add('possibility')
            if 'defeasible' in data:
                test_selected.add('defeasible')
            if 'defeasible_arguments' in data:
                test_selected.add('defeasible_arguments')
            if 'revision' in data and test_intent == 'revise':
                test_selected.add('revision')
            elif 'revision' in data and test_intent == 'assess' and 'queries' in data['revision']:
                test_selected.add('revision')
            if 'argumentation' in data:
                test_selected.add('argumentation')
            if 'deontic' in data:
                test_selected.add('deontic')
            for name, reason in (
                    ('abduction', 'Observed outcomes need competing explanations'),
                    ('causal', 'A supplied structural model distinguishes intervention from observation'),
                    ('model_based', 'A supplied system model supports model-based diagnosis'),
                    ('qualitative', 'Direction-valued information supports change without invented magnitudes')):
                if name in data and test_intent == 'explain':
                    test_selected.add(name)
            if 'pareto' in data and test_intent in {'assess', 'choose', 'revise'}:
                test_selected.add('pareto')
            if 'inductive' in data and test_intent in {'learn', 'choose'}:
                test_selected.add('inductive')
            if 'case_based' in data and test_intent in {'learn', 'choose', 'revise'}:
                test_selected.add('case_based')
            if 'analogical' in data and test_intent in {'explain', 'choose'}:
                test_selected.add('analogical')
            if 'exploration' in data and test_intent in {'explore', 'choose'}:
                test_selected.add('exploration')
            if 'reinforcement' in data and test_intent in {'learn', 'choose'}:
                test_selected.add('reinforcement')
            # Filter by available
            return {f for f in test_selected if f in available}

        chosen_families = families_for_intent(intent)
        for alt_intent in INTENTS:
            if alt_intent == intent:
                continue
            alt_families = families_for_intent(alt_intent)
            if chosen_families.issubset(alt_families) and alt_families - chosen_families:
                intent_fit_signal = {
                    'chosen_intent': intent,
                    'better_intent': alt_intent,
                    'chosen_families': sorted(chosen_families),
                    'better_families': sorted(alt_families),
                    'additional_families': sorted(alt_families - chosen_families),
                    'reason': f'Intent {alt_intent!r} consumes all chosen families {sorted(chosen_families)} plus omitted {sorted(alt_families - chosen_families)}; re-translate with intent_lock={alt_intent!r}'
                }
                break

    # Adjudication disclosure (mirrors DS gate): when contradictions exist but no
    # adjudication contract (argumentation/defeasible_arguments) was supplied,
    # disclose that conflicts were recorded but not formally adjudicated.
    adjudication_evidence_not_supplied = None
    if contradictions and 'argumentation' not in data and 'defeasible_arguments' not in data:
        adjudication_evidence_not_supplied = {
            'conflicts_recorded': contradictions,
            'reason': 'Contradictory sources observed but no argumentation or defeasible_arguments contract supplied; conflicts recorded in conditions.conflicting_claims but not formally adjudicated',
            'remediation': 'Supply argumentation or defeasible_arguments data to formally resolve conflicts'}

    return {'question': request['question'], 'intent': intent,
            'selector': 'transparent condition rules v1; not a learned meta-policy',
            'conditions': {'conflicting_claims': contradictions,
                           'evidence_contracts': sorted(data),
                           'explicit_assumptions': copy.deepcopy(assumptions)},
            'steps': steps, 'omitted': omitted,
            'composition': 'Typed results coexist; no automatic conversion of membership, plausibility, norms, or probability into a single confidence score.',
            'intent_fit_signal': intent_fit_signal,
            'adjudication_evidence_not_supplied': adjudication_evidence_not_supplied}


def run(request, operators):
    """Execute selected operators, optionally choosing the next from feedback.

    Feedback changes execution order, not semantic eligibility or required
    coverage. A reward for withdrawal cannot turn a truth ledger into a
    substitute for defeasible inference. The existing learning operator remains
    responsible for its UCB computation; this function consumes its actual
    recommendation and records whether it changed real invocation order.
    """
    planned = plan(request, operators)
    queue = list(planned['steps'])

    def enforce_deontic_after_defeasible(q):
            """Hard constraint: deontic must execute after defeasible when both are present.
            Preserves any leading reinforcement step (position 0) as the learned policy."""
            # Check if first step is reinforcement (learned policy)
            leading = []
            if q and q[0]['method'] == 'reinforcement':
                leading = [q[0]]
                q = q[1:]
            has_defeasible = any(step['method'] == 'defeasible' for step in q)
            has_deontic = any(step['method'] == 'deontic' for step in q)
            if has_defeasible and has_deontic:
                defeasible_steps = [s for s in q if s['method'] == 'defeasible']
                deontic_steps = [s for s in q if s['method'] == 'deontic']
                other_steps = [s for s in q if s['method'] not in ('defeasible', 'deontic')]
                # Keep relative order within each group, just ensure defeasible group precedes deontic group
                return leading + defeasible_steps + deontic_steps + other_steps
            return leading + q

    # Initial enforcement before any reordering
    queue = enforce_deontic_after_defeasible(queue)

    sequencing = {'enabled': request.get('sequence_from_feedback', False),
                  'status': 'not_requested', 'applied': False,
                  'original_order': [step['method'] for step in queue],
                  'scope': 'Learned ordering of applicable computations; every selected formalism is retained. No external action dispatch.'}
    if sequencing['enabled']:
        policy = next((step for step in queue if step['method'] == 'reinforcement'), None)
        if policy is not None and policy['status'] == 'ready':
            queue.remove(policy)
            queue.insert(0, policy)
            # Reinforcement goes first, but remaining queue must respect dependency edge
            queue = enforce_deontic_after_defeasible(queue)
            sequencing['status'] = 'awaiting_policy'
        else:
            sequencing['status'] = 'needs_policy_input'
            sequencing['reason'] = 'An applicable integrated reinforcement operator and its source-attributed outcomes are required.'
    results, execution = {}, []
    derived_facts = {}   # composition ledger: conclusions an executed operator derived
    composition_notes = []
    executed_deontic_facts = {}   # row-id -> fact list the executed pass actually received
    while queue:
        step = queue.pop(0)
        name = step['method']
        if step['status'] != 'ready':
            execution.append({'method': name, 'status': 'needs_input', 'missing': step['missing']})
            continue
        arguments = copy.deepcopy(step['arguments'])
        # Composition: conclusions already derived by an executed defeasible step
        # are supplied facts for later deontic evaluation. The translator is told
        # to leave a derived condition unasserted (its assumptions record this),
        # so the executor carries the derivation forward; parallel isolated
        # execution previously left the dependent norm's condition unprovable
        # (cross-contract fact starvation, measured 2026-10-29: deontic
        # active_norms stayed empty while defeasible had accepted the trigger).
        if name == 'deontic' and isinstance(arguments.get('facts'), list):
            derived = sorted({atom for facts in derived_facts.values()
                              for atom in facts if isinstance(atom, str)})
            injected = [atom for atom in derived if atom not in arguments['facts']]
            if injected:
                arguments['facts'] = list(arguments['facts']) + injected
                composition_notes.append({'into': 'deontic', 'from': sorted(derived_facts),
                                          'injected_facts': injected})
        try:
            result = operators[name](**arguments)
        except Exception as exc:
            execution.append({'method': name, 'status': 'error',
                              'error_type': type(exc).__name__, 'error': str(exc)})
            if sequencing['enabled'] and name == 'reinforcement':
                sequencing['status'] = 'policy_error'
        else:
            results[name] = {'semantic_type': step['semantic_type'], 'value': result}
            execution.append({'method': name, 'status': 'executed'})
            if name == 'deontic':
                executed_deontic_facts[id(execution[-1])] = list(arguments['facts'])
            if name == 'defeasible' and isinstance(result, dict):
                accepted = result.get('accepted')
                if isinstance(accepted, list):
                    derived_facts[name] = [atom for atom in accepted
                                           if isinstance(atom, str)]
            if sequencing['enabled'] and name == 'reinforcement':
                selected = result.get('selected_action') if isinstance(result, dict) else None
                sequencing['recommended_method'] = selected
                target = next((candidate for candidate in queue
                               if candidate['method'] == selected and candidate['status'] == 'ready'), None)
                if target is not None:
                    queue.remove(target)
                    queue.insert(0, target)
                    # Enforce dependency edge after dynamic reordering
                    queue = enforce_deontic_after_defeasible(queue)
                    sequencing['status'], sequencing['applied'] = 'applied', True
                    sequencing['reason'] = 'The observed-outcome policy selected the next actual eligible operator invocation.'
                else:
                    sequencing['status'] = 'recommendation_not_executable'
                    sequencing['reason'] = 'The recommendation is not a ready remaining method; retained as advice, never dispatched externally.'
    # Composition-debt audit (order-independence repair).
    # Learned sequencing (sequence_from_feedback) may execute deontic BEFORE
    # the defeasible step that derives its norm conditions (measured D4
    # recurrence: UCB reward ordering, starved pass returned status {} /
    # active_norms [] with sequencing applied=true and no warning). The
    # execution-time ledger injection is order-dependent by construction, so
    # the audit runs after the queue: any executed deontic step that never saw
    # atoms now sitting in the derived-facts ledger is re-executed with them.
    # The re-pass supersedes the starved result; BOTH passes stay in the
    # receipt (execution-row annotation + composition note phase tag).
    for row in execution:
        if row.get('method') != 'deontic' or row.get('status') != 'executed':
            continue
        deontic_step = next((s for s in planned['steps'] if s['method'] == 'deontic'), None)
        if not isinstance(deontic_step, dict) or not isinstance(deontic_step.get('arguments', {}).get('facts'), list):
            continue
        seen = executed_deontic_facts.get(id(row), [])
        derived = sorted({atom for facts in derived_facts.values()
                          for atom in facts if isinstance(atom, str)})
        injected = [atom for atom in derived if atom not in seen]
        if not injected:
            continue
        repaired_args = copy.deepcopy(deontic_step['arguments'])
        repaired_args['facts'] = list(repaired_args['facts']) + injected
        try:
            repaired = operators['deontic'](**repaired_args)
        except Exception as exc:
            row['composition_debt'] = {'repair': 'failed', 'injected_facts': injected,
                                       'error_type': type(exc).__name__, 'error': str(exc)}
            continue
        results['deontic'] = {'semantic_type': deontic_step['semantic_type'], 'value': repaired}
        row['composition_debt'] = {'repair': 'reexecuted_with_derived_facts',
                                   'injected_facts': injected}
        composition_notes.append({'into': 'deontic', 'from': sorted(derived_facts),
                                  'injected_facts': injected,
                                  'phase': 'post_sequencing_repair'})
        sequencing['composition_debt_repaired'] = True
    executed = sum(row['status'] == 'executed' for row in execution)
    sequencing['execution_order'] = [row['method'] for row in execution]
    sequencing['coverage_preserved'] = sorted(sequencing['execution_order']) == sorted(sequencing['original_order'])
    sequence_satisfied = not sequencing['enabled'] or sequencing['applied']
    status = 'complete_for_supplied_problem' if execution and executed == len(execution) and sequence_satisfied else 'incomplete'
    # Preserve the computational result while separating it from the validity
    # of its premises. A caller's validation assertion is still an input here.
    receipt_assessment = {
        'computation': {'status': status, 'executed_operators': executed,
                        'selected_operators': len(execution),
                        'scope': 'Execution of the selected operators on supplied arguments.'},
        'conclusion_basis': 'conditional_on_supplied_inputs',
        'external_premise_validation': {
            'status': 'not_performed_by_executor',
            'scope': 'Source labels, case descriptions, norms and assumptions are supplied inputs. '
                     'This executor has not independently established their factual validity.'},
        'interpretation_validation': {
            'status': 'not_performed_by_executor',
            'scope': 'Formal execution does not establish that an encoding preserves the human meaning.'},
        'supplied_assumptions': {'status': ('model_translated_unverified'
                                         if request.get('input_provenance', {}).get('kind') == 'model_translation'
                                         else 'caller_supplied'),
                                 'value': copy.deepcopy(request.get('assumptions', {}))},
        'input_provenance': copy.deepcopy(request.get('input_provenance', {
            'kind': 'typed_caller_input', 'validation': 'not_performed_by_executor'})),
        'declared_missing_inputs': copy.deepcopy(request['assumptions'].get('missing_inputs', []))
                                   if isinstance(request.get('assumptions'), dict) else [],
        'operator_inputs': [
            {'method': step['method'], 'arguments_ref': f'/plan/steps/{index}/arguments'}
            for index, step in enumerate(planned['steps'])],
        'cross_formalism_agreement': 'Shared premises are not independent corroboration.'}
    # Surface the terminal executed step's own typed conclusion as `result`
    # WITHOUT converting across formalisms. For a single-valued graded formalism
    # (fuzzy/possibility membership), expose the scalar; otherwise expose the
    # terminal operator's typed value by reference. None only when nothing executed.
    surfaced = None
    executed_methods = [row['method'] for row in execution if row['status'] == 'executed']
    if executed_methods:
        terminal = executed_methods[-1]
        value = results.get(terminal, {}).get('value')
        scalar = None
        if isinstance(value, dict):
            for key in ('combined', 'membership', 'degree'):
                if isinstance(value.get(key), (int, float)):
                    scalar = value[key]
                    break
        surfaced = {
            'method': terminal,
            'semantic_type': results.get(terminal, {}).get('semantic_type'),
            'value_ref': f'/results/{terminal}/value',
            'scalar': scalar,
            'scope': 'Terminal executed operator conclusion for the supplied problem; '
                     'no cross-formalism conversion. Scalar present only for a single-valued graded result.'}
    return {'plan': planned, 'results': results, 'execution': execution,
            'result': surfaced,
            'sequencing': sequencing,
            'composition': {'derived_facts_carried': composition_notes,
                            'scope': 'Conclusions derived by an executed operator are supplied '
                                     'to dependent operators whose typed input accepts facts. '
                                     'Derivations remain conditional on the supplied premises; '
                                     'composition does not validate them.'}
                            if composition_notes else {'derived_facts_carried': []},
            'status': status, 'receipt_assessment': receipt_assessment,
            'scope': 'This status covers execution for this supplied problem and selected operators, '
                     'not factual validation of premises, every owner requirement or general natural-language understanding.'}


def http_operators(endpoint):
    """Discover and exercise the running shared workbench, never mock it."""
    import inspect
    endpoint = endpoint.rstrip('/')
    with urllib.request.urlopen(endpoint + '/api/capabilities', timeout=15) as response:
        capabilities = json.loads(response.read())

    def operator(name):
        def call(**arguments):
            payload = {'methods': [name], name: arguments}
            req = urllib.request.Request(endpoint + '/api/reason', json.dumps(payload).encode('utf-8'),
                                         {'Content-Type': 'application/json'}, method='POST')
            try:
                with urllib.request.urlopen(req, timeout=30) as response:
                    result = json.loads(response.read())
            except urllib.error.HTTPError as exc:
                raise ValueError(exc.read().decode('utf-8')) from exc
            if name not in result.get('results', {}):
                raise ValueError('Shared workbench did not execute requested operator ' + name)
            return result['results'][name]
        # Reconstruct argument binding from the actual server's advertised
        # metadata. No eval, local-version substitution or annotation execution.
        contract = capabilities.get('contracts', {}).get(name)
        if contract is not None:
            parameters = [inspect.Parameter(
                parameter['name'], getattr(inspect.Parameter, parameter['kind']),
                default=parameter.get('default', inspect.Parameter.empty))
                for parameter in contract['parameters']]
            call.__signature__ = inspect.Signature(parameters)
            call.__doc__ = contract.get('description')
        else:
            # Earlier hosts expose no binding schema; retain their permissive
            # wrapper without pretending local code describes that host. Some
            # hosts advertise methods as a bare name list, so only a mapping
            # can carry per-method descriptions.
            advertised = capabilities.get('methods', {})
            call.__doc__ = advertised.get(name) if isinstance(advertised, dict) else None
        return call

    return {name: operator(name) for name in capabilities.get('methods', {}) if name in FAMILIES}


def public_operators():
    """Local operator registry for callers that own their data (the wire surface).

    The same HANDLERS mapping the discovery CLI fetches over HTTP, merged in
    the same module order as hre.server, so a single process does not have to
    discover itself over the network. Names and contracts are identical to
    GET /api/capabilities.
    """
    from hre import deliberation_api as _delib
    from hre import learning as _learn
    from hre import operators as _ops
    registry = {}
    for module in (_delib, _learn, _ops):
        registry.update(module.HANDLERS)
    return registry


def execute_reason_request(payload, operators):
    """Execute one bare /api/reason body through the decision execution path.

    Multi-method requests compose: derived conclusions reach dependent
    operators' facts through the same ledger decision.run() uses, so a
    defeasible-derived condition activates a deontic norm conditioned on it
    (cross-contract fact starvation, measured 2026-10-29, previously left
    active_norms [] on the bare wire surface). Single-method requests keep
    the bare operator value shape unchanged. The response keeps the wire
    shape {"results", "errors"} and adds execution rows plus composition
    provenance when more than one method ran.
    """
    requested = payload.get("methods")
    if not isinstance(requested, list) or not requested:
        return {"results": {}, "errors": {"methods": "body must include methods: [names]"},
                "execution": []}
    for index, name in enumerate(requested):
        if not isinstance(name, str) or not name.strip():
            return {"results": {}, "errors": {"method_index": index,
                    "error": "each method must be a nonempty operator name string"},
                    "execution": []}
    if len(requested) == 1:
        name = requested[0]
        fn = operators.get(name)
        if fn is None:
            return {"results": {}, "errors": {name: "unknown operator"}, "execution": []}
        args = payload.get(name, {})
        if not isinstance(args, dict):
            return {"results": {}, "errors": {name: "arguments must be an object"}, "execution": []}
        try:
            value = fn(**args)
            # A completed computation still needs a valid wire result; keep its
            # serialization failure local to this operator.
            json.dumps(value, ensure_ascii=False, allow_nan=False)
            results = {name: value}
            execution = [{"method": name, "status": "executed"}]
            errors = {}
        except Exception as exc:
            results, errors = {}, {name: f"{type(exc).__name__}: {exc}"}
            execution = [{"method": name, "status": "error"}]
        return {"results": results, "errors": errors, "execution": execution}
    data = {name: payload[name] for name in requested
            if isinstance(payload.get(name), dict)}
    request = {"intent": "assess", "question": "(wire composition request)", "data": data}
    try:
        out = run(request, operators)
    except ValueError as exc:
        return {"results": {}, "errors": {"plan": str(exc)}, "execution": []}
    results = {name: step["value"] for name, step in out["results"].items()}
    errors, execution = {}, []
    for row in out["execution"]:
        entry = {"method": row["method"], "status": row["status"]}
        if row.get("missing"):
            entry["missing"] = row["missing"]
        if row.get("error"):
            errors[row["method"]] = row["error"]
        execution.append(entry)
    response = {"results": results, "errors": errors, "execution": execution,
                "status": out["status"]}
    if out.get("composition"):
        response["composition"] = out["composition"]
    # Surface the interactive inquiry on the live wire: the engine does not hand
    # back a graded pick, it hands back the forks it left open (explored to their
    # ends, with choices/pros/cons and combination pathways) as a question, and
    # reports an absolute only when every fork resolved. Built from the rich `out`
    # (results carry {semantic_type, value}; execution carries needs_input rows).
    try:
        from hre import inquiry as _inquiry
        response["inquiry"] = _inquiry.build_inquiry(out, question=request.get("question"))
    except Exception as exc:   # inquiry must never break a valid reasoning result
        response["inquiry_error"] = f"{type(exc).__name__}: {exc}"
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Source-attributed structured problem JSON')
    parser.add_argument('--endpoint', required=True, help='Existing shared workbench base URL')
    parser.add_argument('--output', help='Optional full execution receipt')
    args = parser.parse_args()
    import sys
    from hre.receipts import write_receipt

    input_text = None
    stage = 'input_read'
    try:
        input_text = Path(args.input).read_text(encoding='utf-8')
        stage = 'input_parse'
        request = json.loads(input_text)
        stage = 'operator_discovery'
        operators = http_operators(args.endpoint)
        stage = 'planning_execution'
        result = run(request, operators)
        stage = 'receipt_encoding'
        encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        exit_code = 0 if result['status'] == 'complete_for_supplied_problem' else 2
    except Exception as exc:
        result = {'status': 'failed', 'result': None,
                  'input': {'path': args.input, 'text': input_text},
                  'failure': {'stage': stage, 'error_type': type(exc).__name__,
                              'message': str(exc)},
                  'scope': 'This invocation failed; no reasoning conclusion follows. '
                           'The original input is retained as text, including malformed JSON.'}
        encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        exit_code = 1
    if args.output:
        try:
            write_receipt(args.output, result)
        except Exception as exc:
            print(f'Could not replace receipt {args.output!r}: {type(exc).__name__}: {exc}. '
                  'Any prior receipt at that path is not evidence of this invocation.', file=sys.stderr)
            exit_code = 1
    # The receipt on stdout is UTF-8 JSON whatever the console code page or PYTHONIOENCODING says,
    # the same bytes the receipt file holds; a text-mode print would encode it with the locale.
    out = getattr(sys.stdout, 'buffer', None)
    if out is None:
        print(encoded)
    else:
        sys.stdout.flush()
        out.write((encoded + '\n').encode('utf-8'))
        out.flush()
    return exit_code


def cli(argv=None):
    """Console entry point for `hre-decide` (wraps main with argv injection)."""
    if argv is None:
        return main()
    import sys as _sys
    old = _sys.argv
    try:
        _sys.argv = [old[0]] + list(argv)
        return main()
    finally:
        _sys.argv = old


if __name__ == '__main__':
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    raise SystemExit(main())
