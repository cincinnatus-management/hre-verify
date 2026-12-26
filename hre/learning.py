"""Learning operators for explicit human inputs; standard library only.

No LLM, invented training corpus, hidden feedback, or natural-language authority.
Inputs carry source IDs. Outputs expose learned state and assumptions. Scores are
model-conditional, not calibrated confidence about a person or the real world.
HANDLERS is the integration surface for the shared human-input workbench.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import permutations
import math


def _finite(value):
    if isinstance(value, bool):
        raise ValueError('A numeric value, not a Boolean, is required.')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Numbers must be finite.')
    return number


def _sourced(rows):
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('source'), str) or not row['source']:
            raise ValueError('Each example, case, or outcome requires an explicit source ID.')
        if row['source'] in ids:
            raise ValueError('Duplicate source ID: repeated feedback is not a new observation.')
        ids.add(row['source'])


def inductive(examples, query, alpha=1.0):
    """Learn Bernoulli naive Bayes from source-labeled Boolean human features.

    Missing features are unobserved, not False. For each class/feature learn
    its likelihood from just the observed training values, with Beta(alpha,
    alpha) smoothing. Training labels are human annotations, not inferred fact.
    """
    if not examples or not isinstance(query, dict):
        raise ValueError('Provide labeled examples and a Boolean feature query.')
    _sourced(examples)
    alpha = _finite(alpha)
    if alpha <= 0:
        raise ValueError('Smoothing alpha must be positive.')
    alpha = Fraction(str(alpha))
    classes = sorted({e['label'] for e in examples})
    if any(not isinstance(label, str) or not label for label in classes):
        raise ValueError('Labels must be nonempty strings.')
    if any(type(v) is not bool for v in query.values()):
        raise ValueError('Query features must be Boolean; missing means unobserved.')
    counts = Counter(e['label'] for e in examples)
    # Keep smoothed support exact until presentation. Float arithmetic can
    # turn p into 1 (losing 1-p), overflow count + 2*alpha, or underflow a
    # joint weight. Exact weights also preserve ranking when displayed
    # probabilities tie. Fraction is already used elsewhere in this module.
    learned, joints = {}, {}
    for label in classes:
        group = [e for e in examples if e['label'] == label]
        prior = (counts[label] + alpha) / (len(examples) + alpha * len(classes))
        likelihoods = {}
        score = prior
        for name, value in query.items():
            observed = [e['features'][name] for e in group if name in e['features']]
            if any(type(v) is not bool for v in observed):
                raise ValueError('Training features must be Boolean.')
            true_count = sum(observed)
            denominator = len(observed) + 2 * alpha
            p_true = (true_count + alpha) / denominator
            p_false = (len(observed) - true_count + alpha) / denominator
            likelihoods[name] = {'p_true': float(p_true), 'p_false': float(p_false),
                                 'observations': len(observed)}
            score *= p_true if value else p_false
        learned[label] = {'prior': float(prior), 'features': likelihoods}
        joints[label] = score
    total = sum(joints.values())
    exact_posterior = {label: weight / total for label, weight in joints.items()}
    posterior = {label: float(weight) for label, weight in exact_posterior.items()}
    projection = {label: ('positive_below_float_range' if posterior[label] == 0 else
                          'rounded_to_one' if posterior[label] == 1 and weight < 1 else
                          'finite_float') for label, weight in exact_posterior.items()}
    return {'method': 'Learned Bernoulli naive Bayes', 'examples_seen': len(examples),
            'posterior': posterior, 'ranking': sorted(joints, key=lambda k: (-joints[k], k)),
            'posterior_projection': projection,
            'learned_parameters': learned, 'sources': [e['source'] for e in examples],
            'assumptions': 'Human-labeled Boolean features; conditional independence; Beta smoothing. Not calibrated real-world probabilities. Exact rational smoothing, joint weights and ranking; displayed probabilities are floating-point projections. Positive smoothing gives every class and both Boolean outcomes positive support, even when a displayed value rounds to zero or one.'}


def _similarity(left, right, weights):
    common = sorted(left.keys() & right.keys())
    parts = []
    for name in common:
        weight = _finite(weights.get(name, 1.0))
        if weight < 0:
            raise ValueError('Similarity weights must be nonnegative.')
        a, b = left[name], right[name]
        if type(a) in (int, float) and type(b) in (int, float):
            a, b = _finite(a), _finite(b)
            similarity = 1 / (1 + abs(a - b))
        else:
            similarity = float(a == b)
        parts.append({'feature': name, 'weight': weight, 'similarity': similarity})
    denominator = sum(p['weight'] for p in parts)
    return (sum(p['weight'] * p['similarity'] for p in parts) / denominator if denominator else 0), parts


def case_based(cases, query, weights=None, adaptation=None, feedback=None):
    """Retrieve/reuse/revise/retain with explicit adaptation and observed outcome.

    Cases: {source, features, solution, outcome?}. query: {features}. Adaptation
    supplies exact solution-key replacements, not autonomous semantic rewriting.
    Feedback: {source, outcome, accepted: bool}; accepted=False is retained as a
    failed outcome rather than erased. Negative outcomes defeat reuse of the
    same exact solution when their query-weighted evidence support is at least
    as strong; different solutions remain candidates. Conditional similarity
    describes shared features only; selection also accounts for query coverage.
    Missing case features remain unobserved, not false. State can be persisted.
    """
    _sourced(cases)
    features = query['features']
    if not isinstance(features, dict):
        raise ValueError('Query features must be an object.')
    query_weights = {name: _finite((weights or {}).get(name, 1.0)) for name in features}
    if any(weight < 0 for weight in query_weights.values()):
        raise ValueError('Similarity weights must be nonnegative.')
    query_weight = _finite(sum(query_weights.values()))
    rankings = []
    for case in cases:
        if case.get('accepted') is not None and type(case['accepted']) is not bool:
            raise ValueError('Retained case accepted must be Boolean or null for unknown; transport strings and numbers are not observed outcomes.')
        score, detail = _similarity(features, case['features'], query_weights)
        observed_weight = sum(part['weight'] for part in detail)
        support = (sum(part['weight'] * part['similarity'] for part in detail) / query_weight
                   if query_weight else 0)
        rankings.append({'source': case['source'], 'similarity': score,
                         'evidence_support': support,
                         'feature_coverage': observed_weight / query_weight if query_weight else 0,
                         'unobserved_query_features': sorted(features.keys() - case['features'].keys()),
                         'matched_features': detail, 'solution': case['solution'],
                         'accepted': case.get('accepted'),
                         'outcome_status': ('accepted' if case.get('accepted') is True else
                                            'rejected' if case.get('accepted') is False else 'unknown'),
                         'previous_outcome': case.get('outcome')})
    rankings.sort(key=lambda c: (-c['evidence_support'], c['source']))
    # A rank winner is not necessarily a relevant case: no shared features,
    # zero-weight comparisons, and wholly mismatched features all score zero.
    # Preserve those rows for inspection without claiming their solution fits.
    failures = [row for row in rankings
                if row['evidence_support'] > 0 and row['accepted'] is False]
    for row in rankings:
        defeats = [failed['source'] for failed in failures
                   if failed['solution'] == row['solution']
                   and failed['evidence_support'] >= row['evidence_support']]
        row['defeated_by_outcomes'] = defeats
        row['reuse_status'] = (
            'no_positive_match' if row['evidence_support'] <= 0 else
            'rejected_outcome' if row['accepted'] is False else
            'conflicting_outcomes' if defeats and row['accepted'] is True else
            'defeated_by_failed_outcome' if defeats else 'candidate')
    supported = [row for row in rankings if row['reuse_status'] == 'candidate']
    best = [row for row in supported if row['evidence_support'] == supported[0]['evidence_support']] if supported else []
    ambiguous = bool(best) and any(row['solution'] != best[0]['solution'] for row in best[1:])
    chosen = best[0] if best and not ambiguous else None
    solution = dict(chosen['solution']) if chosen else {}
    changes = dict(adaptation or {})
    solution.update(changes)
    retained = list(cases)
    stages = ['retrieve']
    if chosen:
        stages.append('reuse')
    if changes:
        stages.append('revise')
    if feedback is not None:
        _sourced(cases + [feedback])
        if type(feedback.get('accepted')) is not bool or 'outcome' not in feedback:
            raise ValueError('Feedback requires an observed outcome and Boolean accepted.')
        retained.append({'source': feedback['source'], 'features': dict(features),
                         'solution': solution, 'outcome': feedback['outcome'],
                         'accepted': feedback['accepted'],
                         'adapted_from': chosen['source'] if chosen else None})
        stages.append('retain')
    return {'method': 'Case-based retrieve/reuse/revise/retain', 'stages': stages,
            'retrieval_status': ('ambiguous' if ambiguous else 'matched' if chosen else
                                 'no_supported_solution' if failures else 'no_positive_match'),
            'selected_source': chosen['source'] if chosen else None,
            'selected_case_outcome_status': chosen['outcome_status'] if chosen else 'no_selected_case',
            'ambiguous_best_match': ambiguous,
            'retrieved': rankings, 'adaptation': changes, 'solution': solution,
            'cases': retained, 'retained_new_case': feedback is not None,
            'assumptions': ('Human-specified features, weights and adaptations; similarity is not proof that a solution transfers. '
                            'Ranking uses weighted matching support over all query-feature weights; overlap similarity and coverage remain separate. '
                            'Unobserved case features contribute no support and are not negative facts. '
                            'A failed exact solution with equally or more query-weighted support defeats reuse, '
                            'not the existence of a solution. Missing accepted remains unknown; explicit adaptation can revise it. '
                            'Outcome labels are preserved descriptions, not inferred Boolean feedback. '
                            'A retrieved candidate with unknown outcome is not an observed successful solution.')}


def analogical(source_relations, target_relations):
    """Bounded exact structural alignment of binary labeled relations.

    Relation triples are [predicate, subject, object]. Node identities may differ;
    predicate identities must match. Enumerate injective maps and report every
    best alignment, including ambiguity. A matching structure is not evidence of
    legal, causal, economic, or operational equivalence.
    """
    def triples(rows):
        if any(not isinstance(r, (list, tuple)) or len(r) != 3 or
               any(not isinstance(x, str) or not x for x in r) for r in rows):
            raise ValueError('Relations must be nonempty string triples.')
        return {tuple(r) for r in rows}
    source, target = triples(source_relations), triples(target_relations)
    left = sorted({x for _, a, b in source for x in (a, b)})
    right = sorted({x for _, a, b in target for x in (a, b)})
    if not source or not target or len(left) > len(right):
        return {'method': 'Exact relation alignment', 'mappings': [], 'coverage': 0,
                'status': 'no_full_mapping', 'ambiguous': False, 'mappings_evaluated': 0,
                'reason': 'No full injective source-node mapping exists.'}
    search_size = math.perm(len(right), len(left))
    if search_size > 100000:
        # The permutation count is not the amount of work actually needed.
        # First solve the full-alignment constraints. A full match attains the
        # known upper bound len(source), so all full matches are exact winners.
        # Keep partial-match enumeration below unchanged when full matching
        # fails; domain pruning here must never discard a partial winner.
        edges = []
        domains = {node: set(right) for node in left}
        for predicate, a, b in sorted(source):
            options = {(x, y) for label, x, y in target
                       if label == predicate and (a == b) == (x == y)}
            edges.append((a, b, options))
            domains[a] &= {x for x, _ in options}
            domains[b] &= {y for _, y in options}
        visited, winners = 0, []

        def propagate(current):
            changed = True
            while changed:
                if any(not values for values in current.values()):
                    return False
                singles = [next(iter(values)) for values in current.values() if len(values) == 1]
                if len(set(singles)) != len(singles):
                    return False
                changed = False
                for node, values in current.items():
                    if len(values) > 1:
                        narrowed = values - set(singles)
                        changed |= narrowed != values
                        current[node] = narrowed
                for a, b, options in edges:
                    supported = {(x, y) for x, y in options
                                 if x in current[a] and y in current[b]}
                    for node, allowed in ((a, {x for x, _ in supported}),
                                          (b, {y for _, y in supported})):
                        narrowed = current[node] & allowed
                        changed |= narrowed != current[node]
                        current[node] = narrowed
            return all(current.values())

        def align(current):
            nonlocal visited
            visited += 1
            if visited > 100000:
                raise ValueError('Full-alignment constraint search exhausted 100000 actual search states; no incomplete set of mappings is reported.')
            if not propagate(current):
                return
            remaining = [node for node in left if len(current[node]) > 1]
            if not remaining:
                mapping = {node: next(iter(current[node])) for node in left}
                winners.append({'mapping': mapping,
                                'matched_relations': [list(row) for row in sorted(source)]})
                return
            node = min(remaining, key=lambda name: (len(current[name]), name))
            for value in sorted(current[node]):
                child = {name: set(values) for name, values in current.items()}
                child[node] = {value}
                align(child)

        align(domains)
        if winners:
            return {'method': 'Exact relation alignment', 'mappings': winners,
                    'coverage': 1.0, 'ambiguous': len(winners) != 1,
                    'status': 'ambiguous' if len(winners) != 1 else 'matched',
                    'mappings_evaluated': len(winners), 'search_states_evaluated': visited,
                    'theoretical_mapping_count': search_size,
                    'search_strategy': 'Full-alignment constraint propagation; exact upper bound attained',
                    'assumptions': 'Explicit shared relation vocabulary; structural match only, not factual transfer.'}
        raise ValueError(f'Exact alignment needs {search_size} mappings; decompose the relation graph for this interactive demonstrator (100000-map computational envelope).')
    best, winners = -1, []
    for candidate in permutations(right, len(left)):
        mapping = dict(zip(left, candidate))
        matches = [r for r in source if (r[0], mapping[r[1]], mapping[r[2]]) in target]
        score = len(matches)
        if score > best:
            best, winners = score, []
        if score == best:
            winners.append({'mapping': mapping, 'matched_relations': [list(r) for r in sorted(matches)]})
    if best == 0:
        return {'method': 'Exact relation alignment', 'mappings': [], 'coverage': 0,
                'status': 'no_positive_match', 'ambiguous': False,
                'mappings_evaluated': search_size,
                'assumptions': 'No shared labeled relation supports an alignment. Zero-score permutations are not positive analogies.'}
    return {'method': 'Exact relation alignment', 'mappings': winners,
            'coverage': best / len(source), 'ambiguous': len(winners) != 1,
            'status': 'ambiguous' if len(winners) != 1 else 'matched',
            'mappings_evaluated': search_size,
            'assumptions': 'Explicit shared relation vocabulary; structural match only, not factual transfer.'}


def reinforcement(actions, episodes, context='default', exploration=1.0):
    """Contextual bandit: learn action values from source-attributed outcomes.

    An episode has source, context, action, reward. Rewards can represent human
    feedback or actual measured workflow outcomes, with provenance explicit.
    Actions are the currently eligible choices. Keep historical outcomes for
    other contexts or now-ineligible actions, but exclude them from this choice.
    Returned choices are recommendations, never external actions. This is the
    one-step reinforcement-learning case, not multi-step policy intelligence.
    """
    if not actions or len(set(actions)) != len(actions) or any(not isinstance(a, str) for a in actions):
        raise ValueError('Supply distinct named actions.')
    _sourced(episodes)
    if _finite(exploration) < 0:
        raise ValueError('Exploration weight must be nonnegative.')
    exploration = Fraction(str(exploration))
    values = {a: [] for a in actions}
    included, excluded = [], []
    for episode in episodes:
        if not isinstance(episode['action'], str) or not episode['action']:
            raise ValueError('Feedback requires a nonempty named action.')
        _finite(episode['reward'])
        reward = Fraction(str(episode['reward']))
        reason = ('different_context' if episode.get('context', 'default') != context else
                  'currently_ineligible_action' if episode['action'] not in values else None)
        if reason:
            excluded.append({'source': episode['source'], 'action': episode['action'], 'reason': reason})
            continue
        values[episode['action']].append(reward)
        included.append(episode['source'])
    total = sum(len(v) for v in values.values())
    summary, scores = {}, {}
    for action, rewards in values.items():
        row = {'count': len(rewards), 'mean_reward': None, 'ucb': None,
               'mean_reward_exact': None, 'ucb_exact': None}
        if rewards:
            # A finite mean can have an overflowing intermediate sum. Keep
            # ordering separate from float presentation, including near ties.
            mean = sum(rewards) / len(rewards)
            bonus_factor = Fraction(str(math.sqrt(2 * math.log(max(1, total)) / len(rewards))))
            score = mean + exploration * bonus_factor
            scores[action] = score
            try:
                projection = float(score)
            except OverflowError:
                projection = None
            row.update(mean_reward=float(mean), ucb=projection,
                       mean_reward_exact=str(mean), ucb_exact=str(score))
        summary[action] = row
    unseen = [a for a in actions if not values[a]]
    selected = unseen[0] if unseen else max(actions, key=scores.__getitem__)
    return {'method': 'Contextual UCB action-outcome learning', 'context': context,
            'selected_action': selected, 'reason': 'Explore unobserved action' if unseen else 'Maximize learned reward plus uncertainty bonus',
            'observations': total, 'action_values': summary,
            'sources': included, 'retained_observations': len(episodes),
            'excluded_observations': excluded,
            'assumptions': ('Reported rewards are supplied observations, not invented human approval; one-step actions and explicit context. '
                            'Means and score comparisons use exact fractions of supplied decimal representations; '
                            'the logarithm/square-root exploration factor remains a floating-point approximation. '
                            'Numeric means/UCB are display projections; ucb=null with a nonnull ucb_exact means float overflow, '
                            'while count=0 means unobserved. Selection uses the unprojected scores.')}


HANDLERS = {'inductive': inductive, 'case_based': case_based,
            'analogical': analogical, 'reinforcement': reinforcement}
