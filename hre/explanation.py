"""Finite human-specified explanation, causal models and qualitative reasoning.

Models and priors are explicit assumptions, not discovered real-world causes.
Counterfactuals share a supplied exogenous root and deterministic mechanisms.
"""
from __future__ import annotations
from fractions import Fraction
from itertools import product as _iproduct, combinations as _combinations
from math import isfinite, log
from hre.belief import normalize, Factor, enumerate_posterior, validate_model


class AbductionEngine:
    """Rank explicit hypotheses by likelihood, prior and coverage penalty.

    Conditional independence of supplied observations given a hypothesis is
    assumed. Scores include the declared heuristic coverage penalty and are
    rankings, not calibrated posterior probabilities.
    """
    def __init__(self, observations: dict, hypotheses: dict, explains: dict,
                 coverage_penalty: float = 0.7):
        self.obs = observations
        self.hyp = normalize(hypotheses)
        weights = {name: Fraction(str(value)) for name, value in hypotheses.items()}
        total = sum(weights.values())
        self._exact_hyp = {name: weight / total for name, weight in weights.items()}
        self.explains = explains
        if (isinstance(coverage_penalty, bool) or not isinstance(coverage_penalty, (int, float))
                or not isfinite(coverage_penalty) or not 0 <= coverage_penalty <= 1):
            raise ValueError('coverage_penalty must be in [0,1]')
        self.coverage_penalty = coverage_penalty
        for likelihoods in observations.values():
            if set(likelihoods) != set(hypotheses) or any(
                isinstance(p, bool) or not isinstance(p, (int, float))
                or not isfinite(p) or not 0 <= p <= 1 for p in likelihoods.values()
            ):
                raise ValueError('Supply a likelihood in [0,1] for every observation/hypothesis pair')
        if set(explains) - set(hypotheses) or any(set(cov) - set(observations) for cov in explains.values()):
            raise ValueError('Explanation coverage must name known hypotheses and observations')

    def rank_exact(self) -> list[tuple[str, Fraction, list[str]]]:
        """Compare exact products of parsed values' decimal representations.

        Display rounding and float logarithms can both erase distinctions.
        Rational products preserve both real ties and positive tiny support.
        """
        out = []
        for name, prior in self._exact_hyp.items():
            cov = self.explains.get(name, set())
            score = prior
            for observation in self.obs:
                score *= Fraction(str(self.obs[observation][name]))
            missing = len(set(self.obs) - set(cov))
            score *= Fraction(str(self.coverage_penalty)) ** missing
            out.append((name, score, sorted(cov)))
        return sorted(out, key=lambda row: (-row[1], row[0]))

    def rank_log(self) -> list[tuple[str, float, list[str]]]:
        """Approximate log projections in exact rank order, not tie keys."""
        return [(name, log(score.numerator) - log(score.denominator)
                 if score else float('-inf'), cov)
                for name, score, cov in self.rank_exact()]

    def rank(self) -> list[tuple[str, float, list[str]]]:
        """Compatibility float scores; ordering retains exact-product ranking."""
        return [(name, float(score), cov) for name, score, cov in self.rank_exact()]


class CausalDAG:
    """Human-specified DAG: observation versus truncated-factor intervention.

    CPTs support observation/intervention under the asserted causal model, not
    causal discovery. Counterfactuals need one explicit exogenous root plus
    deterministic endogenous mechanisms. Stochastic CPTs alone do not specify
    how randomness is shared between factual and alternative worlds.
    """
    def __init__(self, domains: dict, factors: list):
        self.domains = dict(domains)
        self.factors = list(factors)
        # A missing exogenous prior may be supplied to counterfactual().
        validate_model(self.domains, self.factors, exempt=self.domains)

    def _posterior_over(self, query: str, pinned: dict, factors: list,
                        intervened=()) -> dict:
        return enumerate_posterior(self.domains, factors, query, pinned, intervened)

    def observe(self, query: str, evidence: dict) -> dict:
        return self._posterior_over(query, dict(evidence), self.factors)

    def do(self, query: str, intervention: dict, evidence: dict = None) -> dict:
        """P(query | do(intervention), evidence) under graph surgery."""
        if any(name not in self.domains or value not in self.domains[name]
               for name, value in intervention.items()):
            raise ValueError('Intervention must use values in the declared domains')
        if any(name in intervention and intervention[name] != value
               for name, value in (evidence or {}).items()):
            raise ValueError('Conflicting evidence and intervention have zero support')
        factors = [f for f in self.factors if f.child not in intervention]
        pinned = dict(evidence or {})
        pinned.update(intervention)
        return self._posterior_over(query, pinned, factors, intervention)

    def counterfactual(self, query: str, latent: str, latent_vals: dict,
                       factual: dict, intervention: dict) -> dict:
        """Abduce shared exogenous state, intervene, predict in that same state.

        latent_vals explicitly supplies/replaces the exogenous prior. All other
        mechanisms must be deterministic. A joint finite exogenous state can
        encode multiple noise variables, with its joint prior supplied by the
        person building the model. No independence/cross-world noise is guessed.
        """
        if latent not in self.domains or set(latent_vals) != set(self.domains[latent]):
            raise ValueError('Latent prior must cover its declared domain')
        if latent in intervention:
            raise ValueError('Counterfactual intervention targets endogenous variables')
        if any(name not in self.domains or value not in self.domains[name]
               for name, value in intervention.items()):
            raise ValueError('Intervention must use values in the declared domains')
        endogenous = [f for f in self.factors if f.child != latent]
        if any(f.parents for f in self.factors if f.child == latent):
            raise ValueError('The shared exogenous latent must be a root')
        for factor in endogenous:
            for parents in _iproduct(*(self.domains[p] for p in factor.parents)):
                row = factor.row(parents)
                if sum(p == 1.0 for p in row.values()) != 1 or any(p not in (0.0, 1.0) for p in row.values()):
                    raise ValueError('Counterfactuals require deterministic endogenous mechanisms with uncertainty in the explicit latent root')
        prior_factor = Factor(latent, (), {(): dict(latent_vals)})
        factual_factors = endogenous + [prior_factor]
        latent_posterior = self._posterior_over(latent, factual, factual_factors)
        counterfactual_factors = [f for f in endogenous if f.child not in intervention]
        prediction = {value: 0.0 for value in self.domains[query]}
        for latent_value, weight in latent_posterior.items():
            if weight == 0:
                continue
            pinned = dict(intervention)
            pinned[latent] = latent_value
            for value, probability in self._posterior_over(
                query, pinned, counterfactual_factors, set(intervention) | {latent}
            ).items():
                prediction[value] += weight * probability
        return normalize(prediction)

    def descendants(self, x: str) -> set:
        if x not in self.domains:
            raise ValueError('Unknown model variable')
        descendants, frontier = set(), [x]
        while frontier:
            variable = frontier.pop()
            for factor in self.factors:
                if variable in factor.parents and factor.child not in descendants:
                    descendants.add(factor.child)
                    frontier.append(factor.child)
        return descendants

    def needs_adjustment(self, x: str, y: str) -> list[str]:
        """One smallest backdoor set by exact d-separation on the supplied DAG.

        All named variables are assumed observable/eligible. Other valid sets
        may exist. Outcome parents alone do not establish a backdoor set.
        """
        if x not in self.domains or y not in self.domains or x == y:
            raise ValueError('Adjustment requires two distinct model variables')
        parents = {variable: set() for variable in self.domains}
        for factor in self.factors:
            parents[factor.child] = set(factor.parents) - {x}
        candidates = sorted(set(self.domains) - self.descendants(x) - {x, y})
        for size in range(len(candidates) + 1):
            for chosen in _combinations(candidates, size):
                conditioned = set(chosen)
                ancestors = {x, y} | conditioned
                frontier = list(ancestors)
                while frontier:
                    for parent in parents[frontier.pop()]:
                        if parent not in ancestors:
                            ancestors.add(parent)
                            frontier.append(parent)
                graph = {variable: set() for variable in ancestors}
                for child in ancestors:
                    ps = parents[child] & ancestors
                    for parent in ps:
                        graph[child].add(parent)
                        graph[parent].add(child)
                    for a, b in _combinations(ps, 2):
                        graph[a].add(b)
                        graph[b].add(a)
                visited, frontier = {x}, [x]
                while frontier:
                    for neighbor in graph[frontier.pop()] - conditioned - visited:
                        visited.add(neighbor)
                        frontier.append(neighbor)
                if y not in visited:
                    return list(chosen)
        raise ValueError('No eligible backdoor adjustment set exists')


class ModelBasedDiagnoser:
    """Enumerate component modes and run the supplied system mechanism.

    Observations may be partial. Candidates rank by consistency, fault count,
    then joint prior. Component health is independent; multiple fault modes
    split that component's supplied fault probability equally. These are model
    assumptions, not learned frequencies. Runtime model failures propagate.
    Prior comparisons use exact parsed decimal values; floats are projections.
    """
    def __init__(self, components: dict, healthy: str, priors_ok: dict,
                 system_model, observed: dict):
        self.components = components
        self.healthy = healthy
        self.priors_ok = priors_ok
        self.system_model = system_model
        self.observed = observed

    def diagnose(self, max_faults: int = 2):
        if not isinstance(self.components, dict) or not all(
                isinstance(v, (list, tuple)) and v for v in self.components.values()):
            raise ValueError(
                'components must be a mapping of component name to its distinct '
                'modes with the healthy mode first (e.g. {updater: [true, '
                'stale_after_batch]}), and priors_ok must map each component to a '
                'numeric healthy probability supplied in the human text. A list of '
                'descriptors is not a structure model: either encode the mapping '
                'with text-supplied probabilities or drop the family and name what '
                'the text is missing in assumptions.missing_inputs.')
        components = sorted(self.components)
        if not isinstance(self.healthy, str):
            raise ValueError(
                'healthy must be the healthy mode NAME (a string that appears '
                'in every component\'s modes list, e.g. "healthy"), not a '
                'mapping of probabilities: probability mappings belong in '
                'priors_ok')
        if any(self.healthy not in modes or len(modes) != len(set(modes))
               for modes in self.components.values()):
            raise ValueError('Each component needs distinct modes including healthy')
        if set(components) != set(self.priors_ok) or any(
            isinstance(p, bool) or not isinstance(p, (int, float))
            or not isfinite(p) or not 0 <= p <= 1 for p in self.priors_ok.values()
        ):
            raise ValueError('Supply a healthy probability for every component')
        if type(max_faults) is not int or max_faults < 0:
            raise ValueError('max_faults must be a nonnegative integer')
        self.last_candidates = []
        for modes in _iproduct(*(self.components[c] for c in components)):
            state = dict(zip(components, modes))
            faulty = tuple(c for c in components if state[c] != self.healthy)
            if len(faulty) > max_faults:
                continue
            predicted = self.system_model(state)
            consistent = all(key in predicted and predicted[key] == value
                             for key, value in self.observed.items())
            prior = Fraction(1)
            for c in components:
                healthy_prior = Fraction(str(self.priors_ok[c]))
                prior *= (healthy_prior if state[c] == self.healthy else
                          (1 - healthy_prior) / (len(self.components[c]) - 1))
            self.last_candidates.append({'state': state, 'faulty': list(faulty),
                                         'predicted': predicted, 'consistent': consistent,
                                         '_exact_prior': prior})
        self.last_candidates.sort(key=lambda row: (not row['consistent'], len(row['faulty']), -row['_exact_prior'], repr(row['state'])))
        for row in self.last_candidates:
            prior = row.pop('_exact_prior')
            row['joint_prior'] = float(prior)
            row['prior_supported'] = prior > 0
            row['log_joint_prior'] = log(prior.numerator) - log(prior.denominator) if prior else None
        return [(tuple(row['faulty']), row['consistent'], row['joint_prior'])
                for row in self.last_candidates]


class Sign:
    """Finite qualitative sign: rising(+), steady(0), falling(-), unknown(?).

    Opposite-sign sums are unknown; zero times any finite quantity is zero.
    """
    VALS = ('+', '0', '-', '?')
    _ADD = {('+', '+'): '+', ('-', '-'): '-', ('0', '0'): '0',
            ('0', '+'): '+', ('+', '0'): '+', ('0', '-'): '-', ('-', '0'): '-',
            ('+', '-'): '?', ('-', '+'): '?', ('+', '?'): '?', ('?', '+'): '?',
            ('-', '?'): '?', ('?', '-'): '?', ('0', '?'): '?', ('?', '0'): '?',
            ('?', '?'): '?'}
    _MUL = {('+', '+'): '+', ('-', '-'): '+', ('+', '-'): '-', ('-', '+'): '-',
            ('0', '+'): '0', ('0', '-'): '0', ('+', '0'): '0', ('-', '0'): '0',
            ('0', '0'): '0', ('0', '?'): '0', ('?', '0'): '0', ('+', '?'): '?',
            ('?', '+'): '?', ('-', '?'): '?', ('?', '-'): '?', ('?', '?'): '?'}

    def __init__(self, v: str):
        if v not in self.VALS:
            raise ValueError(f'Sign must be one of {self.VALS}')
        self.v = v

    def __add__(self, other):
        return Sign(self._ADD[(self.v, other.v)])

    def __mul__(self, other):
        return Sign(self._MUL[(self.v, other.v)])

    def __neg__(self):
        return Sign({'+': '-', '-': '+', '0': '0', '?': '?'}[self.v])

    def __repr__(self):
        return self.v

    def __eq__(self, other):
        return isinstance(other, Sign) and self.v == other.v

    def __hash__(self):
        return hash(('Sign', self.v))


def qualitative_influence(chain: list[tuple[str, str]], dX: Sign) -> Sign:
    """Propagate monotonic inc/dec relations without inventing magnitudes."""
    sign = dX
    for kind, _label in chain:
        if kind not in ('inc', 'dec'):
            raise ValueError('Qualitative relations must specify inc or dec')
        sign = sign if kind == 'inc' else -sign
    return sign
