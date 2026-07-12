"""Per-head compression planner for DiTFastAttnV2 (the ILP step).

Given, for one attention layer at one denoising step, the per-head *influence* (relative
squared error vs. full attention) of each candidate compression method and each method's
*latency saving*, choose **at most one method per head** to maximize total latency saved
subject to a total-error budget ``alpha`` (Σ influence ≤ alpha). Heads with no chosen
method stay full attention.

This is the small 0/1 problem DiTFastAttnV2 solves with an ILP (pyomo + glpk). We ship a
dependency-free **greedy knapsack** planner as the default (near-optimal for this tiny
per-head problem) and an optional exact **ILP** backend that matches upstream when pyomo +
glpk are installed.

Both planners are pure functions over plain dicts/lists — no torch, no GPU — so they are
unit-tested directly.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# A candidate key is (head_index, method_name). influence[key] = relative squared error
# that picking `method` for `head` would introduce; latency[method] = latency saved by it.
Candidate = Tuple[int, str]


def solve_greedy(
    influence: Dict[Candidate, float],
    latency: Dict[str, float],
    alpha: float,
) -> List[Tuple[int, str]]:
    """Greedy per-head method selection under a total-influence budget.

    Parameters
    ----------
    influence :
        ``{(head, method): relative_squared_error}``. Only candidates whose error is small
        enough to be worth considering should be passed in (the caller pre-filters, exactly
        like upstream's ``rse < alpha/H*1.5`` gate).
    latency :
        ``{method: latency_saving}`` — higher means more compute saved. Method names must
        cover every method appearing in ``influence``.
    alpha :
        Total error budget; the sum of chosen candidates' influence must not exceed it.

    Returns
    -------
    list of ``(head, method)``
        At most one entry per head — the selected compression for that head. Heads absent
        from the result stay full attention. Empty when ``alpha <= 0``.

    Notes
    -----
    Greedy rule: sort candidates by *efficiency* (latency saved per unit error, then by raw
    latency saved) descending and take them while the head is still unassigned and the
    running error stays within budget. For the per-head problem (a handful of heads × 3-4
    methods, one-method-per-head constraint) this matches the ILP optimum in practice; the
    exact ILP is available via :func:`solve_ilp` when you want a guarantee.
    """
    if alpha is None or alpha <= 0 or not influence:
        return []

    def _efficiency(item: Tuple[Candidate, float]) -> Tuple[float, float]:
        (_, method), infl = item
        lat = latency.get(method, 0.0)
        # Zero-error candidates (e.g. exact caches) are strictly best: rank by latency.
        eff = lat / infl if infl > 1e-12 else float("inf")
        return (eff, lat)

    ordered = sorted(influence.items(), key=_efficiency, reverse=True)

    chosen: List[Tuple[int, str]] = []
    assigned: set[int] = set()
    used = 0.0
    for (head, method), infl in ordered:
        if head in assigned:
            continue
        if used + infl > alpha:
            continue
        chosen.append((head, method))
        assigned.add(head)
        used += infl
    return chosen


def solve_ilp(
    influence: Dict[Candidate, float],
    latency: Dict[str, float],
    alpha: float,
) -> List[Tuple[int, str]]:
    """Exact 0/1 ILP selection (pyomo + glpk), matching DiTFastAttnV2 upstream.

    Same signature and semantics as :func:`solve_greedy`, solved to optimality:
    maximize Σ latency[method]·x subject to Σ influence·x ≤ alpha and Σ_method x[head] ≤ 1.

    Raises :class:`..registry.MissingBackendError` if pyomo / the glpk solver are missing.
    """
    if alpha is None or alpha <= 0 or not influence:
        return []
    try:
        from pyomo.environ import (
            ConcreteModel,
            Constraint,
            NonNegativeIntegers,
            Objective,
            SolverFactory,
            Var,
            maximize,
        )
    except Exception as e:  # pyomo not installed
        from ...registry import MissingBackendError

        raise MissingBackendError(
            "DiTFastAttnV2 planner='ilp' needs pyomo + a glpk solver "
            "(pip install lvm-optimizer[dfa2]; and install glpk, e.g. `apt-get install glpk-utils`). "
            "Use planner='greedy' for the dependency-free default."
        ) from e

    model = ConcreteModel()
    names: Dict[str, dict] = {}
    heads: set[int] = set()
    for (head, method), infl in influence.items():
        name = f"x_{head}_{method}"
        names[name] = {"head": head, "method": method, "influence": infl,
                       "latency": latency.get(method, 0.0)}
        setattr(model, name, Var(domain=NonNegativeIntegers, bounds=(0, 1)))
        heads.add(head)

    # one method per head
    for head in heads:
        group = [n for n, m in names.items() if m["head"] == head]
        if len(group) > 1:
            setattr(
                model, f"con_head_{head}",
                Constraint(rule=lambda mdl, g=group: sum(getattr(mdl, n) for n in g) <= 1),
            )
    # total error budget
    model.con_alpha = Constraint(
        rule=lambda mdl: sum(getattr(mdl, n) * names[n]["influence"] for n in names) <= alpha
    )
    # maximize latency saved
    model.obj = Objective(
        rule=lambda mdl: sum(getattr(mdl, n) * names[n]["latency"] for n in names),
        sense=maximize,
    )

    try:
        SolverFactory("glpk").solve(model)
    except Exception as e:
        from ...registry import MissingBackendError

        raise MissingBackendError(
            "DiTFastAttnV2 planner='ilp' could not run the glpk solver "
            f"({type(e).__name__}: {e}). Install glpk or use planner='greedy'."
        ) from e

    chosen: List[Tuple[int, str]] = []
    for name, meta in names.items():
        if round(float(getattr(model, name).value or 0)) == 1:
            chosen.append((meta["head"], meta["method"]))
    return chosen


def solve(influence, latency, alpha, backend: str = "greedy"):
    """Dispatch to the greedy (default) or exact-ILP planner by name."""
    if backend == "ilp":
        return solve_ilp(influence, latency, alpha)
    if backend == "greedy":
        return solve_greedy(influence, latency, alpha)
    raise ValueError(f"Unknown planner backend {backend!r}; use 'greedy' or 'ilp'.")
