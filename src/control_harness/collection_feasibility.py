"""Physical checks shared by the registered collectors."""
from itertools import combinations

import numpy as np

from .contracts import ContractError


def reject_overlapping_splits(conditions):
    """Catch an identical physical prefix under a different partition, including renamed/noisy runs.

    Sorted byte strings have contiguous common prefixes. Each partition pair
    can be scanned once, even when thousands of cases start from the same state.
    """
    groups = {}
    for split, initial, commands, label in conditions:
        matrix = np.asarray(commands, dtype='<f8').copy()
        matrix[matrix == 0] = 0.0  # Canonicalize signed zero before comparing bytes.
        groups.setdefault(split, []).append((tuple(initial), matrix.tobytes(), str(label)))
    for entries in groups.values():
        entries.sort()
    for (first, left), (second, right) in combinations(groups.items(), 2):
        i = j = 0
        while i < len(left) and j < len(right):
            a, u, source = left[i]
            b, v, target = right[j]
            if a == b and (u.startswith(v) or v.startswith(u)):
                raise ContractError(f"Duplicate physical trajectory prefix across splits: {first}/{source} and "
                                    f"{second}/{target}. Change the initial physical condition or command sequence.")
            if (a, u) < (b, v):
                i += 1
            else:
                j += 1


def check_initial_outputs(interface, matrix, trajectories):
    """An explicitly declared y=Cx already determines every reset output."""
    if matrix is None:
        return
    output_map = np.asarray(matrix, dtype=float)
    for row in trajectories:
        for value, channel in zip(output_map @ row['x0'], interface.outputs, strict=True):
            if not np.isfinite(value) or not channel.lower - 1e-12 <= value <= channel.upper + 1e-12:
                raise ContractError(f"trajectory {row['trajectory_id']} reset: {channel.name}={value} {channel.unit} "
                                    f"outside [{channel.lower}, {channel.upper}] from declared C @ x0; "
                                    "review the initial state and physical output limits")


def affine_equations(model, *, derivative=False):
    """Default to the compiled runtime step map, including integrated continuous models."""
    if model is None:
        return None
    from .modeling import DeclarativeDynamics
    if not isinstance(model, DeclarativeDynamics) or model.terms:
        return None
    names = ('derivative_A', 'derivative_B', 'derivative_E', 'C', 'derivative_bias') if derivative else ('A', 'B', 'E', 'C', 'bias')
    return tuple(getattr(model, name).detach().cpu().numpy() for name in names)


def steady_targets(model, plan, context, increment_bounds=None):
    """Check constant-reference equilibria of a known affine plant; keep finite transients valid."""
    continuous = getattr(model, 'transition_adapter', None) is not None
    matrices = affine_equations(model, derivative=continuous)
    if matrices is None:
        return {"status": "unknown", "reason": "no exact affine transition and output equations"}
    from scipy.optimize import linprog
    from .pgac_scenarios import scenario_series
    interface = model.interface
    A, B, E, C, bias = matrices
    # Continuous equilibria require zero derivative throughout the sampling
    # interval, including cases where a periodic orbit returns after one step.
    state_equation = -A if continuous else np.eye(interface.nx) - A
    equalities = np.block([[state_equation, -B], [C, np.zeros((interface.ny, interface.nu))]])
    bounds = [(v.lower, v.upper) for v in (*interface.states, *interface.controls)]
    zero_increment_allowed = all(lo <= 0 <= hi for lo, hi in increment_bounds or ())
    cache, outcomes = {}, []
    for row in plan['trajectories']:
        context.check()
        ref, dist = (scenario_series(row, name) for name in ('reference', 'disturbance'))
        if np.any(ref != ref[0]) or np.any(dist != dist[0]):
            status = "time_varying"
        elif not zero_increment_allowed:
            status = "infeasible"
        else:
            key = (tuple(ref[0]), tuple(dist[0]))
            if key not in cache:
                solution = linprog(np.zeros(len(bounds)), A_eq=equalities, b_eq=np.r_[E @ dist[0] + bias, ref[0]],
                                   bounds=bounds, method="highs")
                cache[key] = "feasible" if solution.success else "infeasible" if solution.status == 2 else "unknown"
            status = cache[key]
        outcomes.append({"trajectory_id": row["trajectory_id"], "equilibrium": status})
    return {"status": "checked", "method": "bounded_zero_derivative" if continuous else "bounded_discrete_fixed_point",
            "scope": "equilibrium existence only; finite-horizon tracking may have steady offset",
            "conditions": outcomes}


class PrefixProbe:
    """Only count verified real transitions, including them in the requested run."""
    def __init__(self, backend="live_adapter"):
        self.report = {"mode": "per_trajectory_contiguous_prefix", "backend": backend,
                       "max_prefix_steps": 3, "valid_prefix_rows": 0, "completed_prefixes": 0,
                       "restored_prefixes": 0, "additional_control_steps": 0}

    def valid(self, index, steps, trajectory_id, context, *, restored=False):
        limit = min(steps, self.report["max_prefix_steps"])
        if index >= limit:
            return
        self.report["valid_prefix_rows"] += 1
        if index + 1 == limit:
            self.report["completed_prefixes"] += 1
            self.report["restored_prefixes"] += int(restored)
            context.progress("feasibility_prefix_checked", trajectory_id=trajectory_id, verified_steps=limit,
                             restored=restored, remaining_steps=steps-limit)
