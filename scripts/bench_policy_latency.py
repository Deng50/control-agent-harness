"""Compare two standalone runtimes on the same released weights and expert contexts.

Run from the repo with PYTHONPATH=src. The old bundle is opened read-only.
Controller-only timings follow external_policy_evaluation._benchmark_python.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import threadpoolctl
import torch

from bench_pgac_verify import load_module
from control_harness.artifacts import Workspace
from control_harness.expert_adapter import load_external_expert
from control_harness.external_expert import _expert_selection
from control_harness.external_policy_evaluation import _benchmark_python, _feature_vector
from control_harness.runtime import OperationContext


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(ns):
    values = np.asarray(ns, dtype=np.float64) / 1000
    return {
        "n": values.size,
        "median_us": float(np.median(values)),
        "p95_us": float(np.percentile(values, 95)),
        "mean_us": float(values.mean()),
    }


def load_case(study, artifact):
    directory = study / "workspace/artifacts" / artifact
    report = read(directory / "report.json")
    if report["selected_version"] != "candidate" or not report["final_acceptance"]["approved"]:
        raise ValueError("Select a PGAC delivery accepted on its original plant.")
    expert_file = study / "materials/mpc.py"
    expert = load_module(expert_file, "bench_mpc_source")
    spec = read(study / "materials/expert-adapter.json")
    diagnostics = read(directory / "test-expert-diagnostics.json")
    dataset = study / "workspace/artifacts" / report["external_expert_dataset"]
    data = read(dataset / "dataset.json")
    mappings = data["source_mapping"]["signals"]
    columns = [
        (mappings[f["signal"]]["array"], mappings[f["signal"]]["column"]) for f in data["feature_order"]
    ]
    with np.load(directory / "test-expert-rollout.npz") as arrays:
        observations = zip(
            *(arrays[key] for key in ("observation", "reference", "d", "previous_u")), strict=True
        )
        contexts = [
            (*row, diagnostic["memory_before"], spec["parameters"])
            for row, diagnostic in zip(observations, diagnostics, strict=True)
        ]
        original_actions = arrays["u"].copy()
        trajectory_ids = arrays["trajectory_id"].copy()
    return directory, expert, columns, contexts, original_actions, trajectory_ids, report


def student_call(policy, columns, context):
    observation, reference, disturbance, previous = context[:4]
    features = _feature_vector(columns, observation, reference, disturbance, previous)
    return policy.predict(features, previous_action=previous)


def measure_calls(calls, contexts, passes):
    # Rotate the first controller for every row and every pass.
    names = tuple(calls)
    elapsed = {name: np.empty((passes, len(contexts)), dtype=np.int64) for name in names}
    for rep in range(passes):
        for index, context in enumerate(contexts):
            offset = (rep + index) % len(names)
            for name in names[offset:] + names[:offset]:
                start = perf_counter_ns()
                calls[name](context)
                elapsed[name][rep, index] = perf_counter_ns() - start
    return elapsed


def stage_probe(stack, policy, columns):
    # Instrument a second pass only. The implementation still runs the real
    # predict(), actual MLP layers and actual amplitude/slew-rate projection.
    boundaries = {}

    def probe(original, begin=None, end=None):
        def observed(*args, **kwargs):
            if begin is not None:
                boundaries[begin] = perf_counter_ns()
            result = original(*args, **kwargs)
            if end is not None:
                boundaries[end] = perf_counter_ns()
            return result

        return observed

    segments = (
        "feature_assembly",
        "validate_normalize_dispatch",
        "network",
        "rescale_validate_raw",
        "action_constraints",
        "return",
        "input_preprocessing",
        "total_instrumented",
    )
    samples = {key: [] for key in segments}
    projection = "_project_row" if hasattr(policy, "_project_row") else "project_tensor"
    # Both real methods contain the entire MLP, including activations,
    # and neither method contains input or output scaling.
    target, method = (
        (policy, "_row_network") if hasattr(policy, "_row_network") else (policy.network, "forward")
    )
    stack.enter_context(patch.object(target, method, probe(getattr(target, method), "net_start", "net_end")))
    stack.enter_context(
        patch.object(policy, projection, probe(getattr(policy, projection), "project_start", "project_end"))
    )

    def sample(context):
        obs, ref, dist, previous = context[:4]
        boundaries.clear()
        start = perf_counter_ns()
        features = _feature_vector(columns, obs, ref, dist, previous)
        assembled = perf_counter_ns()
        policy.predict(features, previous_action=previous)
        end = perf_counter_ns()
        ticks = [
            start,
            assembled,
            boundaries["net_start"],
            boundaries["net_end"],
            boundaries["project_start"],
            boundaries["project_end"],
            end,
        ]
        durations = [b - a for a, b in zip(ticks[:-1], ticks[1:], strict=True)]
        durations.extend([ticks[2] - start, end - start])
        for key, value in zip(segments, durations, strict=True):
            samples[key].append(value)

    return sample, samples


def profile_stages(policies, columns, contexts):
    with ExitStack() as stack:
        probes = {name: stage_probe(stack, policy, columns) for name, policy in policies.items()}
        measure_calls({name: sample for name, (sample, _) in probes.items()}, contexts, 3)
    return {
        name: {stage: stats(ns) for stage, ns in samples.items()} for name, (_, samples) in probes.items()
    }


def tensor_checks(policy, columns, contexts):
    # Exclusive from the coarse stage run. Conversion + dtype/shape/finite
    # checks here are SUBSETS of the input and projection times, not addends.
    original = policy._tensor
    samples = {}

    def observed(value, width, label):
        start = perf_counter_ns()
        output = original(value, width, label)
        samples.setdefault(label, []).append(perf_counter_ns() - start)
        return output

    with patch.object(policy, "_tensor", observed):
        for context in contexts:
            student_call(policy, columns, context)
    return {key: stats(values) for key, values in samples.items()}


def official_pairs(study, directory, report, columns, policies):
    """Run the product benchmark: its original 8 warmups and 64 sequential calls."""
    spec, source, _, material = _expert_selection(Workspace(study / "workspace"), report["expert"])
    with np.load(directory / "test-expert-rollout.npz") as arrays:
        recorded = {"arrays": dict(arrays), "diagnostics": read(directory / "test-expert-diagnostics.json")}
    result = {}
    for name, policy in policies.items():
        adapter = load_external_expert(source, spec, expected_file_hashes=material["files"])
        try:
            pair = _benchmark_python(
                adapter,
                policy,
                columns,
                recorded,
                report["controller_benchmark"]["settings"],
                OperationContext(),
            )
            result[name] = {
                label: stats(np.asarray(pair[key]["raw_seconds"]) * 1e9)
                for label, key in (("mpc", "expert"), ("network", "imitation"))
            }
        finally:
            adapter.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", type=Path, required=True, help="Frozen bench_pgac_seed_release experiment directory"
    )
    parser.add_argument("--artifact", required=True, help="Accepted external_optimized_policy artifact ID")
    parser.add_argument(
        "--new-bundle",
        type=Path,
        help="Re-export with unchanged model.pt; omit to measure only the old runtime",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON path; raw uninstrumented timings are saved alongside it as NPZ",
    )
    parser.add_argument("--passes", type=int, default=9)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    directory, expert, columns, contexts, original_actions, ids, report = load_case(
        args.study, args.artifact
    )
    bundles = {"old": directory / "bundle"}
    if args.new_bundle:
        bundles["optimized"] = args.new_bundle
    weights = {key: digest(path / "model.pt") for key, path in bundles.items()}
    if len(set(weights.values())) != 1:
        raise ValueError("model.pt SHA-256 differs between the two implementations.")
    policies = {
        key: load_module(path / "policy_runtime.py", "bench_" + key).load_external_policy(path)
        for key, path in bundles.items()
    }
    if args.new_bundle:
        policies["frozen_numpy"] = policies["optimized"].freeze_numpy_controller()
    calls = {"mpc": lambda c: expert.control(*c)}
    calls.update(
        {key: (lambda c, p=policy: student_call(p, columns, c)) for key, policy in policies.items()}
    )
    historical = report["controller_benchmark"]
    n_original = min(len(contexts), historical["settings"]["repeats"])
    torch.set_num_threads(1)
    with threadpoolctl.threadpool_limits(limits=1):
        pools = threadpoolctl.threadpool_info()
        if any(pool["num_threads"] != 1 for pool in pools):
            raise ValueError("A numerical runtime exceeded one thread.")
        branches = np.zeros(len(contexts), dtype=bool)
        # Count constrained solves in an UNTIMED correctness pass.
        solve = expert.minimize
        action_differences = {name: 0.0 for name in policies if name != "old"}

        def track_solve(*args, **kwargs):
            branches[index] = True
            return solve(*args, **kwargs)

        with patch.object(expert, "minimize", track_solve):
            for index, ctx in enumerate(contexts):
                action, _, status = calls["mpc"](ctx)
                if status != "ok":
                    raise RuntimeError("MPC solve failed on a stored context.")
                np.testing.assert_allclose(action, original_actions[index], rtol=0, atol=1e-12)
                baseline = calls["old"](ctx)
                for name in action_differences:
                    action = calls[name](ctx)
                    if name == "optimized":
                        np.testing.assert_array_equal(action, baseline)
                    else:
                        np.testing.assert_allclose(action, baseline, atol=1e-12, rtol=0)
                    action_differences[name] = max(
                        action_differences[name], float(np.max(np.abs(action - baseline)))
                    )
        # Warm both linear algebra and activation/constraint kernels on all
        # contexts before recording any individual controller measurement.
        for context in contexts:
            for call in calls.values():
                call(context)
        elapsed = measure_calls(calls, contexts, args.passes)
        groups = {
            "historical_first_contexts": np.arange(len(contexts)) < n_original,
            "all_blind_contexts": np.ones(len(contexts), dtype=bool),
        }
        results = {}
        for key, mask in groups.items():
            selected = [c for c, keep in zip(contexts, mask, strict=True) if keep]
            medians = {
                name: (np.median(samples[:, mask], axis=1) / 1000).tolist()
                for name, samples in elapsed.items()
            }
            mpc_branches = {
                branch: stats(elapsed["mpc"][:, mask & branch_mask])
                for branch, branch_mask in (("closed_form", ~branches), ("constrained_slsqp", branches))
                if np.any(mask & branch_mask)
            }
            results[key] = {
                "context_count": len(selected),
                "trajectory_count": int(len(np.unique(ids[mask]))),
                "slsqp_contexts": int(branches[mask].sum()),
                "whole_call": {name: stats(samples[:, mask]) for name, samples in elapsed.items()},
                "mpc_branch_timings": mpc_branches,
                "block_medians_us": medians,
                "stages": profile_stages(policies, columns, selected),
            }
        legacy_checks = tensor_checks(policies["old"], columns, contexts)
        official = official_pairs(args.study, directory, report, columns, policies)
        overhead = []
        for _ in range(10000):
            start = perf_counter_ns()
            overhead.append(perf_counter_ns() - start)
    evidence = {
        "artifact": args.artifact,
        "weight_sha256": weights["old"],
        "runtime_sha256": {k: digest(v / "policy_runtime.py") for k, v in bundles.items()},
        "source_sha256": {
            "expert": digest(args.study / "materials/mpc.py"),
            "expert_rollout": digest(directory / "test-expert-rollout.npz"),
        },
        "benchmark_scope": (
            "Single raw MPC function or feature assembly + public NN predict. Controller-internal input, "
            "finiteness and action-constraint checks are timed. Each controller is warmed, timed without "
            "probes and alternated on the same expert context. Plant simulation, disk I/O, benchmark "
            "context construction and post-call harness validation are outside the timer. The archived "
            "run used sequential blocks, so absolute times can vary."
        ),
        "stage_scope": (
            "Separately instrumented calls. Network spans the MLP's actual Sequential.forward (original) or "
            "_row_network (optimized), including all Linear and activation operations. Preprocessing "
            "includes physical feature assembly, validation, normalization and dispatch to the network. "
            "Output includes return from the MLP, inverse scaling and raw-action checks. Action constraints "
            "include previous-action validation and amplitude/rate projection. Return includes policy "
            "dispatch exit and result conversion. Stage percentiles need not sum to whole-call percentiles."
        ),
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch_threads": torch.get_num_threads(),
            "pools": [{k: p.get(k) for k in ("internal_api", "version", "num_threads")} for p in pools],
        },
        "passes": args.passes,
        "max_action_difference_on_expert_contexts_N": action_differences,
        "frozen_controller_scope": "Explicit coefficient snapshot before timing. NumPy float64 MLP and public predict; no fitting.",
        "unit": "microseconds",
        "clock_pair": stats(overhead),
        "archived_us": {
            k: historical[k]["median"] * 1e6
            for k in ("expert", "expert_repeated_for_candidate_pair", "candidate")
        },
        "official_product_benchmark": official,
        "legacy_tensor_validation_and_conversion": legacy_checks,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output.with_suffix(".npz"), **elapsed, trajectory_id=ids, slsqp=branches)
    print(json.dumps({k: v["whole_call"] for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
