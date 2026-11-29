"""Re-export the released spring Actor and replay the old and new ZIPs on its frozen test cases."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath
import runpy
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(trace, physical, limits):
    x, y, u = (trace[key] for key in ("next_x", "next_y", "u"))
    change = u - trace["previous_u"]
    violation = np.zeros(len(u), dtype=bool)
    for values, bounds in (
        (x, [[v["lower"], v["upper"]] for v in physical["interface"]["states"]]),
        (y, [[v["lower"], v["upper"]] for v in physical["interface"]["outputs"]]),
        (u, limits["bounds"]),
        (change, limits["rate_bounds"]),
    ):
        lower, upper = np.array(bounds).T
        violation |= ((values < lower - 1e-6) | (values > upper + 1e-6)).any(axis=1)

    def rms(values):
        return float(np.sqrt(np.mean(values**2)))

    return {
        "tracking_rmse_m": rms(y - trace["reference"]),
        "force_rms_N": rms(u),
        "increment_rms_N": rms(change),
        "violation_steps": int(violation.sum()),
    }


def isolated_replay(study, scratch):
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("Replay requires python -I -B")
    helpers = runpy.run_path(str(Path(__file__).with_name("bench_pgac_verify.py")))
    release = read(study / "summary.json")["release"]
    artifact = study / "workspace/artifacts" / release["artifact"]
    original_zip = study / "workspace/.report-downloads" / PureWindowsPath(release["archive"]).name
    old_sha = helpers["unpack_archive"](artifact, original_zip, scratch / "old")
    if old_sha != release["verification"]["loaded_from_verified_zip_sha256"]:
        raise ValueError("Original download does not match the accepted release")
    new_root = scratch / "new/bundle"
    new_root.mkdir(parents=True)
    # Validate every byte, including the runtime itself, before importing code from the ZIP.
    members = {p.name: digest(p) for p in (scratch / "bundle").iterdir()}
    with ZipFile(scratch / "optimized-policy.zip") as package:
        if sorted(package.namelist()) != sorted("bundle/" + name for name in members):
            raise ValueError("New archive inventory differs from the standalone export")
        for name, expected in members.items():
            contents = package.read("bundle/" + name)
            if hashlib.sha256(contents).hexdigest() != expected:
                raise ValueError("New archive member differs from the standalone export: " + name)
            (new_root / name).write_bytes(contents)
    roots = {"original": scratch / "old/bundle", "optimized": new_root}
    for root in roots.values():
        if digest(root / "model.pt") != release["policy_sha256"]:
            raise ValueError("model.pt differs from the released bytes")
    torch.set_num_threads(1)
    policies = {
        name: helpers["load_module"](root / "policy_runtime.py", name).load_external_policy(root)
        for name, root in roots.items()
    }
    states = [policy.network.state_dict() for policy in policies.values()]
    if states[0].keys() != states[1].keys() or not all(
        torch.equal(w, states[1][k]) for k, w in states[0].items()
    ):
        raise ValueError("Loaded policy parameters differ")
    policies["frozen_numpy"] = policies["optimized"].freeze_numpy_controller()
    materials = study / "materials"
    frozen = read(study / "pretraining.json")
    for name in ("plant.py", "plant-adapter.json", "evaluation.json"):
        if digest(materials / name) != frozen[name]:
            raise ValueError("Frozen experiment input changed: " + name)
    plant = helpers["load_module"](materials / "plant.py", "original_plant")
    physical = read(materials / "plant-adapter.json")
    limits = read(new_root / "action_constraints.json")
    cases = read(materials / "evaluation.json")["scenarios"]
    trajectory_file = artifact / "test-candidate-rollout.npz"
    if digest(trajectory_file) != read(artifact / "artifact.json")["files"][trajectory_file.name]:
        raise ValueError("Original trajectory archive changed")
    recorded_fields = ("next_x", "next_y", "u", "previous_u", "reference")
    maxima = {key: 0.0 for key in (*recorded_fields, "position_m", "velocity_m_s", "increment_N", "error_m")}
    tolerance = {"original": 0.0, "optimized": 0.0, "frozen_numpy": 1e-12}
    rows = {name: [] for name in ("recorded", *policies)}
    comparisons = {
        "original_vs_recorded": maxima.copy(),
        "optimized_vs_recorded": maxima.copy(),
        "optimized_vs_original": maxima.copy(),
        "frozen_numpy_vs_original": maxima.copy(),
        "frozen_numpy_vs_recorded": maxima.copy(),
    }
    with np.load(trajectory_file, allow_pickle=False) as history:
        trajectory_ids = history["trajectory_id"]
        for idx, case in enumerate(cases):
            if case["split"] != "test":
                continue
            chosen = trajectory_ids == idx
            if chosen.sum() != case["steps"]:
                raise ValueError("Missing original rows in " + case["name"])
            traces = {"recorded": {k: history[k][chosen] for k in recorded_fields}}
            for name, policy in policies.items():
                policy.reset()
                traces[name] = helpers["autonomous_trajectory"](policy, plant, physical, case)
            for name, trace in traces.items():
                trace["position_m"], trace["velocity_m_s"] = trace["next_x"].T
                trace["increment_N"] = trace["u"] - trace["previous_u"]
                trace["error_m"] = trace["next_y"] - trace["reference"]
                rows[name].append(
                    {"trajectory": case["name"], "steps": case["steps"], **metrics(trace, physical, limits)}
                )
            for pair, maximum in comparisons.items():
                left, right = pair.split("_vs_")
                for k in maximum:
                    a, b = traces[left][k], traces[right][k]
                    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError(f"Invalid {k} in {case['name']}")
                    maximum[k] = max(maximum[k], float(np.max(np.abs(a - b))))
    if any(name.startswith("control_harness") for name in sys.modules):
        raise RuntimeError("Replay imported product code outside the standalone ZIP")
    steps = sum(row["steps"] for row in rows["recorded"])
    if not steps or steps != len(trajectory_ids):
        raise ValueError("Incomplete replay")
    aggregate = {}
    fields = ("tracking_rmse_m", "force_rms_N", "increment_rms_N")
    for name, records in rows.items():
        aggregate[name] = {k: float(np.mean([record[k] for record in records])) for k in fields}
        aggregate[name]["violation_steps"] = sum(record["violation_steps"] for record in records)
    worst = {
        name: {k: max(abs(a[k] - b[k]) for a, b in zip(records, rows["recorded"], strict=True)) for k in fields}
        for name, records in rows.items()
        if name != "recorded"
    }
    if (
        any(max(v.values()) > tolerance[pair.split("_vs_")[0]] for pair, v in comparisons.items())
        or any(max(v.values()) > tolerance[name] for name, v in worst.items())
        or any(
            abs(r["tracking_rmse_m"] - release["verification"]["tracking_rmse"]) > 1e-12
            for r in aggregate.values()
        )
        or any(m["violation_steps"] for m in aggregate.values())
    ):
        raise ValueError(f"Closed-loop equivalence failed: {comparisons}, {aggregate}, {worst}")
    return {
        "artifact": release["artifact"],
        "model_pt_sha256": release["policy_sha256"],
        "identical_weight_tensors": len(states[0]),
        "identical_parameter_values": sum(v.numel() for v in states[0].values()),
        "old_zip_sha256": old_sha,
        "new_zip_sha256": digest(scratch / "optimized-policy.zip"),
        "runtime_sha256": {name: digest(root / "policy_runtime.py") for name, root in roots.items()},
        "plant_sha256": frozen["plant.py"],
        "original_trajectory_sha256": digest(trajectory_file),
        "isolated": True,
        "absolute_tolerance_by_policy": tolerance,
        "trajectories": len(rows["recorded"]),
        "steps": steps,
        "max_absolute_difference": comparisons,
        "maximum_per_trajectory_metric_difference": worst,
        "mean_of_per_trajectory_rms": aggregate,
        "per_trajectory": rows,
    }


def build(study, output):
    from control_harness.external_policy import load_external_policy
    from control_harness.policy_export import export_external_policy_state

    release = read(study / "summary.json")["release"]
    artifact = study / "workspace/artifacts" / release["artifact"]
    report = read(artifact / "report.json")
    if not report["final_acceptance"]["candidate_accepted"] or report["selected_version"] != "candidate":
        raise ValueError("An accepted, validation-selected candidate is required")
    path = artifact / "bundle"
    model = load_external_policy(path)
    products = ("bundle", "optimized-policy.zip", "report-replay.json")
    if output.is_relative_to(study) or any((output / name).exists() for name in products):
        raise ValueError("Choose a separate output directory without a prior package or replay result")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="runtime-upgrade-", dir=output) as tmp:
        scratch = Path(tmp)
        bundle = scratch / "bundle"
        export_external_policy_state(
            bundle,
            model.network.state_dict(),
            model.config,
            model.data_interface,
            model.scaler,
            model.action_constraints,
            model.physical_context,
            provenance=read(path / "policy.json")["provenance"],
        )
        # Only the runtime, documentation and their inventory may differ in this upgrade.
        for name, expected in read(path / "policy_manifest.json")["files"].items():
            if name not in {"policy_runtime.py", "README.md", "infer.py"} and digest(bundle / name) != expected:
                raise ValueError("Frozen deployment input changed: " + name)
        with ZipFile(scratch / "optimized-policy.zip", "x", compression=ZIP_DEFLATED) as package:
            for member in sorted(bundle.iterdir()):
                package.write(member, "bundle/" + member.name)
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                "--study",
                str(study),
                "--output",
                str(scratch),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        verification = json.loads(result.stdout)
        (scratch / "report-replay.json").write_text(
            json.dumps(verification, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name in products:
            (scratch / name).rename(output / name)
        print(
            f"{verification['trajectories']} trajectories, {verification['steps']} original plant steps: {output/'report-replay.json'}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        type=Path,
        required=True,
        help="Archived spring study with its original release, workspace and materials",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(isolated_replay(args.study.resolve(), args.output.resolve()), allow_nan=False))
    else:
        build(args.study.resolve(), args.output.resolve())
