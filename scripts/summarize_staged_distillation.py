"""Extract shareable physical metrics. No raw trajectories, source paths or dialogue are exported."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def measurements(arrays, selected):
    if not selected.any():
        return None
    u = arrays["u"][selected]
    du = u - arrays["previous_u"][selected]
    reference = arrays["reference"][selected]
    return {
        "rows": len(u),
        "tracking_pre_m": rms(arrays["plant_y"][selected] - reference),
        "tracking_post_m": rms(arrays["next_y"][selected] - reference),
        "action_rms_N": rms(u),
        "increment_rms_N": rms(du),
        "peak_force_N": float(np.max(np.abs(u))),
        "peak_increment_N": float(np.max(np.abs(du))),
        "peak_position_m": float(np.max(np.abs(arrays["next_x"][selected, 0]))),
        "peak_speed_m_s": float(np.max(np.abs(arrays["next_x"][selected, 1]))),
    }


def first_case(artifact, operations, collection, training):
    report = read(artifact("evaluation") / "report.json")
    original_names = [s["name"] for s in read(collection / "config.json")["scenarios"] if s["split"] != "train"]
    records = []
    for index, scene in enumerate(report["plan"]["trajectories"]):
        replacement = f"remaining_{index}"
        if replacement in operations:
            folder, local_id = artifact(replacement), 0
        else:
            folder, local_id = artifact("evaluation"), index
        native = read(folder / "report.json")
        roles = {}
        for role in ("expert", "imitation"):
            with np.load(folder / f"{role}-rollout.npz", allow_pickle=False) as arrays:
                roles[role] = measurements(arrays, arrays["trajectory_id"].ravel() == local_id)
        all_done = all(row and row["rows"] == scene["steps"] for row in roles.values())
        a, b = roles["expert"], roles["imitation"]
        gates = None
        if all_done:
            gates = {
                "tracking": b["tracking_pre_m"] <= 1.25 * a["tracking_pre_m"] + .005,
                "action": b["action_rms_N"] <= 1.30 * a["action_rms_N"],
                "increment": b["increment_rms_N"] <= 1.50 * a["increment_rms_N"],
                "bounds": (b["peak_force_N"] <= 4 + 1e-9 and b["peak_increment_N"] <= 1.8 + 1e-9
                           and b["peak_position_m"] <= 1 + 1e-9 and b["peak_speed_m_s"] <= 1.5 + 1e-9),
            }
        failure = native["closed_loop"]["imitation"]["report"].get("failure", {})
        records.append({"scene": original_names[index], "split": scene["split"], "steps": scene["steps"],
                        "complete": all_done, "separate_frozen_batch": replacement in operations,
                        **roles, "manual_gates": gates, "passed": bool(gates and all(gates.values())),
                        "failure": ({k: failure[k] for k in ("step_index", "observed_bound_violations") if k in failure}
                                    if failure.get("trajectory_id") == local_id else None)})
    matched = {}
    for split in ("validation", "test"):
        paired = [row for row in records if row["split"] == split and row["complete"]]
        matched[split] = {"matched_complete_trajectories": len(paired)}
        for role in ("expert", "imitation"):
            matched[split][role] = {
                key: float(np.mean([row[role][key] for row in paired])) if paired else None
                for key in ("tracking_pre_m", "tracking_post_m", "action_rms_N", "increment_rms_N")
            }
    return {
        "offline": {s: {v: row[v]["per_action"][0] for v in ("raw", "projected") if v in row}
                    for s, row in training["offline"].items()},
        "epochs": training["network"]["trained_epochs"], "best_epoch": training["network"]["best_epoch"],
        "optimizer_updates": training["network"]["optimizer_updates"], "batch_evaluation_status": report["status"],
        "matched_trajectory_means": matched, "scenarios": records,
    }


def second_case(artifact, training):
    candidate = read(artifact("optimize") / "report.json")
    result = read(artifact("evaluation") / "report.json")
    folder = artifact("evaluation")
    replay = candidate["replay"]
    splits = {}
    for split, roles in result["closed_loop"].items():
        splits[split] = {}
        for role, value in roles.items():
            quadratic = value["quadratic"]
            with np.load(folder / value["rollout_file"], allow_pickle=False) as arrays:
                counts = np.ones(len(arrays["trajectory_id"]), dtype=bool)
                measured = measurements(arrays, counts)
            splits[split][role] = {"primary_mean_trajectory_tracking_m": quadratic["tracking"]["tracking_rmse"],
                                   "completed": value["status"], "hard_checks": quadratic["checks"], **measured}
    return {
        "seed": {"epochs": training["trained_epochs"], "updates": training["optimizer_updates"],
                 "weights_sha256": training["training_seed"]["actor_weight_sha256"],
                 "validation_action": training["validation"]["projected"]["per_action"][0],
                 "release_eligible": training["training_seed"]["release_eligible"], "test_evaluations": training["test_evaluations"]},
        "optimization": {"epochs": candidate["trained_epochs"], "updates": candidate["optimizer_updates"],
                         "best_epoch": candidate["best_epoch"], "planned_budget": replay.get("planned_budget"),
                         "selected_weights_sha256": candidate["selected_weights_sha256"],
                         "actual": {k: replay[k] for k in ("student_episodes_collected", "student_control_steps", "original_plant_substeps",
                                                          "extra_mpc_calls", "drawn_starts", "rejected_starts")}},
        "splits": splits, "validation_gate": result["selection"]["tracking_comparison"],
        "release": result["final_acceptance"],
    }


def collection_equivalence(current, reference_run, case):
    """Verify the entire stored dataset without tolerances, sorting or dropped rows."""
    base = reference_run / case
    identifier = read(base / "operations.json")["collection"]["artifact_id"]
    reference = base / "workspace" / "artifacts" / identifier
    checked = {}
    with np.load(current / "expert.npz", allow_pickle=False) as new, np.load(reference / "expert.npz", allow_pickle=False) as old:
        if set(new.files) != set(old.files):
            raise ValueError("Collection fields changed")
        for key in sorted(new.files):
            a, b = new[key], old[key]
            if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                raise ValueError(f"Collection field differs: {key}")
            checked[key] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if read(current / "split.json") != read(reference / "split.json"):
        raise ValueError("Stored trajectory partitions differ")
    return {"fields_equal_elementwise": checked, "trajectory_splits_equal": True}


def summarize(path, case, compare_collection_with=None):
    case_dir = path / case
    operations = read(case_dir / "operations.json")

    def artifact(step):
        return case_dir / "workspace" / "artifacts" / operations[step]["artifact_id"]

    collection = artifact("collection")
    training = read(artifact("imitation") / "report.json")
    results = first_case(artifact, operations, collection, training) if case == "first" else second_case(artifact, training)
    split = read(collection / "split.json")
    collection_report = read(collection / "report.json")
    benchmark = read(artifact("evaluation") / "report.json")["controller_benchmark"]
    evidence = {}
    if compare_collection_with is not None:
        evidence["prior_collection_comparison"] = collection_equivalence(collection, compare_collection_with, case)
    return {"case": case, "confirmation_source": "test_fixture", "wall_seconds": read(case_dir / "wall-seconds.json"),
            "collection": {"samples": split["sample_counts"], "trajectories": {k: len(v) for k, v in split["groups"].items()},
                           "valid_expert_decisions": collection_report["expert"]["valid_policy_calls"],
                           "source_invocations": collection_report["expert"]["source_invocations_this_adapter"],
                           "plan_hash": collection_report["plan_hash"], "control_period_s": collection_report["control_period"],
                           "feasibility_probe": collection_report["feasibility_probe"],
                           "steady_target_check": collection_report["steady_target_check"]},
            "controller_call_us": {k: {m: benchmark[k][m] * 1e6 for m in ("median", "p95")}
                                   for k in ("expert", "imitation", "candidate") if k in benchmark}, **results, **evidence}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Replay output (test-output directory)")
    parser.add_argument("--case", required=True, choices=("first", "second"))
    parser.add_argument("--compare-collection-with", type=Path, help="Previous test-output; fail if any stored field or split differs")
    args = parser.parse_args()
    print(json.dumps(summarize(args.output, args.case, args.compare_collection_with), ensure_ascii=True, allow_nan=False, indent=2))
