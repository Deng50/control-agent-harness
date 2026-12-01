"""Replay two frozen session cases with numerical test-fixture authority in a fresh workspace."""
import argparse
import json
import sys
import time
from pathlib import Path


CASES = {
    "first": ("test_11_28_02", "plant_model-8c65eefa8eb3", "external_expert-0d0d0ebcae23"),
    "second": ("test_11_29_01", "plant_model-b2e88473b169", "external_expert-f3c199f05798"),
}
HISTORY = {
    "dataset": "external_expert_dataset-648e133294e5",
    "imitation": "external_imitation_policy-ea7cfc91fab0",
    "model": "nominal_model-86cea807fcb8",
    "validation": "differentiable_validation-89dfd9e8d7ae",
    "candidate": "external_pgac_candidate-14ce14187a7f",
    "evaluation": "external_optimized_policy-4991fbd6ff97",
}


def read(path):
    return json.loads(path.read_bytes())


def replay(args):
    sys.path[:0] = [str(args.code_root / "src"), str(args.code_root / "scripts")]
    from bench_online_pgac import Run
    from control_harness.artifacts import atomic_json
    import torch
    from threadpoolctl import threadpool_limits

    args.output = args.output.resolve()
    args.archives = args.archives.resolve()
    if "test-output" not in args.output.parts:
        raise ValueError("Select a new test-output directory for test-fixture authorization")
    case, plant, expert = CASES[args.case]
    source = args.archives / case
    root = args.output / args.case
    if root != root.resolve() or args.archives in root.parents or root == args.archives:
        raise ValueError("The original session workspace must be read-only")
    if args.case == "first" and (args.until == "optimize" or args.historical_seed_budget):
        raise ValueError("The first case contains only standalone imitation")
    archived = source / "artifacts"
    # Never turn an existing user workspace into a fixture, including one located
    # under test-output. Resume only a root created for this exact experiment.
    owner = root / "staged-distillation-run.json"
    identity = {"schema": 1, "purpose": "staged-distillation-test-fixture", "case": args.case,
                "historical_seed_budget": args.historical_seed_budget, "workspace": str(root / "workspace"),
                "plant": plant, "expert": expert}
    if root.exists():
        if not owner.is_file() or read(owner) != identity or (root / "workspace").resolve() != root / "workspace":
            raise ValueError("Select a fresh output directory or resume the identical marked numerical replay")
    else:
        root.mkdir(parents=True, exist_ok=False)
        atomic_json(owner, identity)
    # The fixture runner normally prepares synthetic material, so supply the frozen archive instead.
    runner = Run(args.output, args.case, material_builder=lambda _root, _case: source)
    output = runner.workspace
    for artifact in (plant, expert):
        output.import_artifact(archived / artifact, expected_artifact_id=artifact)
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    timing_path = root / "wall-seconds.json"
    timing = read(timing_path) if timing_path.exists() else {}

    def stage(key, op, inputs, cfg):
        published = key in runner.ids
        begin = time.perf_counter()
        result = runner.stage(key, op, inputs, cfg)
        sources = read(runner.artifact(key) / "report.json")["confirmation_sources"]
        if not sources or any(row["confirmation_source"] != "test_fixture" for row in sources):
            raise ValueError(f"Expected isolated numerical fixture confirmation for {op}")
        if not published:
            timing[key] = time.perf_counter() - begin
            atomic_json(timing_path, timing)
        return result

    def config(key):
        cfg = read(archived / HISTORY[key] / "config.json")
        cfg.pop("plan_refs", None)
        return cfg

    collect = read(source / "collect_config.json") if args.case == "first" else config("dataset")
    ds = stage("collection", "collect_external_expert", {"plant": plant, "expert": expert}, collect)
    if args.until == "collect":
        return
    if args.case == "first":
        train = {"action_metric_scale": "train_std", "max_test_action_nrmse": 0.15, "network": {
            "input_dim": 5, "output_dim": 1, "hidden_dims": [48, 32], "activation": "tanh",
            "learning_rate": 0.003, "epochs": 400, "patience": 50, "batch_size": 64, "seed": 145}}
    else:
        train = {**config("imitation"), "purpose": "pgac_seed"}
        if not args.historical_seed_budget:
            train["network"].pop("epochs", None)
            train["network"].pop("patience", None)
    policy = stage("imitation", "train_external_imitation", {"dataset": ds}, train)
    if args.until == "imitation":
        return
    if args.case == "first":
        from control_harness.external_policy_evaluation import prepare_external_imitation_evaluation
        proposal = prepare_external_imitation_evaluation(output, policy, {
            "benchmark": {"threads": 1, "batch_size": 1, "warmup": 50, "repeats": 200}})
        if proposal["status"] != "proposal":
            raise ValueError(f"Bound holdouts unavailable: {proposal.get('reason')}")
        evaluation = proposal["config_suggestions"]
        stage("evaluation", "evaluate_external_imitation", {"policy": policy}, evaluation)
        # The primary batch preserves fail-fast semantics. Complete any unstarted
        # holdouts independently using the identical frozen actor and conditions.
        report = read(runner.artifact("evaluation") / "report.json")
        started = {row["trajectory_id"] for row in report["closed_loop"]["imitation"]["report"]["trajectories"]}
        for index, scenario in enumerate(evaluation["scenarios"]):
            if index not in started:
                stage(f"remaining_{index}", "evaluate_external_imitation", {"policy": policy},
                      {**evaluation, "scenarios": [scenario]})
    else:
        validation = runner.workspace.import_artifact(archived / HISTORY["validation"],
                                                       expected_artifact_id=HISTORY["validation"])
        opt = config("candidate")
        opt["epochs"] = 80
        if not args.historical_seed_budget:
            opt["replay"]["max_student_steps"] = 8000
        if opt["replay"]["updates_per_epoch"] != 6:
            raise ValueError("The frozen 80 x 6 PGAC budget differs from the archived configuration")
        candidate = stage("optimize", "optimize_external_policy",
                          {"policy": policy, "model": HISTORY["model"], "validation": validation}, opt)
        if args.until != "optimize":
            stage("evaluation", "evaluate_external_pgac", {"candidate": candidate}, config("evaluation"))
    print("Numerical regression finished", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", required=True, type=Path, help="Original workspaces parent (read-only)")
    parser.add_argument("--output", required=True, type=Path, help="New test-output directory")
    parser.add_argument("--case", required=True, choices=tuple(CASES))
    parser.add_argument("--historical-seed-budget", action="store_true", help="Use the archived second-case IL budget in a separate output directory")
    parser.add_argument("--until", choices=("collect", "imitation", "optimize", "evaluate"), default="evaluate")
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    replay(parser.parse_args())
