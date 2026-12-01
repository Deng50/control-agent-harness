"""Reproduce the two archived spring Actor restarts on frozen, disjoint conditions."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from bench_online_pgac import Run
from bench_pgac_cases import ROOT, freeze, read
from bench_pgac_verify import autonomous_trajectory, load_module
from control_harness.artifacts import Workspace, atomic_json, file_hash
from control_harness.case_plans import FIXTURE_KIND
from control_harness.operations import run_operation
from control_harness.pgac_scenarios import ensure_new_physical_conditions


ARCHIVE = ROOT / "test-output/four-turn-spring-20261129-a/workspace"
DEFAULT_OUTPUT = ROOT / "test-output/spring-seed-release-20261129"
POLICIES = {
    "round1": "external_imitation_policy-875dfffe3240",
    "round2": "external_imitation_policy-907c34fb3324",
}
PLANT = "plant_model-ec0c4f5913f9"
EXPERT = "external_expert-d3efd6568a30"
FAMILIES = ("positive_step", "negative_step", "cross_zero", "midcourse", "displaced", "slew_takeover")
SEEDS = {"student_train": 15032071, "validation": 25032073, "test": 35032089}
PROTOCOL = dict(
    primary="equal-weight per-trajectory displacement tracking RMSE in m",
    min_mean_improvement=0.01,
    max_single_trajectory_regression=0.05,
    max_action_rms_increase=0.15,
    max_increment_rms_increase=0.25,
    max_candidate_rmse_over_mpc=1.05,
    hard_violation_steps=0,
    require_update=True,
    max_median_call_seconds=0.2,
    selection="Before either blind evaluation choose the candidate passing original validation with "
    "lowest original validation mean RMSE. Ties in round1/round2 order. On blind failure do not "
    "substitute the other arm. A rejected starting policy is never eligible for delivery.",
    timing="batch one, one PyTorch thread; inference latency measures controller call only",
    seeds=SEEDS,
    train_replicates=2,
    validation_replicates=2,
    test_replicates=4,
    epoch_zero="Measure the unchanged historical weights on original validation before updates; "
    "reserve original blind evaluation of all frozen controllers until after checkpoint and arm selection.",
)


def conditions(split, repetitions):
    rng = np.random.default_rng(SEEDS[split])
    rows = []
    for r in range(repetitions):
        for j, family in enumerate(FAMILIES):
            s = -1 if family == "negative_step" else 1 if family == "positive_step" else (-1) ** r
            level = s * rng.uniform(0.28, 0.60)
            x = rng.uniform([-0.14, -0.15], [0.14, 0.15]).tolist()
            previous = rng.uniform(-0.4, 0.4)
            if family == "midcourse":
                x = [-s * rng.uniform(0.17, 0.31), s * rng.uniform(0.40, 0.65)]
            if family == "displaced":
                x = [s * rng.uniform(0.58, 0.77), -s * rng.uniform(0.15, 0.36)]
                level = -s * rng.uniform(0.12, 0.35)
            if family == "slew_takeover":
                previous = -s * rng.uniform(2.2, 3.15)
            ref = np.full((44, 1), level)
            d = np.full((44, 1), rng.uniform(-0.115, 0.115))
            if family == "cross_zero":
                ref[rng.integers(14, 26) :] = -s * rng.uniform(0.29, 0.55)
            d[rng.integers(19, 32) :] *= -rng.uniform(0.45, 0.92)
            row = dict(
                name=f"new-{split}-{family}-{r}",
                family=family,
                steps=44,
                initial_state=x,
                reference=ref[0].tolist(),
                initial_previous_action=[previous],
                disturbance=d[0].tolist(),
                reference_sequence=ref.tolist(),
                disturbance_sequence=d.tolist(),
                observation_noise_std=[0.001, 0.003] if r % 2 else [0.0, 0.0],
                noise_seed=SEEDS[split] + 100 * j + r,
            )
            if split != "student_train":
                row["split"] = split
            rows.append(row)
    return rows


class Study(Run):
    def __init__(self, output):
        self.case = "spring"
        self.root = output
        self.materials = output / "materials"
        self.log = output / "operations.json"
        self.ids = read(self.log) if self.log.exists() else {}
        destination = output / "workspace"
        if not (destination / "manifest.json").exists():
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copytree(ARCHIVE / "artifacts", destination / "artifacts", dirs_exist_ok=True)
            shutil.copyfile(ARCHIVE / "manifest.json", destination / "manifest.json")
        self.workspace = Workspace(destination)
        freeze(
            destination / ".case-plans/test-fixture.json",
            {"kind": FIXTURE_KIND, "workspace": str(destination), "confirmation_source": "test_fixture"},
        )

    def prepare(self):
        materials = self.materials
        materials.mkdir(parents=True, exist_ok=True)
        artifacts = self.workspace.path / "artifacts"
        plant_spec = read(artifacts / PLANT / "plant.json")["adapter_spec"]
        expert_spec = read(artifacts / EXPERT / "expert.json")["adapter_spec"]
        for name, spec in [("plant", plant_spec), ("expert", expert_spec)]:
            freeze(materials / f"{name}-adapter.json", spec)
            record = read(artifacts / (PLANT if name == "plant" else EXPERT) / f"{name}.json")
            source = artifacts / record["material"] / spec["source_file"]
            local = materials / source.name
            if not local.exists():
                shutil.copyfile(source, local)
            assert file_hash(local) == file_hash(source)
        known = []
        hashes = {}
        for arm, policy in POLICIES.items():
            p, m = self.workspace.resolve(policy, allow_rejected=True)
            rep = read(p / "report.json")
            assert m["validation"]["status"] == "rejected" and rep["acceptance_failures"] == [
                "max_test_action_nrmse"
            ]
            hashes[arm] = dict(policy=policy, weight_sha256=file_hash(p / "bundle/model.pt"))
            known.extend(
                read(artifacts / rep["external_expert_dataset"] / "collection-plan.json")["trajectories"]
            )
        train, val, test = [
            conditions(split, PROTOCOL[key])
            for split, key in (
                ("student_train", "train_replicates"),
                ("validation", "validation_replicates"),
                ("test", "test_replicates"),
            )
        ]
        ensure_new_physical_conditions(
            known,
            [
                dict(x, x0=x["initial_state"], initial_action=x["initial_previous_action"])
                for x in train + val + test
            ],
        )
        freeze(materials / "protocol.json", dict(PROTOCOL, historical_sources=hashes))
        physical = load_module(materials / "plant.py", "spring_source")
        freeze(
            materials / "model.json",
            dict(
                representation="discrete_polynomial",
                interface=plant_spec["interface"],
                A=physical.A.tolist(),
                B=physical.B.tolist(),
                E=physical.E.tolist(),
                C=physical.OUTPUT.tolist(),
            ),
        )
        # Reuse the published engineering settings, but never reuse any historical training or review trajectory.
        templates = ROOT / "test-output/pgac-tracking-v1/spring/materials"
        settings = read(templates / "h24.json")
        e = settings["original_evaluation"]
        e["scenarios"] = val + test
        e["evaluation"]["tracking_output"] = "p"
        e["evaluation"].update(
            min_relative_improvement=PROTOCOL["min_mean_improvement"],
            max_worst_case_relative_regression=PROTOCOL["max_single_trajectory_regression"],
            max_action_rms_relative_increase=PROTOCOL["max_action_rms_increase"],
            max_increment_rms_relative_increase=PROTOCOL["max_increment_rms_increase"],
        )
        e["benchmark"]["warmup"] = 8
        e["benchmark"]["repeats"] = 64
        freeze(materials / "evaluation.json", e)
        freeze(
            materials / "training.json",
            {
                **settings,
                "seed": 283725,
                "replay": dict(
                    mode="online",
                    scenarios=train,
                    updates_per_epoch=12,
                    capacity_steps=2200,
                    refresh_every=4,
                    student_fraction=0.5,
                ),
            },
        )
        freeze(
            self.root / "pretraining.json", {p.name: file_hash(p) for p in materials.iterdir() if p.is_file()}
        )
        self.stage(
            "model",
            "register_model",
            {"model_path": str(materials / "model.json")},
            {
                "source": {
                    "kind": "reconstructed_equations",
                    "description": "Exact ZOH matrices from the uploaded spring source",
                }
            },
        )
        self.stage(
            "sample", "sample_model", {"model": PLANT}, {"sampling": read(templates / "sampling.json")}
        )
        with np.load(self.artifact("sample") / "transitions.npz") as a:
            split = read(self.artifact("sample") / "split.json")
            row = int(np.flatnonzero(np.isin(a["trajectory_id"], split["validation"]))[3])
        self.stage(
            "qualification",
            "validate_differentiable_model",
            dict(evaluation_model=PLANT, model=self.id("model"), dataset=self.id("sample")),
            dict(mode="exact_rewrite", steps=50, probes=[dict(row=row, kind="smooth")]),
        )

    def measure(self, policy_dir, split):
        runtime = load_module(policy_dir / "policy_runtime.py", "standalone").load_external_policy(policy_dir)
        plant = load_module(self.materials / "plant.py", "spring_source")
        interface = self.config("plant-adapter")
        rows = []
        for sc in self.config("evaluation")["scenarios"]:
            if sc["split"] != split:
                continue
            trace = autonomous_trajectory(runtime, plant, interface, sc)
            rows.append(metrics(sc, trace["next_x"], trace["u"], trace["previous_u"]))
        return summarize(rows)

    def expert_measure(self, split):
        plant = load_module(self.materials / "plant.py", "spring_source")
        expert = load_module(self.materials / "mpc.py", "mpc_source")
        rows = []
        for sc in self.config("evaluation")["scenarios"]:
            if sc["split"] != split:
                continue
            x = np.array(sc["initial_state"])
            u = np.array(sc["initial_previous_action"])
            noise = (
                np.random.default_rng(sc["noise_seed"]).normal(size=(sc["steps"], 2))
                * sc["observation_noise_std"]
            )
            states, actions, previous = [], [], []
            memory = {}
            for ref, d, n in zip(sc["reference_sequence"], sc["disturbance_sequence"], noise, strict=True):
                previous.append(u)
                u, memory, status = expert.control(x + n, ref, d, u, memory, {})
                assert status == "ok"
                x = plant.step(x, u, d, 0.2, {})
                states.append(x)
                actions.append(u)
            rows.append(metrics(sc, np.array(states), np.array(actions), np.array(previous)))
        return summarize(rows)

    def pre_update(self):
        zero = {"mpc": self.expert_measure("validation")}
        for arm, policy in POLICIES.items():
            p = self.workspace.path / "artifacts" / policy
            zero[arm] = self.measure(p / "bundle", "validation")
            zero[arm]["sha256"] = file_hash(p / "bundle/model.pt")
        freeze(self.root / "epoch-zero-validation.json", zero)

    def train_one(self, arm):
        archived = POLICIES[arm]
        policy_root = self.workspace.path / "artifacts" / archived
        dataset = read(policy_root / "report.json")["external_expert_dataset"]
        seed = self.stage(
            arm + "-seed",
            "prepare_pgac_seed",
            {"dataset": dataset},
            dict(initialization="imitation", source_policy=archived),
        )
        seed_root = self.artifact(arm + "-seed")
        original = read(self.root / "epoch-zero-validation.json")[arm]
        assert file_hash(seed_root / "bundle/model.pt") == original["sha256"]
        replicated = self.measure(seed_root / "bundle", "validation")
        assert replicated == {key: value for key, value in original.items() if key != "sha256"}
        freeze(
            self.root / (arm + "-initial-parity.json"),
            dict(
                original=archived,
                seed=seed,
                weight_sha256=original["sha256"],
                identical_validation_trajectories=len(replicated["conditions"]),
                identical_closed_loop_metrics=True,
            ),
        )
        config = self.config("training")
        config["original_evaluation"] = self.release_evaluation()
        self.stage(
            arm + "-candidate",
            "optimize_external_policy",
            dict(policy=seed, model=self.id("model"), validation=self.id("qualification")),
            config,
        )

    def release_evaluation(self):
        # Send the already frozen relative-to-MPC requirement through the product API.
        evaluation = self.config("evaluation")
        evaluation["evaluation"]["max_tracking_rmse_expert_ratio"] = self.config("protocol")[
            "max_candidate_rmse_over_mpc"
        ]
        return evaluation

    def verify_protocol(self):
        for name, expected in read(self.root / "pretraining.json").items():
            if file_hash(self.materials / name) != expected:
                raise ValueError(f"Frozen experiment input changed: {name}")
        for arm, record in self.config("protocol")["historical_sources"].items():
            for root in (ARCHIVE, self.workspace.path):
                source = root / "artifacts" / POLICIES[arm]
                metadata = read(source / "artifact.json")
                if (
                    metadata["validation"]["status"] != "rejected"
                    or file_hash(source / "bundle/model.pt") != record["weight_sha256"]
                ):
                    raise ValueError(f"Archived imitation source changed: {arm}")

    def choose(self):
        zero = read(self.root / "epoch-zero-validation.json")
        gates = self.config("protocol")
        summary = {}
        for arm in POLICIES:
            p = self.artifact(arm + "-candidate")
            r = read(p / "report.json")
            candidate = self.measure(p / "bundle", "validation")
            baseline = zero[arm]
            ratios = {k: candidate[k] / baseline[k] for k in ("rmse", "action_rms", "increment_rms")}
            worst = max(
                a["rmse"] / b["rmse"]
                for a, b in zip(candidate["conditions"], baseline["conditions"], strict=True)
            )
            ok = (
                ratios["rmse"] <= 1 - gates["min_mean_improvement"]
                and ratios["action_rms"] <= 1 + gates["max_action_rms_increase"]
                and ratios["increment_rms"] <= 1 + gates["max_increment_rms_increase"]
                and worst <= 1 + gates["max_single_trajectory_regression"]
                and candidate["violation_steps"] <= gates["hard_violation_steps"]
                and (r["best_epoch"] > 0 or not gates["require_update"])
                and candidate["rmse"] <= zero["mpc"]["rmse"] * gates["max_candidate_rmse_over_mpc"]
            )
            summary[arm] = dict(
                candidate=self.id(arm + "-candidate"),
                epoch=r["best_epoch"],
                feasible=ok,
                validation=candidate,
                sha256=file_hash(p / "bundle/model.pt"),
            )
        winners = [a for a in POLICIES if summary[a]["feasible"]]
        winner = min(winners, key=lambda a: summary[a]["validation"]["rmse"]) if winners else None
        freeze(self.root / "preblind-selection.json", dict(winner=winner, arms=summary))

    def blind(self, arm):
        lock = read(self.root / "preblind-selection.json")
        c = self.artifact(arm + "-candidate")
        assert file_hash(c / "bundle/model.pt") == lock["arms"][arm]["sha256"]
        self.evaluation_run(arm).stage(
            arm + "-eval", "evaluate_external_pgac", dict(candidate=c.name), self.release_evaluation()
        )

    def evaluation_run(self, arm):
        """An exploratory arm's independent evaluation cannot activate a production fallback."""
        if read(self.root / "preblind-selection.json")["winner"] == arm:
            return self
        study_dir = self.root / ("comparison-" + arm)
        destination = study_dir / "workspace"
        if not (destination / "manifest.json").exists():
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.workspace.path / "artifacts", destination / "artifacts", dirs_exist_ok=True)
            shutil.copyfile(self.workspace.path / "manifest.json", destination / "manifest.json")
        run = Run.__new__(Run)
        run.root, run.case, run.materials = study_dir, self.case, self.materials
        run.workspace = Workspace(destination)
        run.log = study_dir / "comparison-operations.json"
        run.ids = read(run.log) if run.log.exists() else {}
        freeze(
            destination / ".case-plans/test-fixture.json",
            {"kind": FIXTURE_KIND, "workspace": str(destination), "confirmation_source": "test_fixture"},
        )
        return run


def metrics(sc, x, u, prev):
    y = x[:, :1]
    d = u - prev
    violation = np.maximum.reduce(
        [
            np.maximum(np.abs(x[:, 0]) - 1, 0),
            np.maximum(np.abs(x[:, 1]) - 1.5, 0),
            np.maximum(np.abs(u[:, 0]) - 4, 0),
            np.maximum(np.abs(d[:, 0]) - 1.8, 0),
        ]
    )
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    return dict(
        name=sc["name"],
        family=sc["family"],
        seed=sc["noise_seed"],
        rmse=rms(y - sc["reference_sequence"]),
        action_rms=rms(u),
        increment_rms=rms(d),
        violation_steps=int((violation > 1.0e-6).sum()),
        max_excess=float(violation.max()),
    )


def summarize(rows):
    return dict(
        **{k: float(np.mean([r[k] for r in rows])) for k in ("rmse", "action_rms", "increment_rms")},
        violation_steps=sum(r["violation_steps"] for r in rows),
        max_excess=max(r["max_excess"] for r in rows),
        conditions=rows,
    )


def report(study):
    import csv
    from matplotlib import use

    use("Agg")
    import matplotlib.pyplot as plt

    conditions = study.config("evaluation")["scenarios"]
    gates = study.config("protocol")
    lock = read(study.root / "preblind-selection.json")
    study_result = {
        "locked_arm": lock["winner"],
        "pretraining_manifest_sha256": file_hash(study.root / "pretraining.json"),
        "selection_sha256": file_hash(study.root / "preblind-selection.json"),
        "arms": {},
        "release": None,
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True, layout="constrained")
    plotted = ("positive_step", "cross_zero", "slew_takeover")
    line_names = {
        "positive_step": "Positive step",
        "cross_zero": "Setpoint reversal",
        "slew_takeover": "Nonzero-force takeover (round 1 gate failure)",
    }
    rows = []
    for arm in POLICIES:
        scope = study.evaluation_run(arm)
        artifact = scope.artifact(arm + "-eval")
        candidate = study.artifact(arm + "-candidate")
        product = read(artifact / "report.json")
        training = read(candidate / "report.json")
        decision = product["final_acceptance"]
        rec = {
            "candidate": candidate.name,
            "evaluation": artifact.name,
            "best_epoch": training["best_epoch"],
            "epochs": training["trained_epochs"],
            "updates": training["optimizer_updates"],
            "extra_mpc_calls": training["replay"]["extra_mpc_calls"],
            "student_steps": training["replay"]["student_control_steps"],
            "zero_hash": training["initial_weights_sha256"],
            "candidate_hash": training["selected_weights_sha256"],
            "product_decision": decision,
            "test": {},
        }
        rec["replay_window_audit"] = {
            k: sum(event[k] for event in training["log"])
            for k in ("replay_domain_draws", "replay_domain_rejected")
        }
        rec["original_epoch_zero_rmse"] = read(candidate / "epoch-zero-original.json")["score"]["tracking"][
            "tracking_rmse"
        ]
        rec["source_parity"] = read(study.root / (arm + "-initial-parity.json"))
        rec["source_status"] = "rejected"
        rec["source_quality_report"] = str(study.workspace.path / "artifacts" / POLICIES[arm] / "report.json")
        rec["evaluation_report"] = str(artifact / "report.json")
        rec["selected_action_delta_max"] = next(
            (
                entry["post_update_action_delta_max"]
                for entry in training["log"]
                if entry["epoch"] == rec["best_epoch"]
            ),
            0.0,
        )
        rec["per_family"] = product["engineering_objective"]["candidate_vs_imitation"]["test"]["by_family"]
        for name in ("expert", "imitation", "candidate"):
            per = []
            with np.load(artifact / f"test-{name}-rollout.npz") as data:
                for idx, sc in enumerate(conditions):
                    if sc["split"] != "test":
                        continue
                    mask = data["trajectory_id"] == idx
                    assert mask.sum() == sc["steps"]
                    x, u, prev = (data[key][mask] for key in ("next_x", "u", "previous_u"))
                    row = metrics(sc, x, u, prev)
                    for key, values, lim in [
                        ("p", x[:, 0], 1.0),
                        ("v", x[:, 1], 1.5),
                        ("force", u[:, 0], 4.0),
                        ("delta_force", (u - prev)[:, 0], 1.8),
                    ]:
                        excess = np.maximum(np.abs(values) - lim, 0.0)
                        row[key + "_violation_count"] = int((excess > 1e-6).sum())
                        row[key + "_peak_excess"] = float(excess.max())
                        row[key + "_peak_abs"] = float(np.abs(values).max())
                    row["quadratic_J"] = product["closed_loop"]["test"][name]["quadratic"]["per_scenario"][
                        len(per)
                    ]["score"]
                    rows.append(dict(arm=arm, controller=name, **row))
                    per.append(row)
                    if (
                        sc["family"] not in plotted
                        or not sc["name"].endswith("-0")
                        or (name == "expert" and arm == "round2")
                    ):
                        continue
                    col = plotted.index(sc["family"])
                    t = np.arange(sc["steps"]) * 0.2
                    label = (
                        "MPC"
                        if name == "expert"
                        else arm + " " + ("epoch 0" if name == "imitation" else "PGAC")
                    )
                    axes[0, col].plot(t + 0.2, x[:, 0], label=label)
                    axes[1, col].step(t, u[:, 0], where="post")
                    if label == "MPC":
                        axes[0, col].step(
                            t + 0.2,
                            data["reference"][mask, 0],
                            where="post",
                            color="black",
                            ls=":",
                            label="reference",
                        )
                        axes[0, col].set_title(line_names[sc["family"]])
            summary = summarize(per)
            summary["median_us"] = product["controller_benchmark"][name]["median"] * 1e6
            assert (
                abs(
                    summary["rmse"]
                    - product["closed_loop"]["test"][name]["quadratic"]["tracking"]["tracking_rmse"]
                )
                < 1e-10
            )
            rec["test"][name] = summary
        baseline = rec["test"]["imitation"]
        improved = rec["test"]["candidate"]
        rec["reduced_rmse_trajectories"] = sum(
            n["rmse"] < o["rmse"] for n, o in zip(improved["conditions"], baseline["conditions"], strict=True)
        )
        paired = list(zip(improved["conditions"], baseline["conditions"], strict=True))
        worst, prior = max(paired, key=lambda pair: pair[0]["rmse"] / pair[1]["rmse"])
        rec["worst_rmse_change"] = {
            "name": worst["name"],
            "before": prior["rmse"],
            "after": worst["rmse"],
            "percent": 100 * (worst["rmse"] / prior["rmse"] - 1),
        }
        rec["paired_change_percent"] = {
            k: 100 * (improved[k] / baseline[k] - 1) for k in ("rmse", "action_rms", "increment_rms")
        }
        rec["extra_testing_gates"] = dict(
            mpc_tracking=improved["rmse"]
            <= gates["max_candidate_rmse_over_mpc"] * rec["test"]["expert"]["rmse"],
            control_deadline=improved["median_us"] * 1e-6 < gates["max_median_call_seconds"],
        )
        # Verify frozen research weights even when a failed release gate forbids a delivery archive.
        verifier = ROOT / "scripts/bench_pgac_verify.py"
        rec["independent_candidate_replay"] = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(verifier),
                    str(artifact),
                    str(study.materials),
                    "candidate",
                    "--research-candidate",
                    str(candidate),
                ],
                encoding="utf8",
            )
        )
        if (
            arm == lock["winner"]
            and all(rec["extra_testing_gates"].values())
            and decision["candidate_accepted"]
            and decision["approved"]
        ):
            bundle = run_operation(
                dict(
                    operation="prepare_bundle_archive",
                    workspace=str(scope.workspace.path),
                    inputs={"artifact_id": artifact.name},
                    config={},
                )
            )
            command = [
                sys.executable,
                "-I",
                "-B",
                str(ROOT / "scripts/bench_pgac_verify.py"),
                str(artifact),
                str(study.materials),
                "candidate",
                bundle["host_path"],
            ]
            verification = json.loads(subprocess.check_output(command, encoding="utf8"))
            study_result["release"] = dict(
                arm=arm,
                artifact=artifact.name,
                policy_sha256=file_hash(artifact / "bundle/model.pt"),
                archive=bundle["host_path"],
                verification=verification,
            )
        study_result["arms"][arm] = rec
    axes[0, 0].set_ylabel("Position (m)")
    axes[1, 0].set_ylabel("Force (N)")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(study.root / "paired-curves.png", dpi=150)
    plt.close(fig)
    with (study.root / "per-trajectory.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(study.root / "summary.json", study_result)
    text = [
        "# 两份旧弹簧权重的在线 PGAC 复验",
        "",
        "冻结的两份源策略包保持原拒绝状态。独立工作区从其权重创建训练起点，两组分别使用同一份已验证的原对象可微改写和 24 步预测。",
        "下表是同一批 24 条独立测试轨迹的原对象结果。跟踪和力均按轨迹分别计算 RMS 再等权平均，耗时是单线程 batch 1 控制器调用的中位数。专家在两个评估作业分别计时。",
        "",
        "| 起点 | 控制器 | 位移 RMSE (m) | 力 RMS (N) | 增量 RMS (N) | 越界步数 | 单步中位 (µs) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"expert": "MPC", "imitation": "第 0 轮", "candidate": "PGAC"}
    for arm, r in study_result["arms"].items():
        for name, m in r["test"].items():
            text.append(
                f"| {arm} | {labels[name]} | {m['rmse']:.6f} | {m['action_rms']:.6f} | {m['increment_rms']:.6f} | {m['violation_steps']} | {m['median_us']:.2f} |"
            )
    rel = study_result["release"]
    text += ["", "## 选优与交付", ""]
    text += [
        f"预设条件为平均位移 RMSE 至少改善 {gates['min_mean_improvement']:.0%}，单条退化至多 {gates['max_single_trajectory_regression']:.0%}，"
        f"平均控制力 RMS 和增量 RMS 分别最多增加 {gates['max_action_rms_increase']:.0%} 和 {gates['max_increment_rms_increase']:.0%}，"
        f"越界至多 {gates['hard_violation_steps']} 步，平均 RMSE 至多为 MPC 的 {gates['max_candidate_rmse_over_mpc']} 倍，"
        f"控制器调用中位数低于 {gates['max_median_call_seconds']} s。先从验证集选择一个交付候选，再仅用盲测决定是否接受该候选。",
        "",
    ]
    for arm, r in study_result["arms"].items():
        p = r["paired_change_percent"]
        text.append(
            f"- {arm} 选择第 {r['best_epoch']} 轮。测试 RMSE 相对起点变化 {p['rmse']:+.2f}%，控制力 RMS {p['action_rms']:+.2f}%，每拍增量 RMS {p['increment_rms']:+.2f}%。{r['reduced_rmse_trajectories']}/24 条跟踪改善。正式操作结果为 {r['product_decision']['reason']}。"
        )
        audit = r["replay_window_audit"]
        w = r["worst_rmse_change"]
        text.append(
            f"  最差配对为 `{w['name']}`，RMSE {w['before']:.6f} → {w['after']:.6f} m（{w['percent']:+.2f}%）。"
        )
        text.append(
            f"  第 0 轮原对象验证 RMSE {r['original_epoch_zero_rmse']:.6f} m。原对象在线采样 {r['student_steps']} 步，新增训练 MPC 求解 {r['extra_mpc_calls']} 次，Adam 更新 {r['updates']} 次。{audit['replay_domain_draws']} 次片段抽样中有 {audit['replay_domain_rejected']} 次反事实预测触及模型适用域外，剔除后补抽。"
        )
        parity = r["source_parity"]
        text.append(
            f"  模仿起点 `{parity['original']}`（rejected），权重 SHA-256 `{parity['weight_sha256']}`。训练种子 `{parity['seed']}`，候选 `{r['candidate']}`，原对象评价 `{r['evaluation']}`。"
        )
    text += [
        "",
        "| 工况族（每族 4 条） | round1 起点 → PGAC 位移 RMSE (m) | round2 起点 → PGAC 位移 RMSE (m) |",
        "|---|---:|---:|",
    ]
    for family, label in zip(FAMILIES, ("正阶跃", "负阶跃", "跨零反转", "非零速度接管", "大初始位移", "非零力接管"), strict=True):
        pairs = [r["per_family"][family]["tracking_rmse"] for r in study_result["arms"].values()]
        cells = [f"{p['imitation']:.5f} → {p['candidate']:.5f}" for p in pairs]
        text.append("| " + " | ".join([label, *cells]) + " |")
    text += [
        "",
        "两套训练候选均由独立 Python 进程载入已保存权重，分别复算了 24 条原对象盲测轨迹。逐时刻状态、控制力和指标的最大复算差见 `summary.json` 的 `independent_candidate_replay`。",
    ]
    if rel:
        verified = rel["verification"]
        speed = study_result["arms"][rel["arm"]]["test"]
        time_ratio = speed["candidate"]["median_us"] / speed["expert"]["median_us"]
        package = Path(rel["archive"]).relative_to(study.root).as_posix()
        text += [
            "",
            f"开盲前选择 {lock['winner']}，独立测试通过，交付 `{rel['artifact']}`。在隔离进程从 [下载包]({package}) 重放 {verified['n_cases']} 条原对象轨迹，控制力和状态的最大绝对差为 {verified['max_action_or_state_delta']:.2g}，闭环 J 的复算差为 {verified['J_delta']:.2g}。",
        ]
        text += [f"在本机的完整 Python 控制器调用中，交付网络用时为该小型 MPC 的 {time_ratio:.2f} 倍。它满足控制周期预算，本次实测没有获得计算加速。"]
    else:
        text += ["", f"开盲前选定的版本为 {lock['winner']}。最终无合格交付版本。"]
    text += [
        "",
        "[冻结协议](materials/protocol.json) · [更新前原对象验证](epoch-zero-validation.json) · [开盲前选择](preblind-selection.json) · [逐工况明细](per-trajectory.csv) · [完整评价及重载](summary.json)",
        "",
        "![三组代表工况下的位移和控制力](paired-curves.png)",
    ]
    (study.root / "report.md").write_text("\n".join(text) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "train", "freeze", "blind", "summary"])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--arm", choices=list(POLICIES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    study = Study(args.output.resolve())
    if args.phase == "prepare":
        study.prepare()
        study.pre_update()
        return
    study.verify_protocol()
    if args.phase == "train":
        assert (study.root / "epoch-zero-validation.json").is_file()
        for arm in [args.arm] if args.arm else POLICIES:
            study.train_one(arm)
    elif args.phase == "freeze":
        study.choose()
    elif args.phase == "blind":
        for arm in [args.arm] if args.arm else POLICIES:
            study.blind(arm)
    else:
        report(study)


if __name__ == "__main__":
    main()
