"""Freeze an Actor as a research input, independently of controller acceptance."""
import shutil

import torch

from .artifacts import atomic_json, file_hash, read_json
from .contracts import ContractError, DataInterface, canonical_hash
from .external_policy import _effective_deployment_mapping, load_external_policy
from .policy_export import export_external_policy_state
from .supervised_export import build_supervised_network


def _imitation_source(workspace, policy_id, dataset_id):
    if not isinstance(policy_id, str) or not policy_id:
        raise ContractError("Imitation initialization requires config.source_policy")
    closure = workspace.resolve_closure(policy_id, allow_rejected=True)
    root, meta = closure[policy_id]
    if meta["kind"] != "external_imitation_policy":
        raise ContractError("The training source must be a saved external imitation policy")
    index = workspace.manifest["artifacts"]
    for ancestor in closure.keys() - {policy_id}:
        if index[ancestor]["status"] != "verified" or closure[ancestor][1]["validation"]["status"] != "verified":
            raise ContractError("Every ancestor of the imitation training source must be verified")
    descriptor, report = read_json(root / "policy.json"), read_json(root / "report.json")
    parents = [entry["id"] for entry in meta["parents"]]
    if dataset_id not in parents or any(record.get("external_expert_dataset") != dataset_id for record in (descriptor, report)):
        raise ContractError("The training source and the selected expert dataset must be the same immutable lineage")
    status = meta["validation"]["status"]
    if status != index[policy_id]["status"] or status not in {"verified", "rejected"}:
        raise ContractError("Inconsistent training-source acceptance status")
    if status == "rejected":
        failures = ["max_test_action_nrmse"]
        if (meta["validation"].get("failures") != failures or report.get("acceptance_failures") != failures
                or report.get("structural_projection_acceptance") != "passed" or report.get("acceptance") != "failed"
                or report.get("acceptance_metric") != "projected_test_action_nrmse"):
            raise ContractError("Only an imitation accuracy rejection with passing projection checks can initialize PGAC")
    for field, expected in (("supervised_model", "supervised_model"), ("supervised_dataset", "supervised_dataset")):
        ancestor = descriptor.get(field)
        if (ancestor not in parents or closure[ancestor][1]["kind"] != expected
                or any(record.get(field) != ancestor for record in (meta["source"], report))):
            raise ContractError("The imitation seed must bind the same supervised training artifacts as its source report")
    trained = closure[descriptor["supervised_model"]][1]
    weight_hash = trained["files"].get("bundle/model.pt")
    if not weight_hash or weight_hash != meta["files"].get("bundle/model.pt"):
        raise ContractError("The imitation seed must contain the weights of its bound supervised model")
    return root, meta, parents


def prepare_pgac_seed(workspace, dataset_id, config):
    mode = config.get("initialization") if isinstance(config, dict) else None
    options = {"imitation": {"source_policy"}, "random": {"seed", "hidden_dims", "activation"}}
    if not isinstance(mode, str) or mode not in options or set(config) - (options[mode] | {"initialization", "plan_refs"}):
        raise ContractError("Choose imitation with source_policy or random with a seed and an explicit Actor architecture")
    with workspace.lock("prepare_pgac_seed"):
        dataset_root, data_meta = workspace.resolve(dataset_id, kind="external_expert_dataset")
        data = read_json(dataset_root / "dataset.json")
        interface = DataInterface.parse(data_meta["interface"])
        scaler = read_json(dataset_root / "scaler.json")
        physical = read_json(dataset_root / "physical_context.json")
        constraints = read_json(dataset_root / "action_constraints.json")
        source = {"initialization": mode, "release_eligible": False, "dataset_id": dataset_id,
                  "source_policy": None, "source_status": None}
        parents = [dataset_id]
        if mode == "imitation":
            policy_id = config.get("source_policy")
            root, meta, parents = _imitation_source(workspace, policy_id, dataset_id)
            source.update(source_policy=policy_id, source_status=meta["validation"]["status"],
                          source_metadata_sha256=canonical_hash(meta), source_failures=meta["validation"].get("failures", []),
                          source_weight_sha256=meta["files"]["bundle/model.pt"])
        else:
            value = config.get("seed")
            if type(value) is not int or not 0 <= value < 2**32:
                raise ContractError("A random Actor requires a reproducible uint32 seed")
            network = {"schema_version": 1, "architecture": "mlp", "input_dim": interface.input_dim,
                       "output_dim": interface.output_dim, "hidden_dims": config.get("hidden_dims"),
                       "activation": config.get("activation", "tanh"), "dtype": "float64"}
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(value)
                state = build_supervised_network(network).state_dict()
            source.update(seed=value, network=network)
        with workspace.stage("external_pgac_seed", interface, parents, config, compatible_parents=False) as stage:
            bundle = stage.root / "bundle"
            if mode == "imitation":
                # Carry the source inventory and rejection across workspace imports.
                atomic_json(stage.root / "source-artifact.json", meta)
                shutil.copyfile(root / "report.json", stage.root / "source-report.json")
                if file_hash(stage.root / "source-report.json") != meta["files"]["report.json"]:
                    raise ContractError("Training source report changed during preparation")
                bundle.mkdir()
                for member, digest in meta["files"].items():
                    if member.startswith("bundle/"):
                        destination = stage.root / member
                        destination.parent.mkdir(exist_ok=True, parents=True)
                        shutil.copyfile(root / member, destination)
                        if file_hash(destination) != digest:
                            raise ContractError("Training source bundle changed during preparation")
            else:
                export_external_policy_state(bundle, state, network, interface, scaler, constraints, physical,
                    provenance={"external_expert_dataset": dataset_id, "source_mapping": data["source_mapping"],
                                "initialization": "random", "seed": value})
            policy = load_external_policy(bundle)
            mapping = _effective_deployment_mapping(interface.to_dict(), data["source_mapping"])
            if (policy.data_interface != interface.to_dict() or policy.scaler != scaler or policy.physical_context != physical
                    or policy.action_constraints != constraints or policy.deployment_mapping != mapping):
                raise ContractError("Training seed interface, scaling and action contract must match its dataset")
            source["actor_weight_sha256"] = file_hash(bundle / "model.pt")
            if mode == "imitation" and source["actor_weight_sha256"] != source["source_weight_sha256"]:
                raise ContractError("Training seed no longer contains the exact saved imitation weights")
            atomic_json(stage.root / "policy.json", {"schema_version": 1, "representation": "external_pgac_seed",
                        "bundle": "bundle", "external_expert_dataset": dataset_id, "training_seed": source})
            atomic_json(stage.root / "report.json", {"training_seed": source, "scope": "training_only"})
            return stage.publish({"status": "verified", "scope": "training_only", "release_eligible": False},
                                 preprocessing=scaler, source=source, activate=False)
