"""Build reproducible role ZIPs, or assemble their read-only resource catalog."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
LIB = "harness-plugin/control-skill-library"
VERSION = "1.0.0"
COMMIT = "f3803c96974ad4a94195fb97e5c637e9c2a3afe3"
SKILLS = {"model": "train-object-model", "controller": "design-and-tune-mpc",
          "lightweight": "distill-controller"}
PACKAGES = ("core", *SKILLS)
RESOURCE_FIELDS = ("instructions", "knowledge", "case", "code", "evidence")
CORE_FILES = """
THIRD_PARTY_NOTICES.md third_party/deepseek-harness/LICENSE reuse-manifest.json pyproject.toml
constraints-v2-validated.txt delivery/requirements-windows.txt
config/web.overlay.yml config/matlab.overlay.yml config/matlab-startup-check.overlay.yml
scripts/windows-paths.ps1 scripts/prepare-workspace.ps1 scripts/official-matlab-components.ps1
scripts/oneclick-matlab-components.ps1 scripts/oneclick-session.ps1 scripts/start-matlab-session.ps1
scripts/matlab/bootstrap_control_matlab_session.m scripts/portable-matlab.ps1
scripts/verify-portable-matlab.mjs scripts/harness-rpc.mjs scripts/smoke-installed-roles.mjs
scripts/start-web.ps1 scripts/knowledge-host-peers.mjs
""".split()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode("utf-8")


def file_info(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def release_bytes(source):
    data = source.read_bytes()
    if source.suffix.lower() == ".ps1":
        # Windows PowerShell 5.1 defaults to the active ANSI code page without a BOM.
        return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8-sig")
    if source.suffix.lower() == ".cmd":
        return data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return data


def portable_reference(name, data):
    """Preserve measured fields and code. Remove machine identifiers in archived evidence."""
    if name == "sources.json":
        source = json.loads(data)
        source["materials"] = "external materials directory"
        return encoded(source)
    if name.endswith(".md"):
        return re.sub(r"(?i)[a-z]:[\\/][^`\n]*[\\/]素材(?=`)", "外部素材目录", data.decode("utf-8")).encode()
    if name.startswith("runs/"):
        report = json.loads(data)
        if not isinstance(report, dict):
            return data
        report.pop("work_directory", None)
        if isinstance(report.get("runtime"), dict):
            for key in ("executable", "argv", "platform"):
                report["runtime"].pop(key, None)
        if name == "runs/plant-transfer/parity.json":
            report["reference"] = PurePosixPath(report["reference"].replace("\\", "/")).name
        return encoded(report)
    return data


def resource_packages():
    path = ROOT / LIB
    snapshot = json.loads((path / "snapshot.json").read_bytes())
    catalog = json.loads((path / "index.json").read_bytes())
    allowed = snapshot["files"].keys()
    by_role = {role: set() for role in SKILLS}
    routes_by_role = {role: [r for r in catalog if r["role"] == skill] for role, skill in SKILLS.items()}
    all_scenes = runpy.run_path(str(ROOT / "src/control_harness/library_routes.py"))["SCENES"]
    for role, rows in routes_by_role.items():
        selected = by_role[role]
        skills = {r["skill"] for r in rows}
        case_directories = {r["case"].rsplit("/", 1)[0] for r in rows}
        for row in rows:
            selected.update(row[key] for key in RESOURCE_FIELDS)
        for scene, skill, chapter, code, report, _ in all_scenes:
            if skill in skills:
                case_directories.add("cases/matlab-scenes/" + scene)
                selected.update([f"knowledge/{chapter}.md", f"runs/matlab-scenes/{scene}/fixed/{report}.json"])
        selected.update(f for f in allowed if f.startswith(".agents/skills/") and f.split("/")[2] in skills)
        # Ship siblings (model, parameters, solver, driver) of each indexed case.
        selected.update(f for f in allowed if f.rsplit("/", 1)[0] in case_directories)
    common = {"knowledge/harness.md", "sources.json", "replay.py", "requirements.txt"}
    common.update(f for f in allowed if f.startswith(("cases/matlab-scenes/shared/", "controlkit/")))
    common.update(f for f in allowed if f.startswith("cases/matlab-scenes/") and f.count("/") == 2)
    membership = {}
    for role, names in by_role.items():
        for name in names:
            membership.setdefault(name, set()).add(role)
    for name in common:
        membership.setdefault(name, set()).add("core")
    data = {key: {} for key in PACKAGES}
    metadata = {key: {} for key in PACKAGES}
    for name, owners in sorted(membership.items()):
        # This is a reviewed inclusion list sourced from snapshot.json. Local-only files,
        # arbitrary checkout contents, raw trajectories and weights cannot enter here.
        if name not in allowed or name in snapshot["local_study_only"]:
            raise ValueError(f"Resource not cleared in the source snapshot: {name}")
        raw = (path / name).read_bytes()
        if file_info(raw)["sha256"] != snapshot["files"][name]["sha256"]:
            raise ValueError(f"Stale source snapshot: {name}")
        owner = next(iter(owners)) if len(owners) == 1 else "core"
        payload = portable_reference(name, raw)
        data[owner][f"{LIB}/{name}"] = payload
        metadata[owner][name] = file_info(payload)
    for key in PACKAGES:
        fragment = {"files": metadata[key], "routes": routes_by_role.get(key, [])}
        if key == "core":
            fragment["origin"] = {field: snapshot[field] for field in ("source", "git_base", "local_study_only")}
        data[key][fragment_name(key)] = encoded(fragment)
    return data


def fragment_name(key):
    return "harness-plugin/library-common.json" if key == "core" else f"plugins/{key}/library.json"


def finalize(code_root, roles):
    """Materialize the precise subset before registering a staged installation."""
    library = code_root / LIB
    files, routes = {}, []
    origin = {}
    for key in ("core", *dict.fromkeys(roles)):
        fragment = json.loads((code_root / fragment_name(key)).read_bytes())
        if key == "core":
            origin = fragment.get("origin", {})
        for name, meta in fragment["files"].items():
            if name in files or not all(part not in ("", "..", ".") for part in name.split("/")) or re.search(r"[:\\]", name):
                raise ValueError(f"Invalid or duplicate resource name: {name}")
            if file_info((library / name).read_bytes()) != meta:
                raise ValueError(f"Resource integrity check failed: {name}")
            files[name] = meta
        routes.extend(fragment["routes"])
    for row in routes:
        if any(row[key] not in files for key in RESOURCE_FIELDS):
            raise ValueError(f"Incomplete role catalog: {row['skill']}")
    index = encoded(routes)
    (library / "index.json").write_bytes(index)
    files["index.json"] = file_info(index)
    (library / "snapshot.json").write_bytes(encoded({**origin, "schema_version": 1, "scope": "installed-roles",
                                                     "roles": list(roles), "files": dict(sorted(files.items()))}))


def add_runtime(packages, wrappers):
    core = packages["core"]
    core_paths = set(CORE_FILES)
    core_paths.add("harness-plugin/src/role-tool.mjs")
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    for name in tracked:
        if (name.startswith("src/control_harness/") and name.endswith((".py", ".json"))
                or name.startswith("harness-plugin/src/") and name.endswith(".mjs")
                or name.startswith("matlab/") and name.endswith((".m", ".slx"))
                or name.startswith("harness-plugin/skills/references/") and name.endswith(".md")
                or name.startswith(("examples/linear/", "examples/nonlinear/")) and name.endswith(".json")):
            core_paths.add(name)
    client = "harness-plugin/lib/client.js"
    core_paths.add(client)
    source = (ROOT / client).read_bytes()
    assets = re.findall(rb'require\.asset\("plugins/@control-engineering/harness-bundle/assets/([\w.-]+)"\)', source)
    if not assets:
        raise ValueError("No compiled Web client asset references found")
    # A stale or unrelated file lying beside emitted assets must never enter the ZIP.
    for asset in set(assets):
        if not re.fullmatch(rb"automotive-ecu-[a-f0-9]{12}\.webp", asset):
            raise ValueError(f"Unreviewed Web client asset {asset!r}")
        core_paths.add("harness-plugin/lib/assets/" + asset.decode())
    for name in core_paths:
        core[name] = release_bytes(ROOT / name)
    # Rolldown emits absolute build paths in its CSS region comments.
    core[client] = re.sub(rb"(?m)^([ \t]*//#region )[^\r\n]*dsh-global-css:[^\r\n]+$", rb"\1stylesheet", core[client])
    examples = {"model": ["model-nn.json", "f03-synthetic.csv"], "controller": ["mpc-design.json", "mpc-draft.json"],
                "lightweight": ["external-qp-records.csv", "imitation.json"]}
    core["examples/v2/provenance.json"] = (ROOT / "examples/v2/provenance.json").read_bytes()
    for role, skill in SKILLS.items():
        names = [f"harness-plugin/skills/{skill}/SKILL.md", *["examples/v2/" + p for p in examples[role]]]
        for name in names:
            packages[role][name] = (ROOT / name).read_bytes()
    for key in PACKAGES:
        bundle = bundle_path(key)
        for name in ("package.json", "cordis.patch.yml"):
            rel = f"{bundle}/{name}"
            packages[key][rel] = (wrappers / rel).read_bytes()


def bundle_path(key):
    return "harness-plugin" if key == "core" else f"plugins/{key}"


def audit_member(path, data):
    parts = PurePosixPath(path).parts
    forbidden = {".git", ".dsh", ".venv", "node_modules", "workspaces", "test-output", ".control-matlab",
                 "slprj", "__pycache__", ".env", ".control-jobs"}
    if forbidden.intersection(parts) or path.endswith((".pem", ".key", ".pt", ".npz", ".slxc", ".pyc", ".map", ".log")):
        raise ValueError(f"Private/generated file in delivery: {path}")
    if path.endswith((".md", ".mjs", ".js", ".py", ".yml", ".json", ".ps1", ".m", ".txt", ".csv")):
        if re.search(rb'(?i)(?:[a-z]:[\\/]+(?:projects|users)[\\/]|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[a-z0-9]{24,})', data):
            raise ValueError(f"Machine path or credential in delivery: {path}")


def write_zip(target, entries):
    with zipfile.ZipFile(target, "w") as output:
        for name, data in sorted(entries.items()):
            audit_member(name, data)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            output.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def build(output):
    host = ROOT / "vendor/deepseek-harness"
    revision = subprocess.check_output(["git", "-C", str(host), "rev-parse", "HEAD"], text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"Build uses Harness {revision}, expected {COMMIT}")
    subprocess.run(["node", str(host / "node_modules/tsdown/dist/run.mjs"), "--config", "tsdown.config.ts"],
                   cwd=ROOT / "harness-plugin", check=True)
    packages = resource_packages()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="build-", dir=output) as temp:
        stage = Path(temp)
        wrappers = stage / "wrappers"
        subprocess.run(["node", str(ROOT / "scripts/build-control-bundles.mjs"), str(wrappers), VERSION], check=True)
        add_runtime(packages, wrappers)
        claimed = set()
        manifest = {"schema": 1, "version": VERSION, "hostCommit": COMMIT, "packages": {}}
        for key, entries in packages.items():
            if claimed.intersection(entries):
                raise ValueError(f"Overlapping archive members: {claimed.intersection(entries)}")
            claimed.update(entries)
            archive = stage / f"control-{key}-{VERSION}.zip"
            write_zip(archive, entries)
            manifest["packages"][key] = {"file": archive.name, "sha256": file_info(archive.read_bytes())["sha256"],
                                         "requires": [] if key == "core" else ["core"], "bundle": bundle_path(key)}
        files = {x: ROOT / x for x in ("Install-ControlPlugins.cmd", "delivery/manage.py", "delivery/bootstrap.ps1",
                 "delivery/control_profile.py", "delivery/build_delivery.py", "delivery/requirements-windows.txt",
                 "delivery/prepare-offline.ps1")}
        files["README.zh-CN.md"] = ROOT / "docs/portable-plugins.md"
        for rel, source in files.items():
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(release_bytes(source))
        (stage / "manifest.json").write_bytes(encoded(manifest))
        deliverables = [*files, *(v["file"] for v in manifest["packages"].values()), "manifest.json"]
        full_zip = stage / f"control-plugins-{VERSION}-windows-x64.zip"
        write_zip(full_zip, {rel: (stage / rel).read_bytes() for rel in deliverables})
        for rel in deliverables:
            target = output / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage / rel, target)
        published = output.parent / full_zip.name
        os.replace(full_zip, published)
    print(output.resolve(), published.resolve(), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build").add_argument("output", type=Path, nargs="?", default=ROOT / "release" / f"control-plugins-{VERSION}")
    final = commands.add_parser("finalize")
    final.add_argument("code_root", type=Path)
    final.add_argument("roles", nargs="+", choices=tuple(SKILLS))
    args = parser.parse_args()
    if args.command == "build":
        build(args.output)
    else:
        finalize(args.code_root, args.roles)


if __name__ == "__main__":
    main()
