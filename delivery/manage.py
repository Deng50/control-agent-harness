"""Windows installer for the four pinned Cordis bundles. Uses only the Python standard library."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
import socket

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control_profile import BUNDLES, NAMES, ROLES, Registry, atomic, json_bytes, junction, read_json


RELEASE = Path(__file__).resolve().parent.parent
PIN = "f3803c96974ad4a94195fb97e5c637e9c2a3afe3"
PEERS = {"cordis": "vendor/cordis", "schemastery": "vendor/schemastery", "dsh-tools": "packages/core/tools"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def clean_env():
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("CONTROL_", "DSH_", "MW_MCP_SERVER_", "PYTHON", "PIP_")) or key in (
                "VIRTUAL_ENV", "NODE_PATH", "NODE_OPTIONS", "MATLABPATH"):
            del env[key]
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def run(args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def stdout(args, **kwargs):
    return run(args, stdout=subprocess.PIPE, encoding="utf-8", errors="replace", **kwargs).stdout.strip()


def check_host(host):
    revision = stdout(["git", "-C", host, "rev-parse", "HEAD"])
    if revision != PIN:
        raise ValueError(f"Unsupported host revision {revision}; expected {PIN}.")
    cli = host / "apps/cli"
    if read_json(cli / "package.json")["version"] != "0.2.2-alpha.2":
        raise ValueError("Incompatible @deepseek-ai/dsh version.")
    for relative in ("apps/cli/lib/bin.js", "apps/web/dist/index.html", "packages/mcp/mcp-client/lib/index.js",
                     "packages/boot/app-boot/lib/index.js", "packages/util/official-bundles/lib/index.js",
                     *(p + "/package.json" for p in PEERS.values())):
        if not (host / relative).is_file():
            raise ValueError(f"Host build is missing {relative}. See README.zh-CN.md for the pinned build commands.")
    v, arch = stdout(["node", "-p", "process.versions.node+' '+process.arch"], env=clean_env()).split()
    if tuple(map(int, v.split(".")[:2])) < (24, 9) or arch != "x64":
        raise ValueError("Node.js >= 24.9 x64 is required.")


def boot_api(host, code, args):
    run(["node", "--input-type=module", "-e", code, *args], cwd=host / "apps/cli", env=clean_env())


def initialize(registry, host):
    if not registry.manifest.exists():
        boot_api(host, """
            import { initProfile } from '@deepseek-ai/dsh-app-boot';
            import { PROFILE_TEMPLATES } from '@deepseek-ai/dsh-official-bundles';
            initProfile(process.argv[1], PROFILE_TEMPLATES.web.bundles);
        """, [registry.profile])


def verify_registration(registry):
    state = registry.state()
    registry.check(state, read_json(registry.manifest))
    if not state or not state["enabled"]:
        return
    boot_api(Path(state["host"]), """
        import { loadProfileDirectory } from '@deepseek-ai/dsh-app-boot';
        import { resolve } from 'node:path';
        import { realpathSync } from 'node:fs';
        const [dir, ...pairs] = process.argv.slice(1);
        const profile = loadProfileDirectory('dsh',dir,resolve('package.json'));
        for (const pair of pairs) {
            const [name,root] = JSON.parse(pair);
            const layer = profile.layers.find(entry => entry.packageName === name);
            if (!layer || realpathSync(layer.packageDir) !== realpathSync(root))
                throw Error('Harness could not load the installed bundle: '+name);
        }
    """, [registry.profile, *[json.dumps([NAMES[k], str(Path(state["root"]) / BUNDLES[k])])
                              for k in ("core", *state["enabled"])]])


def release_info():
    manifest = read_json(RELEASE / "manifest.json")
    if manifest["schema"] != 1 or manifest["hostCommit"] != PIN or set(manifest["packages"]) != set(BUNDLES):
        raise ValueError("Incompatible distribution manifest.")
    for key, pkg in manifest["packages"].items():
        if (Path(pkg["file"]).name != pkg["file"] or pkg["bundle"] != BUNDLES[key]
                or pkg["requires"] != ([] if key == "core" else ["core"])
                or not re.fullmatch("[0-9a-f]{64}", pkg["sha256"])):
            raise ValueError(f"Invalid package record: {key}")
    return manifest


def extract(archive, root, seen):
    with zipfile.ZipFile(archive) as zf:
        for item in zf.infolist():
            name = item.filename
            parts = name.rstrip("/").split("/")
            if (not parts or any(not p or p in (".", "..") or PureWindowsPath(p).is_reserved()
                                 or re.search(r'[<>:"|?*\\\x00-\x1f]', p) or p.endswith((".", " "))
                                 for p in parts) or stat.S_ISLNK(item.external_attr >> 16)):
                raise ValueError(f"Unsafe package path in {archive.name}: {name!r}")
            if item.is_dir():
                continue
            if name.casefold() in seen:
                raise ValueError(f"Packages claim the same file: {name}")
            seen.add(name.casefold())
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(item) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)


def remove_unpublished(path, parent):
    # Windows Python >=3.8 unlinks junctions without traversing them during rmtree.
    if path.parent.resolve() != parent.resolve() or path.resolve().parent != parent.resolve() or not re.fullmatch("[a-f0-9]{12}", path.name):
        raise ValueError(f"Unexpected staging path: {path}")
    if path.exists():
        shutil.rmtree(path)


def python_environment(store, requirements, args):
    base = str(Path(getattr(sys, "_base_executable", sys.executable)).resolve())
    key = hashlib.sha256((base + str(sys.version_info[:3]) + digest(requirements)).encode()).hexdigest()[:16]
    pointer = store / "environments" / (key + ".json")
    fresh = not pointer.exists() or args.repair
    if not fresh:
        directory = store / "environments" / read_json(pointer)["id"]
    else:
        directory = store / "environments" / uuid.uuid4().hex[:12]
        try:
            run([base, "-I", "-m", "venv", directory], env=clean_env())
            python = directory / "Scripts/python.exe"
            cmd = [python, "-I", "-X", "utf8", "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                   "--only-binary=:all:", "--no-input", "-r", requirements]
            if args.cache:
                cmd += ["--find-links", args.cache / "wheels"]
            if args.offline:
                cmd.append("--no-index")
            run(cmd, env=clean_env())
        except BaseException:
            remove_unpublished(directory, store / "environments")
            raise
    python = directory / "Scripts/python.exe"
    run([python, "-I", "-c", "import numpy,scipy,torch,openpyxl,threadpoolctl"], env=clean_env())
    run([python, "-I", "-m", "pip", "--isolated", "check"], env=clean_env())
    if fresh:
        atomic(pointer, json_bytes({"id": directory.name}))
    return directory


def bind_paths(path, root):
    # Local values are YAML JSON strings, never executable path text. They are written only in this install.
    data = path.read_text(encoding="utf-8")
    def replace(match):
        var, suffix = match.groups()
        base = root if var == "CODE_ROOT" else root / ".venv/Scripts/python.exe"
        return json.dumps(base.as_posix() + (suffix or ""), ensure_ascii=False)
    data = re.sub(r"""!!js "process\.env\.CONTROL_(CODE_ROOT|PYTHON)(?: \+ '([^']*)')?" """.rstrip(), replace, data)
    if re.search(r'process\.env\.CONTROL_(?:CODE_ROOT|PYTHON)\b', data):
        raise ValueError(f"Unbound local path in {path}")
    path.write_text(data, encoding="utf-8")


def env_for(state, home):
    root = Path(state["root"])
    env = clean_env()
    env.update(DSH_HOME=str(home), CONTROL_CODE_ROOT=str(root), CONTROL_HARNESS_ROOT=state["host"],
               CONTROL_PYTHON=str(root / ".venv/Scripts/python.exe"), CONTROL_ENABLED_ROLES=",".join(state["enabled"]))
    return env


def matlab(action, state, registry, args):
    root = Path(state["root"])
    cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", root / "scripts/portable-matlab.ps1",
           "-Action", action, "-StateRoot", registry.store / "matlab", "-HarnessHome", args.home]
    if state.get("matlab"):
        cmd += ["-MatlabExecutable", state["matlab"]]
    if args.cache:
        cmd += ["-OfflineCache", args.cache / "matlab"]
    if args.offline:
        cmd.append("-Offline")
    if any(r in state["enabled"] for r in ("controller", "lightweight")):
        cmd.append("-RequireOptimization")
    if action == "Start":
        cmd += ["-Port", args.port]
        if args.no_open:
            cmd.append("-NoOpen")
    run(cmd, env=env_for(state, args.home), cwd=root)


def verify_workflows(state, home):
    """Exercise real native sessions in the installed web profile on an ephemeral loopback port."""
    root = Path(state["root"])
    cli = Path(state["host"]) / "apps/cli/lib/bin.js"
    env = env_for(state, home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="control-web-") as tmp:
        skill_home = Path(tmp) / "empty-agents"
        skill_home.mkdir()
        env["DSH_AGENTS_HOME"] = str(skill_home)
        logfile = Path(tmp) / "web.log"
        with logfile.open("wb") as log:
            child = subprocess.Popen(["node", "--import", (root / "scripts/knowledge-host-peers.mjs").as_uri(),
                                      str(cli), "web", "--patch", str(root / "config/web.overlay.yml"),
                                      "--no-open", "--port", str(port)], cwd=root, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            until = time.monotonic() + 120
            while "dsh web: http" not in logfile.read_text(encoding="utf-8", errors="replace"):
                if child.poll() is not None or time.monotonic() >= until:
                    raise ValueError("The isolated Web host did not start. Run 'start --no-open' for diagnostics.")
                time.sleep(.4)
            run(["node", root / "scripts/smoke-installed-roles.mjs", "--web-log", logfile,
                 "--roles", ",".join(state["enabled"])], env=env, cwd=root, timeout=1200)
        finally:
            if child.poll() is None:
                subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, check=False)
                child.wait(timeout=30)


def stage(registry, old, host, roles, active, args, manifest):
    release_id = uuid.uuid4().hex[:12]
    root = registry.store / "versions" / release_id
    root.mkdir(parents=True)
    try:
        return assemble(root, registry, old, host, roles, active, args, manifest)
    except BaseException:
        remove_unpublished(root, registry.store / "versions")
        raise


def assemble(root, registry, old, host, roles, active, args, manifest):
    seen = set()
    for key in ("core", *roles):
        pkg = manifest["packages"][key]
        archive = RELEASE / pkg["file"]
        if digest(archive) != pkg["sha256"]:
            raise ValueError(f"Package checksum mismatch: {archive}")
        extract(archive, root, seen)
    run([sys.executable, "-I", RELEASE / "delivery/build_delivery.py", "finalize", root, *roles], env=clean_env())
    junction(root / "vendor/deepseek-harness", host)
    for name, rel in PEERS.items():
        junction(root / "harness-plugin/node_modules/@deepseek-ai" / name, host / rel)
    venv = python_environment(registry.store, root / "delivery/requirements-windows.txt", args)
    junction(root / ".venv", venv)
    private_state = registry.store / "private-state"
    private_state.mkdir(exist_ok=True)
    junction(root / ".dsh", private_state)
    workspace = args.home / "control-workspaces"
    workspace.mkdir(exist_ok=True)
    atomic(root / "delivery/local-paths.json", json_bytes({"workspaceRoot": str(workspace)}))
    for key in ("core", *roles):
        bundle = root / BUNDLES[key]
        if read_json(bundle / "package.json")["name"] != NAMES[key]:
            raise ValueError(f"Unexpected native package identity: {key}")
        bind_paths(bundle / "cordis.patch.yml", root)
    return {"root": str(root), "host": str(host), "installed": roles, "enabled": active,
            "workspaceRoot": str(workspace), "version": manifest["version"], "release": digest(RELEASE / "manifest.json"),
            "matlab": str(args.matlab) if args.matlab else (old or {}).get("matlab")}


@contextlib.contextmanager
def manager_lock(store):
    import msvcrt
    store.mkdir(parents=True, exist_ok=True)
    with (store / "manager.lock").open("a+b") as file:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError("Another installer or managed Web session is using this profile.") from exc
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def manage(args):
    registry = Registry(args.home)
    with manager_lock(registry.store):
        registry.recover()
        old = registry.state()
        if args.action == "recover":
            print("No pending transaction.")
            return
        if args.action == "status":
            if old:
                verify_registration(registry)
            print(json_bytes(old or {"installed": [], "enabled": []}).decode())
            return
        if args.action == "rollback":
            registry.rollback(lambda: verify_registration(registry))
            return
        if args.action in ("start", "verify"):
            if not old or not old["enabled"]:
                raise ValueError("Enable at least one installed agent first.")
            check_host(Path(old["host"]))
            verify_registration(registry)
            matlab("Start" if args.action == "start" else "Verify", old, registry, args)
            if args.action == "verify" and args.workflows:
                verify_workflows(old, args.home)
            return
        if not old and args.action == "uninstall":
            print("No control bundles are installed.")
            return
        if not old and args.action != "install":
            raise ValueError("Install at least one role first.")
        host = args.harness or (Path(old["host"]) if old else None)
        if not host:
            host = Path(input("Built DeepSeek Harness checkout: ").strip().strip('"')).resolve()
        check_host(host)
        initialize(registry, host)
        registry.check(old, read_json(registry.manifest))
        installed = set(old["installed"] if old else [])
        active = set(old["enabled"] if old else [])
        chosen = set(args.roles or (ROLES if args.action == "install" else []))
        if args.action in ("enable", "disable", "uninstall") and (not chosen or not chosen <= installed):
            raise ValueError("Select one or more installed roles with --roles.")
        if args.action in ("install", "enable"):
            installed |= chosen
            active |= chosen
        elif args.action == "uninstall":
            installed -= chosen
            active -= chosen
        elif args.action == "disable":
            active -= chosen
        roles, enabled = ([r for r in ROLES if r in subset] for subset in (installed, active))
        if not roles:
            new = None
        elif args.action in ("disable", "enable"):
            new = {**old, "enabled": enabled}
            if args.action == "enable" and new != old:
                matlab("Prepare", new, registry, args)
        else:
            manifest = release_info()
            if old and old["release"] != digest(RELEASE / "manifest.json") and args.action != "upgrade":
                raise ValueError("This release differs from the installed one. Use upgrade first, or use the existing release.")
            rebuild = (not old or args.repair or old["installed"] != roles or Path(old["host"]) != host or
                       old["release"] != digest(RELEASE / "manifest.json"))
            new = (stage(registry, old, host, roles, enabled, args, manifest) if rebuild
                   else {**old, "enabled": enabled})
            if args.matlab:
                executable = args.matlab / "bin/matlab.exe" if args.matlab.is_dir() else args.matlab
                new["matlab"] = str(executable)
            if args.action in ("install", "upgrade", "enable") and (new != old or args.action == "upgrade"):
                try:
                    matlab("Prepare", new, registry, args)
                except BaseException:
                    if rebuild:
                        remove_unpublished(Path(new["root"]), registry.store / "versions")
                    raise
                new["matlab"] = read_json(registry.store / "matlab/matlab-install.json")["matlabExecutable"]
        if new == old:
            verify_registration(registry)
            print("Already in the requested state.")
        else:
            registry.commit(registry.prepare(old, new), lambda: verify_registration(registry))
        print("Installed:", ", ".join(roles) or "(none)", "| Enabled:", ", ".join(enabled) or "(none)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices="install upgrade uninstall enable disable start verify recover rollback status".split(),
                        default="install", nargs="?")
    parser.add_argument("--home", type=Path, default=Path(os.getenv("DSH_HOME") or Path.home() / ".dsh"))
    parser.add_argument("--harness", type=Path)
    parser.add_argument("--matlab", type=Path)
    parser.add_argument("--roles", nargs="+", choices=ROLES)
    parser.add_argument("--cache", type=Path, help="Directory containing wheels/ and matlab/")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--port", type=int, default=5288)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--workflows", action="store_true", help="Also test each enabled native role during verify.")
    parser.add_argument("--repair", action="store_true", help="Build a fresh environment and reinstall on upgrade.")
    args = parser.parse_args()
    if args.repair and args.action != "upgrade":
        parser.error("--repair requires upgrade")
    for key in ("home", "harness", "matlab", "cache"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).expanduser().resolve())
    if os.name != "nt":
        parser.error("Windows x64 is required.")
    try:
        manage(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        sys.exit(f"Installation manager: {exc}")


if __name__ == "__main__":
    main()
