"""Transactional registration of local link: bundles in the pinned DSH web profile."""
import base64
import json
import os
import stat
import subprocess
import uuid
from pathlib import Path


ROLES = ("model", "controller", "lightweight")
BUNDLES = {"core": "harness-plugin", **{key: f"plugins/{key}" for key in ROLES}}
NAMES = {key: "@control-engineering/" + ("harness-bundle" if key == "core" else key)
         for key in BUNDLES}


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + "-" + uuid.uuid4().hex)
    try:
        with temp.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def junction(destination, target):
    import _winapi
    if not target.is_dir():
        raise ValueError(f"Missing junction target: {target}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _winapi.CreateJunction(str(target.resolve()), str(destination))


def link_target(path):
    if not os.path.lexists(path):
        return None
    if not (path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"Package path already occupied by an unmanaged directory: {path}")
    return path.resolve()


def projection(state):
    if not state or not state["installed"]:
        return {}
    return {NAMES[key]: (Path(state["root"]) / BUNDLES[key]).resolve() for key in ("core", *state["installed"])}


def enabled_names(state):
    return [NAMES[k] for k in ("core", *state["enabled"])] if state and state["enabled"] else []


def link_spec(target, profile):
    return "link:" + Path(os.path.relpath(target, profile)).as_posix()


def updated_lock(host, raw, previous, desired):
    """Use the pinned host's YAML implementation for an existing pnpm v9 lockfile."""
    script = """
        const fs = require('node:fs');
        const YAML = require('yaml');
        const [raw,before,after] = JSON.parse(fs.readFileSync(0,'utf8'));
        const doc = YAML.parseDocument(raw);
        if (doc.errors.length || String(doc.get('lockfileVersion')) !== '9.0')
            throw Error('Unsupported or unreadable web profile pnpm-lock.yaml');
        if (doc.getIn(['settings','excludeLinksFromLockfile'])) {
            process.stdout.write(raw);
        } else {
            const deps = ['importers','.','dependencies'];
            for (const name of new Set([...Object.keys(before), ...Object.keys(after)])) {
                const key = [...deps,name];
                const entry = doc.getIn(key);
                if (entry && (!before[name] || entry.get('specifier') !== before[name]))
                    throw Error('Unmanaged profile lockfile entry: '+name);
                if (after[name]) doc.setIn(key,{specifier:after[name],version:after[name]});
                else doc.deleteIn(key);
            }
            process.stdout.write(doc.toString({lineWidth:0}));
        }
    """
    text = raw.decode("utf-8-sig")
    return subprocess.run(["node", "-e", script], cwd=Path(host) / "packages/skill/skill-filesystem",
                          input=json.dumps([text, previous, desired]).encode(), stdout=subprocess.PIPE,
                          check=True).stdout


class Registry:
    def __init__(self, home):
        self.profile = home / "profiles/web"
        self.manifest = self.profile / "package.json"
        self.store = home / "control-plugins-v1"
        self.state_path = self.store / "installation.json"
        self.pending = self.store / "pending.json"

    def state(self):
        return read_json(self.state_path) if self.state_path.exists() else None

    def check(self, state, manifest):
        deps = manifest.get("dependencies", {})
        active = manifest["dsh"]["profile"]["bundles"]
        owned = projection(state)
        for name in NAMES.values():
            expected = owned.get(name)
            actual = link_target(self.profile / "node_modules" / name)
            if (actual != expected or deps.get(name) != (link_spec(expected, self.profile) if expected else None)
                    or active.count(name) != int(name in enabled_names(state))):
                raise ValueError(f"Unmanaged or externally changed registration: {name}. "
                                 "Use a separate --home, or resolve the existing registration first.")

    def prepare(self, old, new):
        raw = self.manifest.read_bytes()
        manifest = json.loads(raw.decode("utf-8-sig"))
        self.check(old, manifest)
        deps = manifest.setdefault("dependencies", {})
        active = manifest["dsh"]["profile"]["bundles"]
        active[:] = [name for name in active if name not in NAMES.values()]
        active.extend(enabled_names(new))
        for name in projection(old):
            del deps[name]
        for name, target in projection(new).items():
            deps[name] = link_spec(target, self.profile)
        tx = {"before": old, "after": new, "previous": base64.b64encode(raw).decode(),
              "next": base64.b64encode(json_bytes(manifest)).decode()}
        lock = self.profile / "pnpm-lock.yaml"
        if lock.is_file():
            previous = lock.read_bytes()
            def specs(state):
                return {name: link_spec(target, self.profile) for name, target in projection(state).items()}
            following = updated_lock((new or old)["host"], previous, specs(old), specs(new))
            tx["previousLock"] = base64.b64encode(previous).decode()
            tx["nextLock"] = base64.b64encode(following).decode()
        return tx

    def apply(self, tx, forward):
        old, new = tx["before"], tx["after"]
        source, target = (old, new) if forward else (new, old)
        source_links, target_links = projection(source), projection(target)
        before, after = (base64.b64decode(tx[key]) for key in ("previous", "next"))
        if self.manifest.read_bytes() not in (before, after):
            raise ValueError(f"Profile changed during transaction. Review backup in {self.pending} before recovery.")
        if self.state() not in (old, new):
            raise ValueError("Installation state changed during transaction.")
        lock = self.profile / "pnpm-lock.yaml"
        if "previousLock" in tx:
            lock_before, lock_after = (base64.b64decode(tx[key]) for key in ("previousLock", "nextLock"))
            if not lock.is_file() or lock.read_bytes() not in (lock_before, lock_after):
                raise ValueError("Profile lockfile changed during transaction; inspect the local backup.")
        links = {}
        for name in source_links.keys() | target_links.keys():
            path = self.profile / "node_modules" / name
            current = link_target(path)
            if current not in (None, source_links.get(name), target_links.get(name)):
                raise ValueError(f"Refusing to replace another package at {path}")
            links[name] = (path, current)
        for name, (path, current) in links.items():
            desired = target_links.get(name)
            if current == desired:
                continue
            if current is not None:
                if path.is_symlink():
                    path.unlink()
                else:
                    path.rmdir()  # Remove this verified directory junction only.
            if desired:
                junction(path, desired)
        atomic(self.manifest, after if forward else before)
        if "previousLock" in tx:
            atomic(lock, lock_after if forward else lock_before)
        if target is None:
            self.state_path.unlink(missing_ok=True)
        else:
            atomic(self.state_path, json_bytes(target))

    def commit(self, tx, verify):
        record = json_bytes(tx)
        backup = self.store / "backups" / (uuid.uuid4().hex + ".json")
        atomic(backup, record)
        atomic(self.pending, record)
        try:
            self.apply(tx, True)
            verify()
        except BaseException:
            self.apply(tx, False)
            self.pending.unlink()
            raise
        atomic(self.store / "last-backup.txt", backup.name.encode())
        self.pending.unlink()

    def recover(self):
        if self.pending.exists():
            self.apply(read_json(self.pending), False)
            self.pending.unlink()
            print("Recovered the previous web profile and installation.")

    def rollback(self, verify):
        record = (self.store / "last-backup.txt").read_text()
        tx = read_json(self.store / "backups" / Path(record).name)
        if self.state() != tx["after"]:
            raise ValueError("Backup does not describe the current installation.")
        # Merge the previous owned links into today's profile, preserving unrelated edits.
        self.commit(self.prepare(tx["after"], tx["before"]), verify)
