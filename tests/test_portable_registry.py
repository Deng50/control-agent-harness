"""Exercise the Windows installer transaction, including a process exit between publication steps."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "delivery"))
from control_profile import Registry, atomic, json_bytes, read_json
from manage import bind_paths, extract


@unittest.skipUnless(os.name == "nt", "Windows directory junctions")
class ProfileTransactions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        home = Path(self.tmp.name)
        self.reg = Registry(home)
        self.root = home / "versions/中文's space"
        for folder in ("harness-plugin", "plugins/model"):
            (self.root / folder).mkdir(parents=True)
        self.raw = b'{"dsh":{"profile":{"bundles":["user.bundle"]}},"dependencies":{"user.bundle":"1"},"user":"keep"}'
        atomic(self.reg.manifest, self.raw)
        self.state = dict(root=str(self.root), installed=["model"], enabled=["model"])

    def test_commit_recovery_rollback_and_external_edit(self):
        tx = self.reg.prepare(None, self.state)
        with self.assertRaisesRegex(ValueError, "test probe"):
            self.reg.commit(tx, lambda: (_ for _ in ()).throw(ValueError("test probe")))
        self.assertEqual(self.reg.manifest.read_bytes(), self.raw)
        atomic(self.reg.pending, json_bytes(tx))
        self.reg.apply(tx, True)
        Registry(self.reg.store.parent).recover()
        self.assertEqual(self.reg.manifest.read_bytes(), self.raw)
        self.reg.commit(tx, lambda: None)
        manifest = read_json(self.reg.manifest)
        manifest["new"] = "after installation"
        atomic(self.reg.manifest, json_bytes(manifest))
        self.reg.rollback(lambda: None)
        expected = read_json(self.reg.manifest)
        self.assertEqual(expected["new"], "after installation")
        self.assertEqual(expected["dependencies"], {"user.bundle": "1"})
        self.assertEqual(expected["dsh"]["profile"]["bundles"], ["user.bundle"])

    def test_foreign_package_not_replaced(self):
        occupied = self.reg.profile / "node_modules/@control-engineering/harness-bundle"
        occupied.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "unmanaged"):
            self.reg.prepare(None, self.state)
        self.assertTrue(occupied.is_dir())

    def test_archive_boundaries_and_path_binding(self):
        archive = self.root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as output:
            output.writestr("../outside", "no")
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            extract(archive, self.root, set())
        patch = self.root / "patch.yml"
        patch.write_text('root: !!js "process.env.CONTROL_CODE_ROOT"\n'
                         'skills: !!js "process.env.CONTROL_CODE_ROOT + \'/skills\'"\n', encoding="utf-8")
        bind_paths(patch, self.root)
        self.assertIn(self.root.as_posix() + "/skills", patch.read_text(encoding="utf-8"))
