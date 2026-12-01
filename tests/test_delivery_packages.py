"""Resource and archive checks for each installable combination of control roles."""
import hashlib
import itertools
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from control_harness.library import ControlLibrary, RESOURCE_FIELDS, ROLES
from delivery.build_delivery import LIB, SKILLS, audit_member, finalize, resource_packages


class PortableResources(unittest.TestCase):
    def test_disjoint_packages_and_each_installed_subset(self):
        packages = resource_packages()
        names = [n for members in packages.values() for n in members]
        self.assertEqual(len(names), len(set(names)))
        for members in packages.values():
            for name, data in members.items():
                audit_member(name, data)
        scratch = ROOT / "test-output"
        scratch.mkdir(exist_ok=True)
        for count in range(1, 4):
            for roles in itertools.combinations(SKILLS, count):
                with self.subTest(roles=roles), TemporaryDirectory(dir=scratch) as temp:
                    root = Path(temp)
                    for key in ("core", *roles):
                        for name, data in packages[key].items():
                            file = root / name
                            file.parent.mkdir(exist_ok=True, parents=True)
                            file.write_bytes(data)
                    finalize(root, roles)
                    library = ControlLibrary(root / LIB)
                    routes = library._routes()
                    self.assertEqual({ROLES[row["role"]] for row in routes}, set(roles))
                    for row in routes:
                        for field in RESOURCE_FIELDS:
                            target = row[field]
                            self.assertEqual(library.read(target, length=8)["sha256"],
                                             hashlib.sha256((root / LIB / target).read_bytes()).hexdigest())
                    for role in roles:
                        self.assertTrue(library.search(SKILLS[role], role)["matches"])
                    # A registration must fail before binding if an installed resource changed.
                    (root / LIB / routes[0]["case"]).write_bytes(b"altered")
                    with self.assertRaisesRegex(ValueError, "integrity check"):
                        finalize(root, roles)


if __name__ == "__main__":
    unittest.main()
