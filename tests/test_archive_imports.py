"""Archive selection must survive discovery order and failed test setup."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .archive_imports import archived_scripts
else:
    from archive_imports import archived_scripts


class ArchiveIsolationTests(unittest.TestCase):
    def test_restore_after_exception_and_switch_snapshots(self):
        import scripts.aia72_continue_contract as original
        with TemporaryDirectory() as tmp:
            for version in (1, 2):
                bundle = Path(tmp) / str(version)
                source = bundle / "scripts" / "aia72_continue_contract.py"
                source.parent.mkdir(parents=True)
                source.write_text(f"version = {version}\n")
                with self.assertRaisesRegex(RuntimeError, "setup failed"):
                    with archived_scripts(bundle):
                        import scripts.aia72_continue_contract as snapshot
                        self.assertEqual(snapshot.version, version)
                        raise RuntimeError("setup failed")
                import scripts.aia72_continue_contract as restored
                self.assertIs(restored, original)
