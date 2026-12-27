"""CPU-only regression test for recovering the archived source."""
import tempfile
import unittest
from pathlib import Path
from amazon_campaign import verify_source
from prepare_amazon import ensure_source
from runtime import runtime_env, check_amazon_import


class RecoveryTest(unittest.TestCase):
    def test_source_and_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = ensure_source(Path(tmp) / "source")
            self.assertEqual(verify_source(source), source / "dyhucog")
            self.assertEqual(ensure_source(source), source)
            check_amazon_import(source, runtime_env(source))
            module = source / "dyhucog/native/training.py"
            module.write_bytes(module.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                ensure_source(source)


if __name__ == "__main__":
    unittest.main()
