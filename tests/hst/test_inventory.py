import hashlib
import tempfile
import unittest
from pathlib import Path

from telescopes.hst.folder import Folder
from telescopes.hst.inventory import check


class InventoryTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.manifest = self.root / "inputs.csv"
        self.data = self.root / "sample.fits"
        self.data.write_bytes(b"abcd")
        self.heading = "path,bytes,sha256\n"
        self.row = f"sample.fits,4,{hashlib.sha256(b'abcd').hexdigest()}\n"
        self.manifest.write_text(self.heading + self.row)

    def verify(self):
        return list(check(self.root, self.manifest, hashes=True))

    def test_valid(self):
        self.assertEqual(self.verify()[0]["path"], self.data.name)

    def test_wrong_size(self):
        self.data.write_bytes(b"abc")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.verify()

    def test_same_size_wrong_content(self):
        self.data.write_bytes(b"dcba")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.verify()

    def test_unusable_manifests(self):
        for rows in ("", self.row * 2, "../outside,4,0\n"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.manifest.write_text(self.heading + rows)
                self.verify()


class FolderTest(unittest.TestCase):
    def test_new_files_hide_earlier_ones_and_never_replace_them(self):
        with tempfile.TemporaryDirectory() as root:
            new, old = Path(root) / "new", Path(root) / "old"
            old.mkdir()
            for name in ("a.txt", "b.txt"):
                (old / name).write_text("old")
            folder = Folder(new, old)
            self.assertEqual(folder / "a.txt", old / "a.txt")
            folder.new("a.txt").write_text("new")
            self.assertEqual((folder / "a.txt").read_text(), "new")
            self.assertEqual((old / "a.txt").read_text(), "old")
            self.assertEqual(folder.glob("*.txt"), [new / "a.txt", old / "b.txt"])
            self.assertEqual(folder / "c.txt", new / "c.txt")
