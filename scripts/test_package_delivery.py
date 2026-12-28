"""Packaging regression checks: preservation, repeated updates and atomic failure."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from package_delivery import WORD_FILES, package, checked_members


def archive_bytes(payload):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
    return stream.getvalue()


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.base = self.root / 'base.zip'
        self.word = self.root / 'word'
        self.word.mkdir()
        self.payload = archive_bytes({'code.py': b'print(1)\n'})
        self.base.write_bytes(archive_bytes({
            'START_HERE.md': b'# Project\nCurrent revision: `old`\n',
            'FINAL_DELIVERY_CHECKS.json': json.dumps({'code_commit': 'old', 'files_sha256': {
                'PAPER-1-code-release.zip': hashlib.sha256(self.payload).hexdigest()}}).encode(),
            'PAPER-1-code-release.zip': self.payload,
            'research.zip': archive_bytes({'results.csv': b'value\n1\n'})}))
        for name in WORD_FILES:
            data = archive_bytes({'word/document.xml': b'<document/>'}) if name.endswith('.docx') else b'{}'
            (self.word / name).write_bytes(data)
        hashes = {Path(n).stem: {'sha256': hashlib.sha256((self.word / n).read_bytes()).hexdigest()}
                  for n in WORD_FILES if n.endswith('.docx')}
        (self.word / 'WORD_CONTENT_CHECKS.json').write_text(json.dumps(hashes), encoding='utf-8')

    def test_repeat_preserves_packages_and_does_not_duplicate_guide(self):
        before = checked_members(self.base)
        package(self.base, self.word, self.base)
        package(self.base, self.word, self.base)
        after = checked_members(self.base)
        self.assertEqual(after['research.zip'], before['research.zip'])
        self.assertEqual(after['PAPER-1-code-release.zip'], self.payload)
        self.assertEqual(after['START_HERE.md'].count(b'## Editable Word versions'), 1)
        self.assertEqual(sum(n.startswith('word-editing/') for n in after), 5)

    def test_missing_or_changed_word_file_leaves_existing_output_untouched(self):
        previous = self.base.read_bytes()
        (self.word / WORD_FILES[0]).write_bytes(archive_bytes({'changed': b'data'}))
        with self.assertRaises(ValueError):
            package(self.base, self.word, self.base)
        self.assertEqual(self.base.read_bytes(), previous)
        (self.word / WORD_FILES[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            package(self.base, self.word, self.base)
        self.assertEqual(self.base.read_bytes(), previous)

    def test_code_update_refreshes_hash_and_clears_previous_ci_claim(self):
        replacement = self.root / 'code.zip'
        replacement.write_bytes(archive_bytes({'new.py': b'pass\n'}))
        package(self.base, self.word, self.base, replacement, 'new-commit')
        members = checked_members(self.base)
        checks = json.loads(members['FINAL_DELIVERY_CHECKS.json'])
        self.assertEqual(checks['code_commit'], 'new-commit')
        self.assertIn(b'Current revision: `new-commit`', members['START_HERE.md'])
        self.assertIsNone(checks['github_checks'])
        self.assertEqual(checks['files_sha256']['PAPER-1-code-release.zip'],
                         hashlib.sha256(replacement.read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
