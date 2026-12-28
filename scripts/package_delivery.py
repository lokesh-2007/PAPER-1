"""Add editable Word deliverables to an existing complete project ZIP.

No manuscript is uploaded. Inputs remain local; source archives are preserved
unless an updated code archive is explicitly supplied.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

WORD_FILES = (
    'PAPER_IEEE_REFERENCE_STYLE_EDITABLE.docx',
    'SUPPLEMENT_EDITABLE.docx',
    'READ_ME.txt',
    'WORD_FORMATTING_NOTES.json',
    'WORD_CONTENT_CHECKS.json',
)
SECTION = '''## Editable Word versions

The `word-editing/` folder contains the editable article and separate supplement.
Open `READ_ME.txt` in that folder for formatting notes. Text, tables, references
and equations are editable; research plots are embedded images. The article
follows the user-supplied IEEE conference reference layout, separately from the
Sensors Journal PDF/source package. Author details remain pending; edits can
change pagination. Existing scientific limitations still apply.
'''


def checked_members(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed')
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate archive entries')
        return {name: archive.read(name) for name in names}


def check_nested(members):
    for name, data in members.items():
        if name.lower().endswith(('.zip', '.docx')):
            checked_members(io.BytesIO(data))


def package(base, word_dir, output, code_archive=None, code_commit=None):
    if code_commit and code_archive is None:
        raise ValueError('A code commit requires its corresponding code archive')
    original = checked_members(base)
    check_nested(original)
    checks = json.loads(original['FINAL_DELIVERY_CHECKS.json'])
    for name, digest in checks.get('files_sha256', {}).items():
        if hashlib.sha256(original[name]).hexdigest() != digest:
            raise ValueError('Input checksum mismatch: ' + name)
    additions = {'word-editing/' + n: (word_dir / n).read_bytes() for n in WORD_FILES}
    check_nested(additions)
    word_checks = json.loads(additions['word-editing/WORD_CONTENT_CHECKS.json'])
    for stem in ('PAPER_IEEE_REFERENCE_STYLE_EDITABLE', 'SUPPLEMENT_EDITABLE'):
        expected = word_checks[stem]['sha256']
        if hashlib.sha256(additions['word-editing/' + stem + '.docx']).hexdigest() != expected:
            raise ValueError('Word content-check hash mismatch: ' + stem)
    members = {n: b for n, b in original.items() if not n.startswith('word-editing/')}
    checks['files_sha256'] = {n: h for n, h in checks.get('files_sha256', {}).items()
                              if not n.startswith('word-editing/')}
    if code_archive is not None:
        checked_members(code_archive)
        members['PAPER-1-code-release.zip'] = code_archive.read_bytes()
        checks['files_sha256']['PAPER-1-code-release.zip'] = hashlib.sha256(
            members['PAPER-1-code-release.zip']).hexdigest()
    if code_commit:
        checks['code_commit'] = code_commit
        # A previous commit's CI success does not certify this revision.
        checks['github_checks'] = None
        checks['github_checks_observed_status'] = 'Not checked for this code revision'
    checks.update(editable_word_files_included=True,
                  editable_word_folder='word-editing/',
                  word_document_checks=word_checks,
                  word_format='Separate IEEE conference-style editing version; Sensors Journal package unchanged')
    for name, data in additions.items():
        checks['files_sha256'][name] = hashlib.sha256(data).hexdigest()
    start = members['START_HERE.md'].decode('utf-8')
    if code_commit:
        start = re.sub(r'(?m)^Current revision: `[^`]+`',
                       'Current revision: `' + code_commit + '`', start)
    start = re.sub(r'(?ms)^## Editable Word versions\s*\n.*?(?=^## |\Z)', '', start)
    members['START_HERE.md'] = (start.rstrip() + '\n\n' + SECTION).encode('utf-8')
    members['FINAL_DELIVERY_CHECKS.json'] = (json.dumps(checks, indent=2) + '\n').encode('utf-8')
    members.update(additions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.zip', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        saved = checked_members(temporary)
        if saved != members:
            raise ValueError('Written archive differs from requested contents')
        check_nested(saved)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {'output': str(output), 'bytes': output.stat().st_size,
            'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
            'entries': len(members), 'integrity_verified': True,
            'code_commit': checks.get('code_commit')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Existing complete project ZIP')
    parser.add_argument('--word-dir', type=Path, required=True, help='Directory containing the five reviewed Word deliverables')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--code-archive', type=Path)
    parser.add_argument('--code-commit')
    args = parser.parse_args()
    print(json.dumps(package(args.base, args.word_dir, args.output,
                             args.code_archive, args.code_commit), indent=2))


if __name__ == '__main__':
    main()
