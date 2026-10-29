"""Verify distributed file integrity and result matrices using only the stdlib."""
import ast
import hashlib
import json
from pathlib import Path
import summarize

ROOT=Path(__file__).resolve().parent


def main():
    manifest=json.loads((ROOT/'provenance/files.sha256.json').read_text(encoding='utf-8'))
    for name,entry in manifest.items():
        file=(ROOT/name).resolve()
        if ROOT not in file.parents:
            raise ValueError('Manifest path escapes repository: '+name)
        if not file.is_file():raise FileNotFoundError(name)
        content=file.read_bytes()
        if len(content)!=entry['bytes'] or hashlib.sha256(content).hexdigest()!=entry['sha256']:
            raise ValueError('File differs from release manifest: '+name)
        if file.suffix=='.py':ast.parse(content.decode('utf-8'),filename=name)
    print(json.dumps(dict(files_verified=len(manifest),**summarize.validate()),indent=2))


if __name__=='__main__':
    main()
