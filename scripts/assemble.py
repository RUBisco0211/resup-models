"""Combine locally tested candidate folders. Never create a publishable release."""
import json
import shutil
import tempfile
from pathlib import Path

from .catalog import metadata, require, select, sha


def assemble(entries, folders, output):
    require(not output.exists(), f'move {output} first')
    models = select(entries, ','.join(entries), 'build')
    pending = {m['id']: m for m in models}
    origins = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        for folder in folders:
            sums = folder / 'SHA256SUMS'
            fingerprint = sha(sums)
            expected = {}
            for line in sums.read_text(encoding='utf8').splitlines():
                digest, name = line.split('  ', 1)
                require(name not in expected, 'duplicate checksum')
                expected[name] = digest
            names = {'manifest.json', 'validation-report.json', 'NOTICES.txt'}
            for name in names:
                require(sha(folder / name) == expected.get(name), f'bad {name}')
            report = json.loads((folder / 'validation-report.json').read_bytes())
            rows = json.loads((folder / 'manifest.json').read_bytes())
            recipes = report['recipes']
            require(rows and len(rows) == len(recipes), 'invalid candidate')
            for old, row in zip(recipes, rows):
                key = row['id']
                require(key in pending, f'duplicate or unexpected model: {key}')
                m = pending.pop(key)
                for field in m.keys() - {'status', 'reason', 'redistribution_review', 'allow_coreml', 'notice', 'tags'}:
                    require(old[field] == m[field], f'{key}: changed {field}')
                name = m['file']
                names.add(name)
                require(row['file'] == name and sha(folder / name) == row['sha256'] == expected.get(name), name)
                shutil.copyfile(folder / name, stage / name)
                require(sha(stage / name) == row['sha256'], 'copy mismatch')
                origins[key] = dict(run=report['build_run'], candidate_fingerprint=fingerprint,
                                    file=name, bytes=(stage / name).stat().st_size, sha256=row['sha256'])
            require(names == expected.keys(), 'unexpected checksum set')
        require(not pending, f'missing candidates: {sorted(pending)}')
        for name, data in metadata(models, stage).items():
            (stage / name).write_bytes(data)
        (stage / 'inventory.json').write_bytes((json.dumps(origins, indent=2, sort_keys=True)+'\n').encode())
        lines = [f'{sha(p)}  {p.name}\n' for p in sorted(stage.iterdir())]
        (stage / 'SHA256SUMS').write_bytes(''.join(lines).encode())
        stage.rename(output)
