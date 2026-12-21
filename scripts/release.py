"""Build an isolated release directory or verify an existing one."""
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from .catalog import metadata, require, sha


def inspect_sources(models):
    for m in models:
        digest = hashlib.sha256()
        size = 0
        with urllib.request.urlopen(m['source'], timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
        require(size, 'empty upstream file')
        print(m['id'], m['source'], size, digest.hexdigest())
        require(not m['source_sha256'] or digest.hexdigest() == m['source_sha256'], 'pin mismatch')


def build(models, fetch):
    from . import inference
    output = Path('dist')
    require(not output.exists(), 'move the previous dist first')
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        stage = Path(tmp) / 'assets'
        stage.mkdir()
        for m in models:
            filename = m['id'] + '.pth' if m['architecture'] == 'SPAN' else m['source'].split('/')[-1]
            source = Path('weights') / filename
            if fetch:
                source = Path(tmp) / source.name
                with urllib.request.urlopen(m['source'], timeout=120) as response, source.open('xb') as f:
                    shutil.copyfileobj(response, f)
            require(sha(source) == m['source_sha256'], f'checkpoint mismatch: {source}')
            target = stage / m['file']
            reference = None
            if m['architecture'] != 'RealPLKSR':
                reference = inference.export(m, source, target)
            else:
                shutil.copyfile(source, target)
            inference.check(m, target, reference)
        require({p.name for p in stage.iterdir()} == {m['file'] for m in models}, 'unexpected sidecars')
        for name, data in metadata(models, stage).items():
            (stage / name).write_bytes(data)
        stage.rename(output)


def verify(models, repo=None, tag=None, folder=Path('dist'), run=None):
    expected = metadata(models, folder, repo, tag)
    if run:
        expected.update(report(models, folder, run, expected))
    require({p.name for p in folder.iterdir()} == set(expected) | {m['file'] for m in models}, 'asset set')
    for name, data in expected.items():
        path = folder / name
        require(not path.is_symlink() and path.read_bytes() == data, f'metadata mismatch: {path}')
    if run:
        return
    from . import inference
    for m in models:
        inference.check(m, folder / m['file'])


def report(models, folder, run, expected):
    recipes = [{k: v for k, v in m.items() if k not in ('status', 'reason', 'redistribution_review')}
               for m in models]
    data = {'build_run': run, 'cpu': ['linux', 'macos', 'windows'], 'recipes': recipes}
    result = {'validation-report.json': (json.dumps(data, sort_keys=True, indent=2)+'\n').encode()}
    names = set(expected) | {m['file'] for m in models}
    hashes = {name: sha(folder / name) for name in names}
    hashes['validation-report.json'] = hashlib.sha256(result['validation-report.json']).hexdigest()
    result['SHA256SUMS'] = ''.join(f'{hashes[n]}  {n}\n' for n in sorted(hashes)).encode()
    return result
