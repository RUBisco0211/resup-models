"""Build an isolated release directory or verify an existing one."""
import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

from catalog import catalog, metadata, require, select, sha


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
    import inference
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
    import inference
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


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('lint')
    for name in ('inspect', 'plan', 'build', 'verify', 'package', 'promote'):
        sub = commands.add_parser(name)
        sub.add_argument('--ids', required=True)
        if name == 'build':
            sub.add_argument('--fetch', action='store_true')
        if name in ('package', 'promote'):
            sub.add_argument('--run', required=True)
        if name == 'promote':
            for key in ('repo', 'tag', 'checksum'):
                sub.add_argument('--'+key, required=True)
    args = parser.parse_args()
    entries = catalog()
    cmd = args.command
    if cmd == 'lint':
        for k, m in sorted(entries.items()):
            print(k, m['status'], m['reason'] or '')
        return
    models = select(entries, args.ids, {'inspect': 'inspect', 'promote': 'release'}.get(cmd, 'build'))
    folder = Path('dist')
    if cmd == 'inspect':
        inspect_sources(models)
    elif cmd == 'plan':
        print('torch=' + str(any(m['architecture'] != 'RealPLKSR' for m in models)).lower())
        print('span=' + str(any(m['architecture'] == 'SPAN' for m in models)).lower())
    elif cmd == 'build':
        build(models, args.fetch)
    elif cmd == 'verify':
        verify(models)
    elif cmd == 'package':
        for name, data in report(models, folder, args.run, metadata(models, folder)).items():
            (folder / name).write_bytes(data)
        verify(models, run=args.run)
        print('Candidate fingerprint:', sha(folder / 'SHA256SUMS'))
    else:
        require(args.run.isdecimal() and sha(folder / 'SHA256SUMS') == args.checksum, 'wrong candidate')
        verify(models, run=args.run)
        files = metadata(models, folder, args.repo, args.tag)
        (folder / 'manifest.json').write_bytes(files['manifest.json'])
        (folder / 'SHA256SUMS').unlink()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
