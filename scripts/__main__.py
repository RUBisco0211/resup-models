"""ResUp model catalog, conversion and release commands."""
import argparse
from pathlib import Path

from .assemble import assemble
from .catalog import catalog, metadata, require, select, sha
from .release import build, inspect_sources, report, verify


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('lint')
    commands.add_parser('assemble', help='Combine tested candidates locally').add_argument(
        'folders', nargs='+', type=Path)
    for name in ('inspect', 'plan', 'build', 'verify', 'package', 'promote'):
        sub = commands.add_parser(name)
        sub.add_argument('--ids', required=True)
        if name == 'plan':
            sub.add_argument('--public', action='store_true', help='Require distribution approval before upload')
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
    if cmd == 'assemble':
        assemble(entries, args.folders, Path('dist'))
        return
    if cmd == 'lint':
        for k, m in sorted(entries.items()):
            print(k, m['status'], m['reason'] or '')
        return
    stage = {'inspect': 'inspect', 'promote': 'release'}.get(cmd, 'build')
    if cmd == 'plan' and args.public:
        stage = 'release'
    models = select(entries, args.ids, stage)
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
