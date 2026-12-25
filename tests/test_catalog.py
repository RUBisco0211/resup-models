import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from scripts.catalog import catalog, metadata, parse, select, validate
from scripts.release import verify, report


class CatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = Path('models/2x-realesrgan-x2plus.yaml').read_text()
        self.entries = catalog()
        self.models = []
        for key in ('4x-realesrgan-x4plus', '2x-realesrgan-x2plus'):
            m = dict(self.entries[key], status='ready', reason=None,
                     source_sha256=hashlib.sha256(b'fixture checkpoint').hexdigest(),
                     source_review='https://example.invalid/source', artifact_review='https://example.invalid/storage',
                     redistribution_review='https://example.invalid/rights',
                     notice='Synthetic metadata fixture only; no real license grant.')
            self.models.append(parse(yaml.safe_dump(m)))
            (self.root / m['file']).write_bytes(key.encode())
        self.x2 = self.models[1]
        self.args = (self.root, 'example/resup-models', 'v1.0.0')

    def test_manifest(self):
        files = metadata(self.models, *self.args)
        self.assertEqual(files, metadata(self.models[::-1], *self.args))
        rows = json.loads(files['manifest.json'])
        self.assertEqual([r['id'] for r in rows], sorted(m['id'] for m in self.models))
        row = rows[0]
        self.assertEqual(set(row), set('id name category tags scale file url source_url license sha256 input runtime'.split()))
        self.assertEqual(row['source_url'], 'https://example.invalid/source')
        self.assertEqual(row['license'], self.x2['license'])
        self.assertEqual(row['tags'], self.x2['tags'].split(','))
        self.assertEqual(row['sha256'], hashlib.sha256(row['id'].encode()).hexdigest())
        self.assertNotEqual(row['sha256'], self.x2['source_sha256'])
        self.assertEqual(row['input']['pad_multiple'], 2)
        self.assertIs(row['runtime']['allow_coreml'], self.x2['allow_coreml'])
        self.assertEqual(row['url'], 'https://github.com/example/resup-models/releases/download/v1.0.0/'+row['file'])
        for name, data in files.items():
            (self.root / name).write_bytes(data)
        (self.root / row['file']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            verify(self.models, *self.args[1:], folder=self.root)

    def test_reject_missing_and_empty(self):
        path = self.root / self.x2['file']
        path.write_bytes(b'')
        with self.assertRaises(ValueError):
            metadata(self.models, *self.args)
        path.unlink()
        with self.assertRaises(ValueError):
            metadata(self.models, *self.args)

    def test_yaml(self):
        for extra in ('scale: 2', 'typo: 1', 'name: !!python/object:os.system {}', 'name: &x foo'):
            with self.assertRaises(ValueError):
                parse(self.source + extra)

    def test_duplicate(self):
        recipes = self.root / 'recipes'
        recipes.mkdir()
        for name in ('a.yaml', 'b.yaml'):
            (recipes / name).write_text(self.source)
        with self.assertRaisesRegex(ValueError, 'duplicate id'):
            catalog(recipes)

    def test_invalid(self):
        for key, value in [('blocks', 6), ('blocks', 23.0), ('pad_multiple', 1), ('opset', 18),
                           ('tags', ''), ('tags', 'Photo'), ('tags', 'photo,photo'),
                           ('fixed_tile_size', 511), ('tile_overlap', 256), ('tile_overlap', True),
                           ('allow_coreml', 1), ('source', 'https://example.invalid/latest'),
                           ('file', '../a.onnx'), ('source_sha256', None), ('source_review', None),
                           ('redistribution_review', None), ('notice', None), ('license', None)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(dict(self.x2, **{key: value}))
        with self.assertRaises(ValueError):
            metadata(self.models, *self.args[:2], 'latest')

    def test_selection(self):
        key = self.x2['id']
        self.entries[key] = self.x2
        blocked = '4x-nomos8k-span'
        self.entries[blocked]['status'] = 'blocked'
        self.assertEqual(select(self.entries, key), [self.x2])
        for ids in ('', 'unknown', key+','+key, key+','+blocked):
            with self.assertRaises(ValueError):
                select(self.entries, ids)

    def test_stages(self):
        key = self.x2['id']
        self.entries[key] = dict(self.x2, status='blocked', reason='unverified', source_sha256=None)
        select(self.entries, key, 'inspect')
        with self.assertRaises(ValueError):
            select(self.entries, key, 'build')
        self.entries[key] = dict(self.x2, status='candidate', redistribution_review=None)
        select(self.entries, key, 'build')
        with self.assertRaises(ValueError):
            select(self.entries, key, 'release')
        with self.assertRaises(ValueError):
            validate(dict(self.entries[key], artifact_review=None))

    def test_candidate_binding(self):
        candidate = [dict(m, status='candidate', redistribution_review=None) for m in self.models]
        files = metadata(candidate, self.root)
        self.assertEqual(json.loads(files['manifest.json'])[0]['url'], '')
        for name, data in files.items():
            (self.root / name).write_bytes(data)
        for name, data in report(candidate, self.root, '42', files).items():
            (self.root / name).write_bytes(data)
        verify(self.models, folder=self.root, run='42')
        with self.assertRaises(ValueError):
            verify(self.models, folder=self.root, run='43')
        (self.root / self.x2['file']).write_bytes(b'changed')
        with self.assertRaises(ValueError):
            verify(self.models, folder=self.root, run='42')

    def test_local_bundle(self):
        from scripts.assemble import assemble
        folder = self.root / 'candidate'
        folder.mkdir()
        m = self.x2
        (folder / m['file']).write_bytes(b'fixture')
        files = metadata([m], folder)
        for name, data in files.items():
            (folder / name).write_bytes(data)
        for name, data in report([m], folder, '42', files).items():
            (folder / name).write_bytes(data)
        out = self.root / 'dist'
        entries = {m['id']: dict(m, allow_coreml=False)}
        assemble(entries, [folder], out)
        row, = json.loads((out / 'manifest.json').read_bytes())
        self.assertFalse(row['runtime']['allow_coreml'])
        self.assertEqual(row['url'], '')
        self.assertIn('Xintao Wang', (out / 'NOTICES.txt').read_text())
        with self.assertRaises(ValueError):
            assemble(entries, [folder, folder], self.root / 'duplicate')
        (folder / m['file']).write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            assemble(entries, [folder], self.root / 'invalid')

    def test_author_bytes(self):
        lite = dict(self.entries['4x-ultrasharp-v2-lite'])
        for key in ('status', 'reason', 'source_review', 'artifact_review', 'redistribution_review', 'notice'):
            lite[key] = self.x2[key]
        (self.root / lite['file']).write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'changed'):
            metadata([lite], *self.args)
