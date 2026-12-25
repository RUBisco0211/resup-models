"""Strict flat recipes and deterministic Rust release metadata."""
import hashlib
import json
import re
from pathlib import Path

import yaml

FIELDS = set('''id name category tags scale file architecture blocks opset precision input_name
output_name fixed_tile_size tile_overlap pad_multiple allow_coreml source source_sha256
license source_review artifact_review redistribution_review notice status reason'''.split())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(text):
    require(len(text) <= 32768, 'oversized recipe')
    for token in yaml.scan(text, Loader=yaml.SafeLoader):
        require(not isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken,
                                       yaml.tokens.TagToken, yaml.tokens.FlowMappingStartToken,
                                       yaml.tokens.FlowSequenceStartToken)), 'unsupported YAML feature')
    loader = yaml.SafeLoader(text)
    try:
        node = loader.get_single_node()
        require(isinstance(node, yaml.MappingNode), 'expected mapping')
        result = {}
        for key, val in node.value:
            require(isinstance(key, yaml.ScalarNode) and isinstance(val, yaml.ScalarNode), 'flat fields only')
            require(key.value in FIELDS and key.value not in result, f'unknown or duplicate: {key.value}')
            result[key.value] = loader.construct_object(val)
        require(result.keys() == FIELDS, f'missing {FIELDS - result.keys()}')
        return result
    finally:
        loader.dispose()


def validate(m):
    for k in ('scale', 'opset', 'fixed_tile_size', 'tile_overlap', 'pad_multiple'):
        require(type(m[k]) is int, k)
    for k in FIELDS - set('scale opset fixed_tile_size tile_overlap pad_multiple blocks allow_coreml'.split()):
        if m[k] is None and k in ('source', 'source_sha256', 'license', 'source_review',
                                   'artifact_review', 'redistribution_review', 'notice', 'reason'):
            continue
        require(type(m[k]) is str and m[k].strip() and m[k] == m[k].strip(), k)
    s, t, o, p = (m[k] for k in ('scale', 'fixed_tile_size', 'tile_overlap', 'pad_multiple'))
    require(s in (2, 4) and re.fullmatch(f'{s}x-[a-z0-9-]+', m['id']), 'scale/id')
    require(m['category'] in ('general', 'anime', 'sharp'), 'category')
    tags = m['tags'].split(',')
    require(1 <= len(tags) <= 5 and len(tags) == len(set(tags))
            and all(re.fullmatch(r'[a-z0-9-]+', tag) for tag in tags), 'tags')
    require(0 < t <= 1024 and p > 0 and t % p == 0 and 0 <= 2*o < t, 'tile geometry')
    require(s != 2 or p % 2 == 0, 'pixel unshuffle requires even input')
    require(m['opset'] == 17 and m['precision'] == 'fp32' and type(m['allow_coreml']) is bool, 'runtime policy')
    require(m['input_name'] != m['output_name'], 'tensor names')
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*\.onnx', m['file']), 'unsafe file')
    url, digest = m['source'], m['source_sha256']
    if digest is not None:
        require(url and re.fullmatch('[0-9a-f]{64}', digest) and len(set(digest)) > 1, 'source digest')
    arch = m['architecture']
    if arch == 'RRDBNet':
        anime = m['category'] == 'anime'
        require(m['category'] != 'sharp' and (not anime or s == 4), 'RRDB variant')
        require(type(m['blocks']) is int and m['blocks'] == (6 if anime else 23), 'blocks')
        stem = f'RealESRGAN_x{s}plus' + ('_anime_6B' if anime else '')
        require(m['id'] == f'{s}x-realesrgan-x{s}plus' + ('-anime-6b' if anime else ''), 'RRDB id')
        require(url and re.fullmatch(r'https://github\.com/xinntao/Real-ESRGAN/releases/download/v[0-9]+(?:\.[0-9]+){2,3}/' + stem + r'\.pth', url), 'official checkpoint required')
        require(m['license'] == 'BSD-3-Clause', 'review license')
    else:
        require(m['blocks'] is None and s == 4, 'architecture parameters')
        if arch == 'RealPLKSR':
            require(m['id'] == '4x-ultrasharp-v2-lite' and m['license'] == 'CC-BY-NC-SA-4.0', 'Lite policy')
            require(url and re.fullmatch(r'https://huggingface\.co/Kim2091/UltraSharpV2/resolve/[a-f0-9]{40}/4x-UltraSharpV2_Lite_fp32_op17\.onnx', url), 'author ONNX required')
        else:
            require(arch == 'SPAN' and m['id'] == '4x-nomos8k-span' and m['license'] == 'CC-BY-4.0', 'SPAN policy')
            require(url and re.fullmatch(r'https://drive\.usercontent\.google\.com/download\?id=[A-Za-z0-9_-]+&export=download&confirm=t', url), 'expected pinned Drive asset')
    if m['status'] == 'blocked':
        require(m['reason'], 'missing blocker')
    else:
        require(m['status'] in ('candidate', 'ready') and url and digest and m['license'], 'not pinned')
        reviews = ['source_review', 'artifact_review']
        if m['status'] == 'ready':
            require(m['reason'] is None, 'unresolved blocker')
            reviews.append('redistribution_review')
        for key in reviews:
            require(m[key] and re.fullmatch(r'https://[^\s]+', m[key]), key)
        require(m['notice'] and len(m['notice']) >= 40, 'include full distribution notice')


def catalog(root=Path('models')):
    entries, files = {}, set()
    for path in sorted(root.iterdir()):
        require(path.suffix == '.yaml' and path.is_file() and not path.is_symlink(), str(path))
        try:
            m = parse(path.read_text(encoding='utf8'))
            validate(m)
            require(m['id'] not in entries, 'duplicate id')
            require(m['file'].lower() not in files, 'duplicate file')
            entries[m['id']] = m
            files.add(m['file'].lower())
        except (ValueError, yaml.YAMLError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
    require(entries, 'empty catalog')
    return entries


def select(entries, ids, stage='release'):
    keys = ids.split(',')
    require(len(keys) == len(set(keys)), 'duplicate selection')
    for k in keys:
        require(k in entries, f'unknown model: {k}')
        m = entries[k]
        validate(m)
        allowed = {'inspect': bool(m['source']), 'build': m['status'] in ('candidate', 'ready'),
                   'release': m['status'] == 'ready'}
        require(allowed[stage], f"{k}: {m['reason'] or 'not cleared for ' + stage}")
    return [entries[k] for k in sorted(keys)]


def sha(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size, f'missing or empty: {path}')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def base_url(repo, tag):
    require(re.fullmatch(r'[A-Za-z0-9-]+/[A-Za-z0-9_-][A-Za-z0-9_.-]*', repo), 'owner/repo required')
    require(re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+', tag), 'fixed vX.Y.Z required')
    return f'https://github.com/{repo}/releases/download/{tag}/'


def metadata(models, folder, repo=None, tag=None):
    local = repo is None and tag is None
    base = '' if local else base_url(repo, tag)
    rows, notices = [], []
    for m in sorted(models, key=lambda item: item['id']):
        validate(m)
        require(m['status'] == 'ready' or (local and m['status'] == 'candidate'), 'blocked')
        row = {k: m[k] for k in ('id', 'name', 'category', 'scale', 'file')}
        row['tags'] = m['tags'].split(',')
        digest = sha(folder / m['file'])
        if m['architecture'] == 'RealPLKSR':
            require(digest == m['source_sha256'], 'author ONNX changed')
        row.update(url='' if local else base + m['file'],
                   source_url=m['source_review'],
                   license=m['license'],
                   sha256=digest,
                   input=dict(color_order='RGB', norm_min=0.0, norm_max=1.0,
                              **{k: m[k] for k in ('pad_multiple', 'fixed_tile_size', 'tile_overlap')}),
                   runtime={k: m[k] for k in ('precision', 'allow_coreml', 'input_name', 'output_name')})
        rows.append(row)
        notices.append(f"{m['name']} ({m['id']})\nSource: {m['source']}\n"
                       f"Source SHA-256: {m['source_sha256']}\nONNX SHA-256: {digest}\n"
                       f"Upstream license label: {m['license']}\n{m['notice']}")
    require(rows, 'empty release')
    if any(m['license'] == 'BSD-3-Clause' for m in models):
        license_file = Path(__file__).resolve().parents[1] / 'licenses' / 'Real-ESRGAN.txt'
        notices.append(license_file.read_text(encoding='utf8').rstrip())
    return {'manifest.json': (json.dumps(rows, indent=2, ensure_ascii=False)+'\n').encode(),
            'NOTICES.txt': ('\n\n'.join(notices)+'\n').encode()}
