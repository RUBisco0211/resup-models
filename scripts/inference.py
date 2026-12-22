"""CPU conversion and checks. Heavy dependencies are optional for catalog work."""
import numpy as np
import onnx
import onnxruntime as ort

from .catalog import require


def sample(m):
    t = m['fixed_tile_size']
    return np.random.default_rng(42).random((1, 3, t, t), dtype=np.float32)


def span_photo(m):
    import hashlib
    import io
    from pathlib import Path
    from PIL import Image

    # NASA public-domain astronaut photo, scikit-image v0.24.0.
    data = (Path(__file__).resolve().parents[1] / 'tests/fixtures/astronaut.png').read_bytes()
    require(hashlib.sha256(data).hexdigest() ==
            '88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5', 'photo checksum')
    with Image.open(io.BytesIO(data)) as image:
        n = m['fixed_tile_size']
        rgb = np.asarray(image.convert('RGB').resize((n, n)), dtype=np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None] / 255.0)


def export(m, checkpoint, target):
    import torch
    from torch import nn
    from torch.nn.functional import interpolate, pixel_unshuffle

    def conv(cin=64, cout=64):
        return nn.Conv2d(cin, cout, 3, padding=1)

    act = nn.LeakyReLU(0.2)

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(5):
                setattr(self, f'conv{i+1}', conv(64 + 32*i, 32 if i < 4 else 64))

        def forward(self, x):
            features = [x]
            for layer in (self.conv1, self.conv2, self.conv3, self.conv4):
                inp = features[0] if len(features) == 1 else torch.cat(features, 1)
                features.append(act(layer(inp)))
            return x + 0.2 * self.conv5(torch.cat(features, 1))

    class RRDB(nn.Module):
        def __init__(self):
            super().__init__()
            self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

        def forward(self, x):
            return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))

    class RRDBNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = conv(12 if m['scale'] == 2 else 3)
            self.body = nn.Sequential(*(RRDB() for _ in range(m['blocks'])))
            self.conv_body, self.conv_up1, self.conv_up2 = conv(), conv(), conv()
            self.conv_hr, self.conv_last = conv(), conv(cout=3)

        def forward(self, x):
            if m['scale'] == 2:
                x = pixel_unshuffle(x, 2)
            x = self.conv_first(x)
            x = x + self.conv_body(self.body(x))
            for layer in (self.conv_up1, self.conv_up2):
                x = act(layer(interpolate(x, scale_factor=2, mode='nearest')))
            return self.conv_last(act(self.conv_hr(x)))

    data = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = data['params_ema'] if 'params_ema' in data else data['params']
    if m['architecture'] == 'SPAN':
        from spandrel import ModelLoader
        descriptor = ModelLoader().load_from_state_dict(state)
        require(descriptor.architecture.name == 'SPAN' and descriptor.scale == m['scale'], 'unexpected SPAN')
        model = descriptor.model.float().eval()
    else:
        model = RRDBNet().float().eval()
        model.load_state_dict(state, strict=True)
    x = torch.from_numpy(sample(m))
    with torch.no_grad():
        reference_input = torch.from_numpy(span_photo(m)) if m['architecture'] == 'SPAN' else x
        reference = model(reference_input).numpy()
        torch.onnx.export(model, (x,), str(target), input_names=[m['input_name']],
                          output_names=[m['output_name']], opset_version=m['opset'],
                          dynamo=False, external_data=False)
    return reference


def check(m, path, reference=None):
    raw = path.read_bytes()
    model = onnx.load_model_from_string(raw)
    require([(o.domain, o.version) for o in model.opset_import] == [('', m['opset'])], 'opset')
    require(not model.functions and not model.training_info and not model.graph.sparse_initializer, 'unsupported graph')
    tensors = list(model.graph.initializer)
    for node in model.graph.node:
        require(not node.domain, 'custom operator')
        require(
            not (node.op_type == 'Concat' and len(node.input) < 2),
            f'single-input Concat ({node.name}) fragments CoreML partitioning',
        )
        for a in node.attribute:
            require(a.type not in (a.GRAPH, a.GRAPHS, a.SPARSE_TENSOR, a.SPARSE_TENSORS), 'nested graph or sparse data')
            if a.HasField('t'):
                tensors.append(a.t)
            tensors.extend(a.tensors)
    for tensor in tensors:
        require(not tensor.external_data and tensor.data_location == 0, 'external data')
        require(tensor.data_type in (tensor.FLOAT, tensor.INT64, tensor.INT32, tensor.BOOL), 'non-FP32 or unsupported tensor')
    onnx.checker.check_model(model, full_check=True)
    session = ort.InferenceSession(raw, providers=['CPUExecutionProvider'])
    inp, = session.get_inputs()
    out, = session.get_outputs()
    require((inp.name, out.name) == (m['input_name'], m['output_name']), 'I/O names')
    require(inp.type == out.type == 'tensor(float)', 'expected FP32')
    x = sample(m)
    y, = session.run([out.name], {inp.name: x})
    size = m['scale'] * m['fixed_tile_size']
    require(y.shape == (1, 3, size, size) and y.dtype == np.float32, 'wrong output')
    print(m['id'], 'noise range', y.min(), y.max(), 'finite', np.isfinite(y).all(), flush=True)
    require(np.isfinite(y).all() and y.min() < y.max(), 'invalid noise output')
    if m['architecture'] == 'SPAN':
        # The original network also overshoots on white noise. Never clip the parity test.
        if y.min() < -2 or y.max() > 3:
            print('WARNING: SPAN noise overshoot; fraction outside [-2,3]', np.mean((y < -2) | (y > 3)))
        y, = session.run([out.name], {inp.name: span_photo(m)})
        print('SPAN photo range', y.min(), y.max(), flush=True)
        require(y.shape == (1, 3, size, size) and np.isfinite(y).all(), 'invalid photo output')
    if reference is not None:
        require(reference.shape == y.shape and np.isfinite(reference).all(), 'invalid reference')
        diff = np.abs(reference - y)
        print('MAE', diff.mean(), 'max error', diff.max())
        print('fraction outside [-2,3]', np.mean((y < -2) | (y > 3)), flush=True)
    # Check image range separately from the full-amplitude noise stress test.
    ramp = np.linspace(0, 1, m['fixed_tile_size'], dtype=np.float32)
    image = np.empty_like(x)
    image[0, 0], image[0, 1], image[0, 2] = ramp, ramp[:, None], 0.5
    rgb, = session.run([out.name], {inp.name: image})
    print(m['id'], 'RGB ramp range', rgb.min(), rgb.max(), flush=True)
    require(rgb.shape == y.shape and np.isfinite(rgb).all() and -2 <= rgb.min() < rgb.max() <= 3,
            'implausible ramp output')
    if reference is not None:
        require(diff.mean() <= 1e-4 and diff.max() <= 1e-2, 'conversion mismatch')
    require(-2 <= y.min() < y.max() <= 3, 'implausible validation image output')
