
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def verify_author_source():
    record = json.loads((HERE/'upstream/itransformer_source.json').read_text(encoding='utf-8'))
    for item in record['files']:
        assert file_sha(HERE/'upstream/iTransformer'/item['path']) == item['sha256'], f'Author file changed: {item["path"]}'
    return record


def author_model_class():
    name = '_rq1_author_itransformer_model'
    if name in sys.modules:
        return sys.modules[name].Model
    root = HERE/'upstream/iTransformer'
    if 'layers' in sys.modules:
        paths = getattr(sys.modules['layers'], '__path__', [])
        assert any(Path(p).resolve() == (root/'layers').resolve() for p in paths), 'Use a separate process for each author repository'
    original_path = list(sys.path)
    original_bytecode = sys.dont_write_bytecode
    try:
        sys.path.insert(0, str(root))
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location(name, root/'model/iTransformer.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.path[:] = original_path
        sys.dont_write_bytecode = original_bytecode
    return module.Model


class DailyITransformer(nn.Module):
    
    def __init__(self, spec):
        super().__init__()
        native = dict(spec['native_model'])
        assert native['seq_len'] == 28 and native['pred_len'] == 2
        assert not native['output_attention'] and spec['native_output_index'] == 1
        native['enc_in'] = spec['input_channels']
        self.backbone = author_model_class()(SimpleNamespace(**native))
        self.calendar_head = nn.Linear(6, 1)
        nn.init.zeros_(self.calendar_head.weight)
        nn.init.zeros_(self.calendar_head.bias)
        self.input_channels = spec['input_channels']
        for key in ['feature_ci_mean', 'feature_ci_scale', 'target_mean', 'target_scale']:
            self.register_buffer(key, torch.tensor(spec[key], dtype=torch.float32))

    def forward(self, sequence, known_target_calendar):
        assert sequence.ndim == 3 and sequence.shape[1:] == (28, self.input_channels)
        assert known_target_calendar.shape == (len(sequence), 6)
        output = self.backbone(sequence, None, None, None)
        assert output.shape == (len(sequence), 2, self.input_channels)
        # Other steps/channels have no supervised loss or future observations.
        feature_scaled_ci = output[:, 1, -1]
        raw_ci = feature_scaled_ci*self.feature_ci_scale+self.feature_ci_mean
        label_scaled_ci = (raw_ci-self.target_mean)/self.target_scale
        return label_scaled_ci+self.calendar_head(known_target_calendar).squeeze(-1)
