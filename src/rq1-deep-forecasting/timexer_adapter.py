
from __future__ import annotations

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
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(2**20), b''):
            digest.update(part)
    return digest.hexdigest()


def verify_author_source():
    record = json.loads((HERE / 'upstream/timexer_source.json').read_text(encoding='utf-8'))
    root = HERE / 'upstream/TimeXer'
    for source in record['files']:
        assert file_sha(root / source['path']) == source['sha256'], f'Author file changed: {source["path"]}'
    return record


def author_model_class():
    name = '_rq1_author_timexer_model'
    if name in sys.modules:
        return sys.modules[name].Model
    root = HERE / 'upstream/TimeXer'
    assert root.is_dir(), 'First run fetch_timexer.py to acquire author code'
    # Original absolute imports use layers/. Keep this model in its own process.
    if 'layers' in sys.modules:
        package = sys.modules['layers']
        paths = list(getattr(package, '__path__', []))
        assert any(Path(p).resolve() == (root / 'layers').resolve() for p in paths), 'Conflicting layers package'
    old_path = list(sys.path)
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.path.insert(0, str(root))
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location(name, root / 'models/TimeXer.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
    return module.Model


class DailyTimeXer(nn.Module):
    
    def __init__(self, spec):
        super().__init__()
        native = dict(spec['native_model'])
        assert native['features'] == 'MS' and native['seq_len'] == 28
        assert native['pred_len'] == 2 and spec['native_output_index'] == 1
        native['enc_in'] = spec['input_channels']
        self.backbone = author_model_class()(SimpleNamespace(**native))
        self.calendar_head = nn.Linear(6, 1)
        nn.init.zeros_(self.calendar_head.weight)
        nn.init.zeros_(self.calendar_head.bias)
        self.output_index = spec['native_output_index']
        for key in ['feature_ci_mean', 'feature_ci_scale', 'target_mean', 'target_scale']:
            self.register_buffer(key, torch.tensor(spec[key], dtype=torch.float32))

    def forward(self, sequence, known_target_calendar):
        assert sequence.ndim == 3 and sequence.shape[1] == 28
        assert known_target_calendar.shape == (sequence.shape[0], 6)
        # No real D-1 or D values are ever passed as x_dec / decoder marks.
        output = self.backbone(sequence, None, None, None)
        assert output.shape == (sequence.shape[0], 2, 1)
        native_prediction = output[:, self.output_index, 0]
        raw_prediction = native_prediction * self.feature_ci_scale + self.feature_ci_mean
        label_scaled = (raw_prediction - self.target_mean) / self.target_scale
        return label_scaled + self.calendar_head(known_target_calendar).squeeze(-1)
