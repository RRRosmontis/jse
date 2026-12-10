
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn

from daily_forecast_common import file_sha

HERE = Path(__file__).resolve().parent


def verify_author_source():
    record = json.loads((HERE/'upstream/msgnet_source.json').read_text(encoding='utf-8'))
    for item in record['files']:
        assert file_sha(HERE/'upstream/MSGNet'/item['path'])==item['sha256'], f'Author file changed: {item["path"]}'
    return record


def author_model_class():
    name = '_rq1_author_msgnet_model'
    if name in sys.modules:
        return sys.modules[name].Model
    root = HERE/'upstream/MSGNet'
    if 'layers' in sys.modules:
        paths = getattr(sys.modules['layers'],'__path__',[])
        assert any(Path(p).resolve()==(root/'layers').resolve() for p in paths), 'Run author repositories in isolated processes'
    old_path, old_bytecode = list(sys.path), sys.dont_write_bytecode
    try:
        sys.path.insert(0,str(root))
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location(name,root/'models/MSGNet.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name,None)
        raise
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
    return module.Model


class DailyMSGNet(nn.Module):
    
    def __init__(self,spec):
        super().__init__()
        native = dict(spec['native_model'])
        self.input_channels = spec['input_channels']
        assert native['seq_len']==28 and native['pred_len']==2 and native['use_norm']
        if native['d_model'] < self.input_channels:
            raise ValueError('MSGNet requires d_model>=input_channels; native GraphBlock convolution kernel must be positive')
        native['enc_in'] = self.input_channels
        native['c_out'] = self.input_channels
        self.backbone = author_model_class()(SimpleNamespace(**native))
        self.calendar_head = nn.Linear(6,1)
        nn.init.zeros_(self.calendar_head.weight)
        nn.init.zeros_(self.calendar_head.bias)
        for key in ['feature_ci_mean','feature_ci_scale','target_mean','target_scale']:
            self.register_buffer(key,torch.tensor(spec[key],dtype=torch.float32))

    def forward(self,sequence,known_target_calendar):
        assert sequence.shape[1:]==(28,self.input_channels)
        assert known_target_calendar.shape==(len(sequence),6)
        if self.training:
            output = self.backbone(sequence,None,None,None)
        else:
            # Native FFT averages amplitudes over the current batch. Processing
            # one origin at a time keeps later dates out of an earlier forecast.
            output = torch.cat([self.backbone(sequence[i:i+1],None,None,None)
                                for i in range(len(sequence))],dim=0)
        assert output.shape==(len(sequence),2,self.input_channels)
        feature_scaled_ci = output[:,1,-1]
        raw_ci = feature_scaled_ci*self.feature_ci_scale+self.feature_ci_mean
        label_scaled = (raw_ci-self.target_mean)/self.target_scale
        return label_scaled+self.calendar_head(known_target_calendar).squeeze(-1)
