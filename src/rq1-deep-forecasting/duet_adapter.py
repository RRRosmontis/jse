
import importlib
import importlib.machinery
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch
from torch import nn

from daily_forecast_common import file_sha

HERE = Path(__file__).resolve().parent


def verify_author_source():
    record = json.loads((HERE/'upstream/duet_source.json').read_text(encoding='utf-8'))
    for item in record['files']:
        assert file_sha(HERE/'upstream/DUET'/item['path']) == item['sha256'], f'Author file changed: {item["path"]}'
    return record


def author_model_class():
    root = HERE/'upstream/DUET'
    # The DUET package initializer pulls in the whole benchmark framework.
    # Map only the core namespace; every model/layer file stays unchanged.
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        for name in ['ts_benchmark','ts_benchmark.baselines','ts_benchmark.baselines.duet']:
            path = root/Path(*name.split('.'))
            if name in sys.modules:
                assert str(path) in list(getattr(sys.modules[name],'__path__',[])), 'Use an isolated process for DUET'
                continue
            module = ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            module.__spec__ = importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
            sys.modules[name] = module
            if '.' in name:
                parent, child = name.rsplit('.',1)
                setattr(sys.modules[parent],child,module)
        return importlib.import_module('ts_benchmark.baselines.duet.models.duet_model').DUETModel
    finally:
        sys.dont_write_bytecode = old_bytecode


class DailyDUET(nn.Module):
    
    def __init__(self,spec):
        super().__init__()
        native = dict(spec['native_model'])
        assert native['seq_len']==28 and native['pred_len']==2 and native['CI']
        native['enc_in'] = spec['input_channels']
        self.backbone = author_model_class()(SimpleNamespace(**native))
        self.calendar_head = nn.Linear(6,1)
        nn.init.zeros_(self.calendar_head.weight)
        nn.init.zeros_(self.calendar_head.bias)
        self.input_channels = spec['input_channels']
        self.evaluation_seed = spec['evaluation_seed']
        self.last_auxiliary_loss = torch.tensor(0.)
        for key in ['feature_ci_mean','feature_ci_scale','target_mean','target_scale']:
            self.register_buffer(key,torch.tensor(spec[key],dtype=torch.float32))

    def forward(self,sequence,known_target_calendar):
        assert sequence.device.type=='cpu', 'This verified entry is CPU only'
        assert sequence.shape[1:]==(28,self.input_channels)
        assert known_target_calendar.shape==(len(sequence),6)
        if self.training:
            output, auxiliary = self.backbone(sequence)
        else:
            outputs, auxiliary_values = [], []
            # Author channel masks use Gumbel sampling even in eval mode.
            # One sample at a time makes fixed draws independent of batch layout.
            for i in range(len(sequence)):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(self.evaluation_seed)
                    item, aux = self.backbone(sequence[i:i+1])
                outputs.append(item)
                auxiliary_values.append(aux.reshape(()))
            output = torch.cat(outputs,dim=0)
            auxiliary = torch.stack(auxiliary_values).mean()
        assert output.shape==(len(sequence),2,self.input_channels)
        self.last_auxiliary_loss = auxiliary.reshape(())
        feature_scaled_ci = output[:,1,-1]
        raw_ci = feature_scaled_ci*self.feature_ci_scale+self.feature_ci_mean
        label_scaled = (raw_ci-self.target_mean)/self.target_scale
        return label_scaled+self.calendar_head(known_target_calendar).squeeze(-1)
