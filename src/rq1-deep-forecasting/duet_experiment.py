
import json
import numpy as np
import pandas as pd
import torch

from daily_forecast_common import (
    HERE, baselines, check_data_identity, configure_cpu, dump, environment_record,
    load_phase, metrics, predict_raw, predict_scaled, prediction_rows, reseed,
    model_spec as common_model_spec,
)
from duet_adapter import DailyDUET, file_sha, verify_author_source


def model_spec(config,group,batch,source):
    result = common_model_spec(config,group,batch,source)
    result.update(native_output_layout='batch,2,input_channels',native_target_channel=-1,
                  future_exogenous_supervision=False,
                  auxiliary_loss_weight=config['auxiliary_loss_weight'],
                  native_auxiliary='CV_squared(expert importance)+CV_squared(expert load), native coefficient=1',
                  evaluation_seed=config['evaluation_seed'],evaluation_policy=config['evaluation_policy'],
                  namespace_initializers_bypassed=['ts_benchmark','ts_benchmark.baselines','ts_benchmark.baselines.duet'])
    return result


def load_saved_model(model_dir,source):
    spec = json.loads((model_dir/'model_spec.json').read_text(encoding='utf-8'))
    summary = json.loads((model_dir/'training_summary.json').read_text(encoding='utf-8'))
    assert spec['upstream_commit']==source['commit']
    assert file_sha(model_dir/'model_spec.json')==summary['model_spec_sha256']
    assert file_sha(model_dir/'best_state.pt')==summary['checkpoint_sha256']
    model = DailyDUET(spec)
    model.load_state_dict(torch.load(model_dir/'best_state.pt',map_location='cpu',weights_only=True))
    return model.eval(),spec


def reproduce_predictions(run_dir):
    config = json.loads((run_dir/'config.json').read_text(encoding='utf-8'))
    source = verify_author_source()
    check_data_identity(HERE/config['data_directory'],config['country'],config['information_sets'])
    rows = []
    for group in config['information_sets']:
        model,spec = load_saved_model(run_dir/group,source)
        for phase in ['validation','development']:
            batch = load_phase(config,group,phase)
            raw = predict_raw(model,batch,spec,config['batch_size'])
            rows.append(prediction_rows(config,batch,phase,'DUET_adapted',group,raw))
    for phase in ['validation','development']:
        rows.extend(baselines(config,load_phase(config,'L',phase),phase))
    return pd.concat(rows,ignore_index=True)
