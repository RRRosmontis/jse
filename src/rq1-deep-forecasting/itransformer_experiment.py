
import json
import numpy as np
import pandas as pd
import torch

from daily_forecast_common import (
    HERE, baselines, check_data_identity, configure_cpu, dump, environment_record,
    load_phase, metrics, predict_raw, predict_scaled, prediction_rows, reseed,
    model_spec as common_model_spec,
)
from itransformer_adapter import DailyITransformer, file_sha, verify_author_source


def model_spec(config, group, batch, source):
    result = common_model_spec(config, group, batch, source)
    result['native_output_layout'] = 'batch,2,input_channels'
    result['native_target_channel'] = -1
    result['future_exogenous_supervision'] = False
    return result


def load_saved_model(model_dir, source):
    spec = json.loads((model_dir/'model_spec.json').read_text(encoding='utf-8'))
    summary = json.loads((model_dir/'training_summary.json').read_text(encoding='utf-8'))
    assert spec['upstream_commit'] == source['commit']
    assert file_sha(model_dir/'model_spec.json') == summary['model_spec_sha256']
    assert file_sha(model_dir/'best_state.pt') == summary['checkpoint_sha256']
    model = DailyITransformer(spec)
    model.load_state_dict(torch.load(model_dir/'best_state.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, spec


def reproduce_predictions(run_dir):
    config = json.loads((run_dir/'config.json').read_text(encoding='utf-8'))
    source = verify_author_source()
    check_data_identity(HERE/config['data_directory'], config['country'], config['information_sets'])
    result = []
    for group in config['information_sets']:
        model, spec = load_saved_model(run_dir/group, source)
        for phase in ['validation', 'development']:
            batch = load_phase(config, group, phase)
            prediction = predict_raw(model, batch, spec, config['batch_size'])
            result.append(prediction_rows(config, batch, phase, 'iTransformer_adapted', group, prediction))
    for phase in ['validation', 'development']:
        result.extend(baselines(config, load_phase(config, 'L', phase), phase))
    return pd.concat(result, ignore_index=True)
