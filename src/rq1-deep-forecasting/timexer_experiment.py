
from __future__ import annotations

import json
from pathlib import Path
import platform
import random
import sys

import numpy as np
import pandas as pd
import torch

from load_windows import load_windows, make_model_sequence
from timexer_adapter import DailyTimeXer, file_sha, verify_author_source

HERE = Path(__file__).resolve().parent


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def configure_cpu(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def reseed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_data_identity(folder, country, groups):
    manifest = json.loads((folder / 'payload_manifest.json').read_text(encoding='utf-8'))
    hashes = {item['path']: item['sha256'] for item in manifest}
    names = [f'arrays/{country}_{group}.npz' for group in groups]
    names += [f'preprocessing/{country}.json', 'config_snapshot.json', 'sample_index.csv']
    result = []
    for name in names:
        actual = file_sha(folder / name)
        assert actual == hashes[name], f'Data changed: {name}'
        result.append(dict(path=name, sha256=actual))
    data_cfg = json.loads((folder / 'config_snapshot.json').read_text(encoding='utf-8'))
    assert data_cfg['history_days'] == 28 and data_cfg['cutoff_days_before_target'] == 2
    return result


def load_phase(config, group, phase):
    folder = HERE / config['data_directory']
    batch = load_windows(config['country'], group, phase, folder=folder, quality=config['quality'])
    if phase == 'development' and config.get('development_max_samples') is not None:
        count = int(config['development_max_samples'])
        assert count > 0
        n = len(batch['y_raw'])
        batch = {key: (value[:count] if key not in {'feature_names', 'calendar_names'} and len(value) == n else value)
                 for key, value in batch.items()}
    assert np.max(batch['target_dates']) < np.datetime64('2024-01-01')
    assert np.all(batch['history_dates'][:, -1] == batch['target_dates'] - np.timedelta64(2, 'D'))
    sequence, target_cal = make_model_sequence(batch)
    batch['sequence'] = sequence
    batch['known_target_calendar'] = target_cal
    return batch


def model_spec(config, group, batch, source):
    scaler_path = HERE / config['data_directory'] / 'preprocessing' / f'{config["country"]}.json'
    scaler = json.loads(scaler_path.read_text(encoding='utf-8'))
    ci_pos = scaler['feature_names'].index('local_ci')
    assert batch['feature_names'][-1] == 'local_ci'
    names = [str(n) for n in batch['feature_names']]
    input_names = [*names[:-1], *[f'available__{name}' for name in names],
                   *[f'history_calendar__{name}' for name in batch['calendar_names']], 'local_ci']
    assert len(input_names) == batch['sequence'].shape[-1]
    return dict(adapter_version=config['adapter']['version'], country=config['country'],
                information_set=group, upstream_repository=source['repository'],
                upstream_commit=source['commit'], author_files_modified=False,
                native_model=config['native_model'], native_output_index=1,
                native_step_0_date='D-1, not supervised', native_step_1_date='D, supervised',
                input_channels=batch['sequence'].shape[-1], input_names=input_names,
                raw_feature_names=names,
                feature_ci_mean=scaler['mean'][ci_pos], feature_ci_scale=scaler['scale'][ci_pos],
                target_mean=scaler['target_mean'], target_scale=scaler['target_scale'],
                target_calendar_names=batch['calendar_names'].tolist(),
                calendar_head='Linear(6,1) in label-scaled units; zero initialization',
                preprocessing_sha256=file_sha(scaler_path),
                internal_window_normalization=bool(config['native_model']['use_norm']),
                external_preprocessing_refitted=False)


@torch.no_grad()
def predict_scaled(model, batch, batch_size):
    model.eval()
    prediction = []
    for first in range(0, len(batch['y_raw']), batch_size):
        x = torch.from_numpy(batch['sequence'][first:first+batch_size])
        calendar = torch.from_numpy(batch['known_target_calendar'][first:first+batch_size])
        prediction.append(model(x, calendar).cpu().numpy())
    result = np.concatenate(prediction).astype('float64')
    assert np.isfinite(result).all()
    return result


def predict_raw(model, batch, spec, batch_size):
    scaled = predict_scaled(model, batch, batch_size)
    return scaled * spec['target_scale'] + spec['target_mean']


def prediction_rows(config, batch, phase, name, group, values):
    assert len(values) == len(batch['y_raw']) and np.isfinite(values).all()
    return pd.DataFrame(dict(country=config['country'], model=name, information_set=group,
                             seed=config['seed'], split=phase,
                             sample_id=batch['sample_id'], target_date=batch['target_dates'].astype(str),
                             history_start=batch['history_dates'][:, 0].astype(str),
                             cutoff_date=batch['cutoff_dates'].astype(str),
                             issue_time_utc=batch['issue_time_utc'],
                             y_true=batch['y_raw'], y_pred=values,
                             unit='kg CO2/MWh', forecast_gap_days=2))


def baselines(config, batch, phase):
    target_col = list(batch['feature_names']).index('local_ci')
    latest = batch['x_raw'][:, -1, target_col]
    matches = batch['history_dates'] == batch['target_dates'][:, None] - np.timedelta64(7, 'D')
    assert np.all(matches.sum(axis=1) == 1)
    weekly = batch['x_raw'][np.arange(len(matches)), matches.argmax(axis=1), target_col]
    return [prediction_rows(config, batch, phase, 'latest', 'baseline', latest),
            prediction_rows(config, batch, phase, 'weekly', 'baseline', weekly)]


def metrics(predictions):
    rows = []
    for keys, frame in predictions.groupby(['country', 'split', 'model', 'information_set'], sort=False):
        error = frame.y_pred.to_numpy() - frame.y_true.to_numpy()
        rows.append(dict(zip(['country', 'split', 'model', 'information_set'], keys),
                         n=len(frame), mae=float(np.abs(error).mean()),
                         rmse=float(np.sqrt(np.mean(error**2))), unit='kg CO2/MWh'))
    return pd.DataFrame(rows)


def environment_record():
    from importlib.metadata import version
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=torch.__version__, numpy=version('numpy'), pandas=version('pandas'),
                threads=torch.get_num_threads(), deterministic_algorithms=True,
                cuda_used=False, xpu_used=False)


def load_saved_model(model_dir, source):
    spec = json.loads((model_dir / 'model_spec.json').read_text(encoding='utf-8'))
    summary = json.loads((model_dir / 'training_summary.json').read_text(encoding='utf-8'))
    assert spec['upstream_commit'] == source['commit']
    assert file_sha(model_dir / 'best_state.pt') == summary['checkpoint_sha256']
    model = DailyTimeXer(spec)
    model.load_state_dict(torch.load(model_dir / 'best_state.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, spec


def reproduce_predictions(run_dir):
    config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    source = verify_author_source()
    check_data_identity(HERE / config['data_directory'], config['country'], config['information_sets'])
    frames = []
    for group in config['information_sets']:
        model, spec = load_saved_model(run_dir / group, source)
        for phase in ['validation', 'development']:
            batch = load_phase(config, group, phase)
            raw = predict_raw(model, batch, spec, config['batch_size'])
            frames.append(prediction_rows(config, batch, phase, 'TimeXer_adapted', group, raw))
    for phase in ['validation', 'development']:
        frames.extend(baselines(config, load_phase(config, config['information_sets'][0], phase), phase))
    return pd.concat(frames, ignore_index=True)
