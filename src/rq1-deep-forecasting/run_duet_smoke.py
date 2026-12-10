
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from duet_adapter import DailyDUET, file_sha, verify_author_source
from duet_experiment import (
    HERE, baselines, check_data_identity, configure_cpu, dump, environment_record,
    load_phase, metrics, model_spec, predict_raw, prediction_rows, reseed,
)


def fit_group(config, group, output, source):
    reseed(config['seed'])
    train = load_phase(config, group, 'train')
    validation = load_phase(config, group, 'validation')
    spec = model_spec(config, group, train, source)
    model = DailyDUET(spec)
    model_dir = output / group
    model_dir.mkdir()
    dump(model_dir / 'model_spec.json', spec)
    dataset = TensorDataset(torch.from_numpy(train['sequence']),
                            torch.from_numpy(train['known_target_calendar']),
                            torch.from_numpy(train['y_scaled']))
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True,
                        generator=torch.Generator().manual_seed(config['seed']),
                        num_workers=0, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best = float('inf')
    best_epoch = None
    bad_epochs = 0
    history = []
    total_start = time.perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        started = time.perf_counter()
        model.train()
        running_loss = 0.
        seen = 0
        running_aux = 0.
        running_total = 0.
        for x, calendar, y in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, calendar)
            supervised = torch.nn.functional.l1_loss(prediction, y)
            auxiliary = model.last_auxiliary_loss
            loss = supervised + config["auxiliary_loss_weight"] * auxiliary
            assert torch.isfinite(loss).item(), 'Non-finite training loss'
            loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'])
            optimizer.step()
            running_loss += float(supervised.item()) * len(y)
            running_aux += float(auxiliary.detach().item()) * len(y)
            running_total += float(loss.item()) * len(y)
            seen += len(y)
        assert seen == len(dataset)
        prediction = predict_raw(model, validation, spec, config['batch_size'])
        mae = float(np.abs(prediction-validation['y_raw']).mean())
        improved = mae < best
        if improved:
            best = mae
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), model_dir / 'best_state.pt')
        else:
            bad_epochs += 1
        record = dict(epoch=epoch, online_train_mae_label_scaled=running_loss/seen,
                      online_native_auxiliary=running_aux/seen,
                      online_total_loss=running_total/seen,
                      validation_mae_kgCO2_per_MWh=mae, is_best=improved,
                      seconds=time.perf_counter()-started)
        history.append(record)
        pd.DataFrame(history).to_csv(model_dir / 'training_history.csv', index=False, encoding='utf-8-sig')
        print(f'{group} epoch {epoch}: train_scaled_MAE={running_loss/seen:.6f}, '
              f'validation_MAE={mae:.6f}, seconds={record["seconds"]:.2f}', flush=True)
        if bad_epochs >= config['early_stopping_patience']:
            break
    training_seconds = time.perf_counter()-total_start
    model.load_state_dict(torch.load(model_dir / 'best_state.pt', map_location='cpu', weights_only=True))
    summary = dict(group=group, country=config['country'], seed=config['seed'],
                   train_samples=len(train['y_raw']), validation_samples=len(validation['y_raw']),
                   epochs_completed=len(history), max_epochs=config['max_epochs'],
                   best_epoch=best_epoch, best_validation_mae=best,
                   trainable_parameters=parameter_count, input_channels=spec['input_channels'],
                   raw_numeric_features=len(spec['raw_feature_names']),
                   training_seconds=training_seconds,
                   checkpoint_sha256=file_sha(model_dir / 'best_state.pt'),
                   model_spec_sha256=file_sha(model_dir / 'model_spec.json'),
                   native_output_index=1, native_prediction_length=2, auxiliary_loss_weight=config["auxiliary_loss_weight"],
                   eval_seed=config["evaluation_seed"], eval_policy=config["evaluation_policy"],
                   original_author_code_modified=False, hyperparameter_search_performed=False)
    dump(model_dir / 'training_summary.json', summary)
    rows = []
    for phase in ['validation', 'development']:
        batch = load_phase(config, group, phase)
        prediction = predict_raw(model, batch, spec, config['batch_size'])
        rows.append(prediction_rows(config, batch, phase, 'DUET_adapted', group, prediction))
    return rows, summary


def run(config_path, output):
    config = json.loads(config_path.read_text(encoding='utf-8'))
    assert config['country'] == 'FRA' and config['device'] == 'cpu'
    assert config['information_sets'] == ['L', 'C']
    assert config['native_model']['pred_len'] == 2
    assert config['max_epochs'] <= 5, 'This entry is a short smoke run; formal runs need a separate config and protocol'
    assert config['development_max_samples'] == 30
    assert output.resolve().is_relative_to(HERE / 'runs')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite run: {output}. Supply a new --output directory.')
    source = verify_author_source()
    data = check_data_identity(HERE / config['data_directory'], config['country'], config['information_sets'])
    configure_cpu(config['seed'], config['torch_threads'])
    output.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    dump(output / 'run_status.json', dict(status='running', started_at_utc=started))
    dump(output / 'config.json', config)
    dump(output / 'environment.json', environment_record())
    dump(output / 'provenance.json', dict(data=data, upstream_commit=source['commit'],
          upstream_source_record_sha256=file_sha(HERE / 'upstream/duet_source.json'),
          code=[dict(path=name, sha256=file_sha(HERE/name)) for name in (
              'run_duet_smoke.py', 'duet_adapter.py', 'duet_experiment.py',
              'predict_duet.py', 'load_windows.py', 'daily_forecast_common.py')]))
    prediction_frames, summaries = [], []
    try:
        for group in config['information_sets']:
            frames, summary = fit_group(config, group, output, source)
            prediction_frames.extend(frames)
            summaries.append(summary)
        for phase in ['validation', 'development']:
            prediction_frames.extend(baselines(config, load_phase(config, 'L', phase), phase))
        predictions = pd.concat(prediction_frames, ignore_index=True)
        predictions.to_csv(output/'predictions.csv', index=False, encoding='utf-8-sig')
        metrics(predictions).to_csv(output/'metrics.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(summaries).to_csv(output/'training_summary.csv', index=False, encoding='utf-8-sig')
        # Rebuild models and predictions in a genuinely separate Python process.
        log = output/'reload_process.log'
        with log.open('w', encoding='utf-8') as handle:
            result = subprocess.run([sys.executable, str(HERE/'predict_duet.py'),
                                     '--run', str(output), '--output', str(output/'predictions_reloaded.csv')],
                                    stdout=handle, stderr=subprocess.STDOUT, check=False)
        assert result.returncode == 0, f'Reload process failed; see {log}'
        reloaded = pd.read_csv(output/'predictions_reloaded.csv')
        keys = ['model', 'information_set', 'split', 'sample_id']
        a = predictions.sort_values(keys).reset_index(drop=True)
        b = reloaded.sort_values(keys).reset_index(drop=True)
        assert a[keys].equals(b[keys])
        error = float(np.max(np.abs(a.y_pred.to_numpy()-b.y_pred.to_numpy())))
        assert error < 1e-5, f'Checkpoint prediction mismatch: {error}'
        check_data_identity(HERE/config['data_directory'], config['country'], config['information_sets'])
        verify_author_source()
        dump(output/'reload_verification.json', dict(separate_process=True,
             rows_compared=len(a), max_absolute_difference=error, tolerance=1e-5, passed=True))
        dump(output/'run_status.json', dict(status='complete', started_at_utc=started,
             completed_at_utc=datetime.now(timezone.utc).isoformat(), prediction_rows=len(predictions),
             country='FRA', information_sets=['L', 'C'], model_count=2,
             no_2024_prediction_or_score=True, hyperparameter_search_performed=False,
             suitable_for_formal_inference=False))
        print('Short training and separate-process reload complete.', flush=True)
        print(metrics(predictions).to_string(index=False), flush=True)
        return output
    except BaseException:
        (output/'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        dump(output/'run_status.json', dict(status='failed', started_at_utc=started,
                                            failed_at_utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'configs/smoke/duet_fra.json')
    parser.add_argument('--output', type=Path, default=HERE/'runs/duet_fra_smoke_20261118')
    args = parser.parse_args()
    run(args.config.resolve(), args.output.resolve())
