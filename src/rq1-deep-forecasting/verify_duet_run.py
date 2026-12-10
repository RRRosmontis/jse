
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(folder):
    config = json.loads((folder/'config.json').read_text(encoding='utf-8'))
    status = json.loads((folder/'run_status.json').read_text(encoding='utf-8'))
    assert status['status'] == 'complete'
    assert config['country'] == 'FRA'
    predictions = pd.read_csv(folder/'predictions.csv')
    reloaded = pd.read_csv(folder/'predictions_reloaded.csv')
    metrics = pd.read_csv(folder/'metrics.csv')
    provenance = json.loads((folder/'provenance.json').read_text(encoding='utf-8'))
    dataset = HERE/config['data_directory']
    assert np.isfinite(predictions[['y_true', 'y_pred']]).all().all()
    assert not predictions.duplicated(['split', 'model', 'information_set', 'sample_id']).any()
    assert (pd.to_datetime(predictions.target_date) < pd.Timestamp('2024-01-01')).all()
    assert set(predictions.unit) == {'kg CO2/MWh'}
    for record in provenance['data']:
        assert sha(dataset/record['path']) == record['sha256']
    for record in provenance['code']:
        assert sha(HERE/record['path']) == record['sha256'], f'Code changed since run: {record["path"]}'
    author = json.loads((HERE/'upstream/duet_source.json').read_text(encoding='utf-8'))
    assert author['commit'] == provenance['upstream_commit']
    for record in author['files']:
        assert sha(HERE/'upstream/DUET'/record['path']) == record['sha256']
    index = pd.read_csv(dataset/'sample_index.csv')
    index = index[index.country.eq('FRA')].set_index('sample_id')
    for keys, group in predictions.groupby(['split', 'model', 'information_set']):
        split, model, information = keys
        expected_count = 361 if split == 'validation' else 30
        assert len(group) == expected_count
        expected_index = index[index.split.eq(split)].iloc[:expected_count]
        assert group.sample_id.tolist() == expected_index.index.tolist()
        compare = index.loc[group.sample_id]
        assert group.target_date.tolist() == compare.target_date.tolist()
        assert group.cutoff_date.tolist() == compare.history_end.tolist()
        assert group.history_start.tolist() == compare.history_start.tolist()
        assert group.issue_time_utc.tolist() == compare.issue_time_utc.tolist()
        assert np.allclose(group.y_true, compare.reference_ci, rtol=0, atol=1e-10)
        assert ((pd.to_datetime(group.target_date)-pd.to_datetime(group.cutoff_date)).dt.days == 2).all()
        if model in {'latest', 'weekly'}:
            with np.load(dataset/'arrays/FRA_L.npz', allow_pickle=False) as raw:
                positions = [list(raw['sample_id']).index(item) for item in group.sample_id]
                c = list(raw['feature_names']).index('local_ci')
                if model == 'latest':
                    expected = raw['x_raw'][positions, -1, c]
                else:
                    sources = raw['history_dates'][positions]
                    target = raw['target_dates'][positions]-np.timedelta64(7, 'D')
                    matches = sources == target[:, None]
                    assert (matches.sum(axis=1) == 1).all()
                    expected = raw['x_raw'][positions, matches.argmax(axis=1), c]
                assert np.allclose(group.y_pred, expected, rtol=0, atol=1e-10)
        row = metrics[(metrics.split == split) & (metrics.model == model) &
                      (metrics.information_set == information)]
        assert len(row) == 1
        errors = group.y_pred.to_numpy()-group.y_true.to_numpy()
        assert abs(row.mae.iloc[0]-np.abs(errors).mean()) < 1e-9
        assert abs(row.rmse.iloc[0]-np.sqrt(np.mean(errors**2))) < 1e-9
    keys = ['split', 'model', 'information_set', 'sample_id']
    original = predictions.sort_values(keys).reset_index(drop=True)
    reread = reloaded.sort_values(keys).reset_index(drop=True)
    assert original[keys].equals(reread[keys])
    max_error = float(np.max(np.abs(original.y_pred-reread.y_pred)))
    assert max_error < 1e-5
    training = []
    for group in ['L', 'C']:
        spec = json.loads((folder/group/'model_spec.json').read_text(encoding='utf-8'))
        summary = json.loads((folder/group/'training_summary.json').read_text(encoding='utf-8'))
        history = pd.read_csv(folder/group/'training_history.csv')
        assert spec['native_model']['pred_len'] == 2 and spec['native_output_index'] == 1
        assert spec['input_names'][-1] == 'local_ci'
        assert not any('flag' in name.lower() for name in spec['input_names'])
        assert summary['checkpoint_sha256'] == sha(folder/group/'best_state.pt')
        assert summary['model_spec_sha256'] == sha(folder/group/'model_spec.json')
        assert summary['best_epoch'] == int(history.loc[history.validation_mae_kgCO2_per_MWh.idxmin(), 'epoch'])
        assert summary['epochs_completed'] <= 5
        assert spec['auxiliary_loss_weight'] == config['auxiliary_loss_weight'] == 1.
        assert spec['evaluation_seed'] == config['evaluation_seed'] == 11
        assert np.isfinite(history[['online_native_auxiliary','online_total_loss']]).all().all()
        assert np.allclose(history.online_total_loss,
                           history.online_train_mae_label_scaled+history.online_native_auxiliary,
                           atol=1e-7,rtol=1e-6)
        assert summary['train_samples'] == 1061 and summary['validation_samples'] == 361
        model_metric = metrics[(metrics.split == 'validation') & (metrics.information_set == group)]
        assert abs(summary['best_validation_mae']-model_metric.mae.iloc[0]) < 1e-9
        training.append(summary)
    report = dict(verified_at_utc=datetime.now(timezone.utc).isoformat(), status='passed',
                  prediction_rows=len(predictions), models=['DUET_adapted_L', 'DUET_adapted_C', 'latest', 'weekly'],
                  train_samples_per_model=1061, validation_samples_per_model=361,
                  development_samples_per_model=30, development_range=['2023-01-01', '2023-01-30'],
                  all_saved_metrics_recomputed=True, date_and_label_alignment_verified=True,
                  weekly_baseline_is_D_minus_7=True, output_is_native_second_step_D=True,
                  separate_process_reload_verified=True, reload_max_difference=max_error,
                  author_files_and_data_unchanged=True, run_code_hashes_match=True,
                  no_2024_predictions=True, single_seed_short_training_only=True)
    (folder/'independent_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=HERE/'runs/duet_fra_smoke_20261118')
    args = parser.parse_args()
    verify(args.run.resolve())
