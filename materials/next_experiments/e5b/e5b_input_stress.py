#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path('/data/public/AgentX/paper-xb/研究实施/rq1_deep_models')
sys.path.insert(0, str(ROOT))
from load_windows import load_windows, make_model_sequence  # noqa: E402
from msgnet_adapter import DailyMSGNet  # noqa: E402

COUNTRIES = ['FRA', 'DEU', 'BEL']
NEIGHBOR = {'FRA': 'DEU', 'DEU': 'FRA', 'BEL': 'FRA'}
SCENARIOS = ['clean', 'cross_missing_all', 'cross_missing_oneborder', 'cross_scale_1p2',
             'cross_unit_1000', 'cross_sign_reverse', 'cross_shift_p1', 'cross_shift_p2',
             'cross_shift_m1', 'cross_shift_m2', 'local_covariates_missing',
             'target_history_missing']
OUT = Path('/tmp/e5b_formal_v2')
OUT.mkdir(exist_ok=True)

EXPECTED = {
    'FRA': {'final_state.pt': 'c462bd2d080f3579487cfdaa64237a88cfbd56955402bcf5b4a05e3ce6599484',
            'model_spec.json': '7df5b4f0ac1f525e502bde327ca2013392ad314feaaa31b0878a026a6d0331b8',
            'predictions.csv': '05cb131901264a2ecb3c5b203f14d45c90969241b49324d6df9170b1adcc5ac7',
            'FRA_C.npz': 'f108542cfcd0184d1fb38be62c55652866c27e7e2680d81f1cd6550c13048dc2'},
    'DEU': {'final_state.pt': 'acab1d42b98e39ac9de98f80df4af0fdd53e4675e0bef4b07986aa8bb4e22366',
            'model_spec.json': '7be21a76b7d15877a82a26e5ee41ac68eb1fabd5b7a1f078115650ef63c68658',
            'predictions.csv': 'b611cb1595c69e41a3fa84de3cceed63f324fd60c30d4d8c2ba3cc91d9be7b67',
            'DEU_C.npz': 'de88c2a520c5e3f5e242446b845f8a75b7beafcf025cd4caad003b0ecfd3184a'},
    'BEL': {'final_state.pt': '44cb4b36fa91f31bcc7ebecc0f759a47489e2378a21a55b2fa35bd426c6d06d8',
            'model_spec.json': '6b67bcf66547aed40e1fa21ad8ae97992c5a57dfd2ca687fee79183391229e54',
            'predictions.csv': '04daf77e8953f333ea288d0052b5f21d5928ba890f9b787d887da8acb00f6dfd',
            'BEL_C.npz': 'd6531f4d1ad915c9b94a9682ca531a1f4179299f397c9f38641ddce33a557a93'}}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sequence(xs, mask, hist):
    return np.concatenate([xs[:, :, :-1], mask.astype('float32'), hist, xs[:, :, -1:]], axis=-1)


def predict(model, seq, cal, scale, mean, batch_size=32):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), batch_size):
            x = torch.from_numpy(seq[i:i+batch_size]).to(next(model.parameters()).device)
            c = torch.from_numpy(cal[i:i+batch_size]).to(next(model.parameters()).device)
            out.append(model(x, c).cpu().numpy())
    return np.concatenate(out).astype('float64') * scale + mean


def apply(name, xs, mask, cross, local, country, names):
    x, m = xs.copy(), mask.copy()
    if name == 'clean':
        pass
    elif name == 'cross_missing_all':
        x[:, :, cross] = 0.0
        m[:, :, cross] = 0.0
    elif name == 'cross_missing_oneborder':
        nb = NEIGHBOR[country]
        sel = [i for i in cross if f'neighbor_ci_{nb}' in names[i] or f'flow_{nb}_to_{country}' in names[i]]
        if not sel:
            raise ValueError((country, nb))
        x[:, :, sel] = 0.0
        m[:, :, sel] = 0.0
    elif name == 'cross_scale_1p2':
        x[:, :, cross] *= 1.2
    elif name == 'cross_unit_1000':
        x[:, :, cross] *= 1000.0
    elif name == 'cross_sign_reverse':
        x[:, :, cross] *= -1.0
    elif name == 'local_covariates_missing':
        sel = [i for i in local if i != len(names) - 1]
        x[:, :, sel] = 0.0
        m[:, :, sel] = 0.0
    elif name == 'target_history_missing':
        sel = [len(names) - 1]
        x[:, :, sel] = 0.0
        m[:, :, sel] = 0.0
    elif name.startswith('cross_shift'):
        offset = int(name[-1])
        sign = -1 if name[-2] == 'm' else 1
        shifted = np.roll(x[:, :, cross], sign * offset, axis=1)
        if sign > 0:
            shifted[:, :offset, :] = 0.0
        else:
            shifted[:, -offset:, :] = 0.0
        x[:, :, cross] = shifted
        if sign > 0:
            m[:, :offset, cross] = 0.0
        else:
            m[:, -offset:, cross] = 0.0
    else:
        raise ValueError(name)
    return x, m


def main():
    rows, summaries, checks = [], [], []
    for country in COUNTRIES:
        task = ROOT / 'runs/rq1_2024_pressure_external/base_tasks/tasks' / \
            f'2024base__msgnet__natural__{country}__C__s11'
        for filename, digest in EXPECTED[country].items():
            path = (ROOT/'data/windows_28d_2024/arrays'/filename) if filename.endswith('.npz') else (task/filename)
            if sha(path) != digest:
                raise AssertionError(f'input hash mismatch {path}')
        spec = json.loads((task/'model_spec.json').read_text(encoding='utf-8'))
        model = DailyMSGNet(spec)
        model.load_state_dict(torch.load(task/'final_state.pt', map_location='cpu', weights_only=True))
        model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
        batch = load_windows(country, 'C', 'development', folder=ROOT/'data/windows_28d_2024')
        names = [str(x) for x in batch['feature_names']]
        cross = [i for i, n in enumerate(names) if n.startswith('neighbor_ci_') or n.startswith('flow_')]
        local = [i for i in range(len(names)) if i not in cross]
        clean_seq, cal = make_model_sequence(batch)
        clean = predict(model, clean_seq, cal, spec['target_scale'], spec['target_mean'])
        task_pred = pd.read_csv(task/'predictions.csv').set_index('sample_id')
        common = sorted(set(batch['sample_id'].tolist()) & set(task_pred.index.tolist()))
        idx = {s: i for i, s in enumerate(batch['sample_id'])}
        diff = max(abs(clean[idx[s]] - float(task_pred.loc[s, 'prediction'])) for s in common)
        if diff >= 1e-9 or len(common) != 366:
            raise AssertionError(f'clean reproduction failed {country}: {diff} {len(common)}')
        checks.append({'country': country, 'clean_max_abs_vs_task': diff, 'n_common': len(common)})
        for scenario in SCENARIOS:
            x, m = apply(scenario, batch['x_scaled'], batch['available_mask'], cross, local, country, names)
            seq = sequence(x, m, batch['historical_calendar'])
            pred = predict(model, seq, cal, spec['target_scale'], spec['target_mean'])
            shift = float(np.mean(np.abs(pred - clean)))
            rel = shift / float(np.mean(np.abs(clean)))
            summaries.append({'country': country, 'scenario': scenario, 'n': len(pred),
                              'mean_abs_shift': shift, 'relative_prediction_shift': rel})
            for i, sid in enumerate(batch['sample_id']):
                rows.append({'country': country, 'seed': 11, 'sample_id': sid,
                             'target_date': str(batch['target_dates'][i]),
                             'scenario': scenario, 'y_pred': float(pred[i])})
    pred = pd.DataFrame(rows)
    summary = pd.DataFrame(summaries)
    verification = {'passed': all(c['clean_max_abs_vs_task'] < 1e-9 and c['n_common'] == 366 for c in checks),
                    'checks': checks, 'tasks': 3, 'countries': COUNTRIES,
                    'scenarios': SCENARIOS, 'n_predictions': len(pred),
                    'all_finite': bool(np.isfinite(pred.y_pred).all()),
                    'role': 'mechanism_input_sensitivity_replicated_base_strict',
                    'no_mae_or_R': True}
    if not verification['passed'] or not verification['all_finite']:
        raise AssertionError(verification)
    pred.to_csv(OUT/'predictions_e5b.csv', index=False)
    summary.to_csv(OUT/'summary_e5b.csv', index=False)
    (OUT/'verification_e5b.json').write_text(json.dumps(verification, ensure_ascii=False, indent=2)+'\n')
    (OUT/'run_manifest.json').write_text(json.dumps({
        'task_root': str(ROOT/'runs/rq1_2024_pressure_external/base_tasks/tasks'),
        'windows': str(ROOT/'data/windows_28d_2024'),
        'input_sha256': {'predictions_e5b.csv': sha(OUT/'predictions_e5b.csv'),
                         'summary_e5b.csv': sha(OUT/'summary_e5b.csv')},
        'verification_sha256': sha(OUT/'verification_e5b.json'),
        'role': verification['role']}, ensure_ascii=False, indent=2)+'\n')
    print(summary.to_string(index=False))
    print(json.dumps(verification, ensure_ascii=False))


if __name__ == '__main__':
    main()
