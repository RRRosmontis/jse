

import argparse
import hashlib
import platform
from datetime import datetime, timezone

from extend_reliability_gate import best_alpha, bucket
from run_experiments import (
    COUNTRIES, HERE, ISO, ROOT, corrupt, csvout, dump, features, lgb,
    metric_table, np, pd, protocol, schedule, sha,
)

PREPARED = HERE / 'data_readiness/20261109/prepared_v1'
LOCAL = 'local_energy'
CROSS = 'cross_all'
ROBUST = 'cross_augmented'
FIXED = 'fixed_blend'
ADAPTIVE = 'adaptive_blend'
CLEAN_GROUPS = {
    'local_history': 'L0_history_calendar',
    LOCAL: 'L1_local_energy',
    'neighbor_only': 'N_neighbor_ci_only',
    'flow_only': 'P_directional_flow_only',
    CROSS: 'X_cross_all',
}
GATE_BINS = ('low_missing', 'high_missing', 'stale')
EVALUATION = [('clean', 0), ('delay7', 0)] + [
    (scenario, seed) for scenario in ['random30', 'block7'] for seed in [11, 22, 33]
]
CROSS_COLUMNS = ('neighbor_', 'flow_')
KEYS = ['country', 'origin_date', 'target_date', 'horizon']


def read_inputs(cfg):
    panel = pd.read_csv(PREPARED / 'features_clean.csv',
                        parse_dates=['first_target_date', 'cutoff_date'])
    targets = pd.read_csv(PREPARED / 'targets.csv',
                          parse_dates=['first_target_date', 'target_date'])
    selectors = pd.read_json(PREPARED / 'feature_sets.json', typ='series').to_dict()
    assert panel.first_target_date.max() < pd.Timestamp('2024-01-01')
    assert targets.target_date.max() < pd.Timestamp('2024-01-01')
    assert not targets.duplicated(['country', 'first_target_date', 'horizon']).any()
    assert not panel.duplicated(['country', 'first_target_date']).any()
    assert (targets.target_date - targets.first_target_date).dt.days.eq(targets.horizon - 1).all()

    econ_file = ROOT / '核查资料/econ.csv'
    assert sha(econ_file) == '6f62a712f0eddcffc587a63c5a28ffd27b26e73f9c51da4de7a3696efe600923'
    econ = pd.read_csv(econ_file)
    econ['date'] = pd.to_datetime(econ.Timestamp, format='%Y/%m/%d')
    econ = econ[econ.date.between('2018-12-01', '2023-12-31')]
    ci = econ.pivot(index='date', columns='ISO', values='Value').asfreq('D')
    nodes = sorted({n for ns in cfg['neighbors'].values() for n in ns})
    assert ci[list(set(nodes) | set(COUNTRIES))].notna().all().all()
    path = PREPARED / 'daily_incoming_flow_utc_mwh.csv'
    flows = pd.read_csv(path, index_col='date', parse_dates=True)
    assert flows.index.equals(pd.date_range('2019-01-01', '2023-12-31'))
    flows.columns = [f'{ISO[src]}__{ISO[dst]}' for src, dst in
                     (column.split('_') for column in flows.columns)]
    return panel, targets, selectors, ci, flows, nodes


def scenario_frame(panel, ci, flows, nodes, country, scenario, seed):
    
    cross_ci = ci.copy()
    cross_ci[nodes] = corrupt(ci[nodes], scenario, seed)
    cross_flows = corrupt(flows, scenario, seed + 10000)
    computed = features(cross_ci, cross_flows, country, panel.index, 'clean', 0)
    columns = [name for name in computed if name.startswith(CROSS_COLUMNS) or
               name in {'import_weighted_neighbor_ci', 'q_cross_missing', 'q_flow_sources_observed'}]
    result = panel.copy()
    if scenario == 'clean':
        assert np.allclose(result[columns], computed[columns], equal_nan=True, rtol=1e-12, atol=1e-8)
    result[columns] = computed[columns]
    result['q_cross_feed_age_days'] = 9 if scenario == 'delay7' else 2
    return result


def predict(model, frame, columns):
    prediction = model.predict(frame[columns], num_threads=2)
    assert np.isfinite(prediction).all()
    return prediction


def train_model(out, cfg, country, horizon, name, columns, train_frames, val_frames, truth, records):
    train_x = pd.concat([frame[columns] for frame in train_frames])
    val_x = pd.concat([frame[columns] for frame in val_frames])
    train_y = np.tile(truth.reindex(train_frames[0].index), len(train_frames))
    val_y = np.tile(truth.reindex(val_frames[0].index), len(val_frames))
    assert np.isfinite(train_y).all() and np.isfinite(val_y).all()
    booster = lgb.train(cfg['parameters'], lgb.Dataset(
        train_x, label=train_y, weight=np.full(len(train_x), 1 / len(train_frames))),
        num_boost_round=cfg['max_rounds'], valid_sets=[lgb.Dataset(val_x, label=val_y)],
        callbacks=[lgb.early_stopping(cfg['early_stopping'], verbose=False)])
    path = out / 'models' / f'{country}_h{horizon}_{name}.txt'
    path.write_text(booster.model_to_string(), encoding='utf-8')
    restored = lgb.Booster(model_str=path.read_text(encoding='utf-8'))
    assert np.allclose(predict(booster, val_frames[0].iloc[:5], columns),
                       predict(restored, val_frames[0].iloc[:5], columns), rtol=0, atol=1e-10)
    records.append(dict(country=country, horizon=horizon, model=name, features=columns,
                        best_iteration=booster.best_iteration, train_rows=len(train_x),
                        validation_rows=len(val_x)))
    return restored


def forecast(out, cfg, inputs):
    panel, targets, selectors, ci, flows, nodes = inputs
    predictions, records, weights, availability = [], [], [], []
    for country in COUNTRIES:
        country_rows = panel[panel.country.eq(country)].set_index('first_target_date').sort_index()
        split_index = {name: pd.date_range(*cfg[f'{key}_origin'])
                       for name, key in [('train', 'train'), ('validation', 'validation'), ('development', 'development')]}
        for split, dates in split_index.items():
            assert country_rows.index[country_rows.split.eq(split)].equals(dates)
        assert np.all((country_rows.index - pd.DatetimeIndex(country_rows.cutoff_date)).days == 2)
        selected = {name: selectors[country][key] for name, key in CLEAN_GROUPS.items()}
        assert all(all(col.startswith(('local_', 'annual_', 'energy_', 'neighbor_', 'flow_'))
                       or col in {'dow', 'month', 'import_weighted_neighbor_ci'} for col in cols)
                   for cols in selected.values())
        assert all(country_rows[cols].columns.is_unique for cols in selected.values())
        phase_frames = {}
        for split, seed in [('train', cfg['train_seed']), ('validation', cfg['validation_seed'])]:
            phase_frames[split] = {
                scenario: scenario_frame(country_rows.loc[split_index[split]], ci, flows, nodes,
                                         country, scenario, seed) for scenario in cfg['scenarios']
            }
        dev = split_index['development']
        evaluated = {(scenario, seed): scenario_frame(country_rows.loc[dev], ci, flows, nodes,
                                                      country, scenario, seed)
                     for scenario, seed in EVALUATION}
        for (scenario, seed), frame in evaluated.items():
            availability.append(dict(country=country, scenario=scenario, stress_seed=seed,
                                     mean_cross_feature_missing_fraction=frame.q_cross_missing.mean(),
                                     mean_available_flow_sources=frame.q_flow_sources_observed.mean(),
                                     simulated_feed_age_days=int(frame.q_cross_feed_age_days.iloc[0])))
        for horizon in cfg['horizons']:
            target = targets[(targets.country == country) & (targets.horizon == horizon)]
            truth = target.set_index('first_target_date').reference_ci
            for left, right in [('train', 'validation'), ('validation', 'development')]:
                assert split_index[left][-1] + pd.Timedelta(days=horizon - 1) <= split_index[right][0] - pd.Timedelta(days=2)
            train, val = phase_frames['train'], phase_frames['validation']
            models = {name: train_model(out, cfg, country, horizon, name, columns,
                                        [train['clean']], [val['clean']], truth, records)
                      for name, columns in selected.items()}
            models[ROBUST] = train_model(out, cfg, country, horizon, ROBUST, selected[CROSS],
                                         list(train.values()), list(val.values()), truth, records)
            val_local = np.concatenate([predict(models[LOCAL], f, selected[LOCAL]) for f in val.values()])
            val_cross = np.concatenate([predict(models[ROBUST], f, selected[CROSS]) for f in val.values()])
            val_truth = np.tile(truth.reindex(split_index['validation']).to_numpy(), len(val))
            assert np.isfinite(val_truth).all()
            bins = np.concatenate([bucket(frame) for frame in val.values()])
            static = best_alpha(val_local, val_cross, val_truth)
            adaptive = {}
            for label in GATE_BINS:
                in_bin = bins == label
                adaptive[label] = (best_alpha(val_local[in_bin], val_cross[in_bin], val_truth[in_bin])
                                   if in_bin.sum() >= 40 else static)
                weights.append(dict(country=country, horizon=horizon, reliability_bin=label,
                                    validation_rows=int(in_bin.sum()), adaptive_cross_weight=adaptive[label],
                                    fixed_cross_weight=static))
            dates = dev + pd.Timedelta(days=horizon - 1)
            baseline = {
                'latest': ci[country].reindex(dev - pd.Timedelta(days=2)).to_numpy(),
                'weekly': ci[country].reindex(dates - pd.Timedelta(days=7)).to_numpy(),
            }
            for (scenario, seed), frame in evaluated.items():
                names = list(CLEAN_GROUPS) if scenario == 'clean' else [LOCAL, CROSS]
                forecast = {name: predict(models[name], frame, selected[name]) for name in names}
                forecast.update(baseline)
                forecast[ROBUST] = predict(models[ROBUST], frame, selected[CROSS])
                local, cross = forecast[LOCAL], forecast[ROBUST]
                forecast[FIXED] = local + static * (cross - local)
                alpha = np.array([adaptive[label] for label in bucket(frame)])
                forecast[ADAPTIVE] = local + alpha * (cross - local)
                for name, values in forecast.items():
                    predictions.append(pd.DataFrame(dict(country=country, horizon=horizon, origin_date=dev,
                        target_date=dates, cutoff_date=dev - pd.Timedelta(days=2), scenario=scenario,
                        stress_seed=seed, model=name, reference=truth.reindex(dev).to_numpy(), prediction=values)))
            print(f'{country} h={horizon} trained and forecast', flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    assert pred[['reference', 'prediction']].notna().all().all()
    assert not pred.duplicated(KEYS + ['scenario', 'stress_seed', 'model']).any()
    for _, group in pred.groupby(['scenario', 'stress_seed', 'model']):
        assert len(group) == len(COUNTRIES) * len(cfg['horizons']) * len(dev)
        expected = targets.rename(columns={'first_target_date': 'origin_date'}).set_index(KEYS).reference_ci
        assert np.array_equal(group.reference, expected.reindex(pd.MultiIndex.from_frame(group[KEYS])))
    pred['abs_error'] = (pred.prediction - pred.reference).abs()
    csvout(out / 'predictions_2023.csv', pred)
    csvout(out / 'fusion_weights_2022.csv', weights)
    csvout(out / 'input_availability.csv', availability)
    dump(out / 'training_records.json', records)
    return pred, len(records)


def intervals(pred):
    rows = []
    contrasts = [(LOCAL, 'latest'), (LOCAL, 'local_history'), ('neighbor_only', LOCAL),
                 ('flow_only', LOCAL), (CROSS, LOCAL), (CROSS, 'neighbor_only'), (CROSS, 'flow_only')]
    robustness = [(CROSS, LOCAL), (ROBUST, CROSS), (ROBUST, LOCAL),
                  (ADAPTIVE, FIXED), (ADAPTIVE, ROBUST), (ADAPTIVE, LOCAL)]
    for scenario, group in pred[pred.horizon.eq(1)].groupby('scenario'):
        errors = group.groupby(['origin_date', 'country', 'model']).abs_error.mean().unstack('model')
        for model, reference in dict.fromkeys((contrasts if scenario == 'clean' else []) + robustness):
            diff = (errors[model] - errors[reference]).unstack('country')
            assert diff.notna().all().all()
            for country in [*COUNTRIES, 'equal_country_mean']:
                daily = diff.mean(axis=1).to_numpy() if country == 'equal_country_mean' else diff[country].to_numpy()
                n = len(daily)
                rng = np.random.default_rng(20261105)
                starts = rng.integers(0, n, (2000, (n + 13) // 14))
                idx = ((starts[:, :, None] + np.arange(14)) % n).reshape(2000, -1)[:, :n]
                low, high = np.quantile(daily[idx].mean(axis=1), [.025, .975])
                rows.append(dict(scenario=scenario, country=country, model=model, reference=reference,
                                 mae_difference=daily.mean(), ci95_low=low, ci95_high=high, dates=n))
    return rows


def decisions(out, pred, cfg):
    rows, summaries = [], []
    for country in COUNTRIES:
        daily = pred[(pred.country == country) & (pred.horizon == 1) & (pred.model == 'latest')
                     & (pred.scenario == 'clean')].sort_values('origin_date')
        dates = pd.DatetimeIndex(daily.origin_date)
        truth = daily.reference.to_numpy()
        total_jobs = len(dates) - 2
        immediate = np.r_[np.ones(total_jobs), 0., 0.]
        fixed_emission = float(immediate @ truth)
        oracle = pd.DataFrame(schedule(None, truth, 1.5, oracle=True))
        cache = {}
        for (scenario, seed), group in pred[pred.country.eq(country)].groupby(['scenario', 'stress_seed']):
            for name, model_group in group.groupby('model'):
                costs = model_group.pivot(index='origin_date', columns='horizon', values='prediction').reindex(dates)
                costs = costs[[1, 2, 3]].to_numpy()
                assert costs.shape == (len(dates), 3) and np.isfinite(costs).all()
                key = hashlib.sha256(costs.tobytes()).hexdigest()
                if key not in cache:
                    cache[key] = pd.DataFrame(schedule(costs, truth, 1.5))
                allocation = cache[key]
                assert abs(allocation.energy_mwh.sum() - total_jobs) < 1e-7
                assert allocation.overdue_mwh.max() < 1e-7 and allocation.capacity_violation.max() < 1e-7
                allocation = allocation.assign(country=country, date=dates, scenario=scenario,
                                               stress_seed=seed, model=name)
                rows.append(allocation)
                emission = float(allocation.emissions_kg.sum())
                summaries.append(dict(country=country, scenario=scenario, stress_seed=seed, model=name,
                                      total_energy_mwh=total_jobs, emissions_kg=emission,
                                      immediate_emissions_kg=fixed_emission,
                                      reduction_vs_immediate_pct=100 * (fixed_emission - emission) / fixed_emission,
                                      rolling_perfect_information_emissions_kg=float(oracle.emissions_kg.sum())))
            print(f'{country} {scenario}/{seed} rolling decisions complete', flush=True)
    csvout(out / 'decision_daily_allocations.csv', pd.concat(rows, ignore_index=True))
    csvout(out / 'decision_metrics.csv', summaries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default=datetime.now(timezone.utc).strftime('energy_%Y%m%dT%H%M%SZ'))
    args = parser.parse_args()
    out = HERE / 'runs' / args.run_id
    out.mkdir(exist_ok=False)
    (out / 'models').mkdir()
    cfg = protocol()
    cfg.pop('frozen_before_learning_results')
    cfg['version'] = 'energy-input-comparison'
    cfg['limitations'] = [
        '2023 was previously inspected and remains development data; 2024 unused.',
        'Retrospective revised data. UTC date matching and D-2 input availability are assumptions.',
        'Physical flows represent the declared 18 incoming directions.',
        'Input failures and enterprise tasks are simulation scenarios. Target FLAG is not a predictor.',
    ]
    cfg['plan_saved_at_utc'] = datetime.now(timezone.utc).isoformat()
    cfg['primary_horizon'] = 1
    cfg['clean_models'] = CLEAN_GROUPS
    cfg['evaluation_scenarios'] = EVALUATION
    cfg['perturbation'] = ('Perturb neighbor daily CI and directional flow sources before lagging; '
                           'shared source-day masks across countries and methods; local inputs unchanged. '
                           'Reuse 30% random deletion, recurring 7 of 28 days, 7 extra days of delay.')
    cfg['augmentation'] = ('Clean ablation models trained and validated on clean data. '
                           'One additional cross model sees clean plus three stresses with equal weight. '
                           'Both fusion strategies use that same cross model and the clean local energy model.')
    cfg['fusion'] = dict(calibration_year=2022, alpha_grid=[0,.25,.5,.75,1],
                         bins=['stale if estimated age >2', 'high if cross featured missing fraction >=0.2',
                               'low otherwise'], min_bin_size=40, fallback='fixed weight')
    cfg['decision']['evaluated_models'] = 'All forecast groups. Every stochastic scenario seed is evaluated.'
    dump(out / 'protocol.json', cfg)
    sources = [PREPARED / f for f in ('features_clean.csv', 'targets.csv', 'feature_sets.json',
                                     'daily_incoming_flow_utc_mwh.csv')]
    sources += [ROOT / '核查资料/econ.csv', HERE / 'source_areas.json', HERE / 'run_experiments.py',
                HERE / 'extend_reliability_gate.py']
    hashes = {p: sha(p) for p in sources}
    dump(out / 'input_manifest.json', [{'file': str(p.relative_to(ROOT)), 'sha256': h} for p, h in hashes.items()])
    (out / 'experiment_source.py').write_bytes((HERE / 'run_energy_comparison.py').read_bytes())
    pred, model_count = forecast(out, cfg, read_inputs(cfg))
    metrics = pd.DataFrame(metric_table(pred))
    csvout(out / 'forecast_metrics_by_seed.csv', metrics)
    by_country = metrics.groupby(['scenario', 'country', 'horizon', 'model'], as_index=False)[['MAE', 'RMSE']].mean()
    csvout(out / 'forecast_metrics_by_country.csv', by_country)
    csvout(out / 'forecast_equal_country_mean.csv',
           by_country.groupby(['scenario', 'horizon', 'model'], as_index=False)[['MAE', 'RMSE']].mean())
    csvout(out / 'paired_mae_intervals.csv', intervals(pred))
    decisions(out, pred, cfg)
    assert all(sha(p) == h for p, h in hashes.items())
    dump(out / 'verification.json', dict(model_count=model_count, forecast_rows=len(pred),
         development_origins_per_country=363, last_target=str(pred.target_date.max().date()),
         input_hashes_match=True, predictions_aligned_to_targets=True, saved_models_reload=True,
         holdout_2024_scored=False, decision_constraints_pass=True,
         python=platform.python_version(), lightgbm=lgb.__version__, pandas=pd.__version__))
    print(f'Completed {out}', flush=True)


if __name__ == '__main__':
    main()
