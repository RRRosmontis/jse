
from pathlib import Path
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent


def load_windows(country, information_set, split, folder=None, quality='all'):
    
    if country not in {'FRA', 'DEU', 'BEL'} or information_set not in {'L', 'N', 'F', 'C'}:
        raise ValueError('Invalid country or information set')
    if split not in {'train', 'validation', 'development'}:
        raise ValueError('Invalid split; this snapshot has no 2024 data')
    if quality not in {'all', 'N', 'common_N'}:
        raise ValueError('quality must be all, N or common_N')
    folder = Path(folder) if folder else HERE / 'data/windows_28d_v1'
    with np.load(folder / 'arrays' / f'{country}_{information_set}.npz', allow_pickle=False) as data:
        selected = data['split'] == split
        if quality == 'N':
            selected &= data['target_is_N']
        elif quality == 'common_N':
            selected &= data['all_three_targets_N']
        names = data['feature_names'].copy()
        result = {key: data[key][selected].copy() for key in (
            'sample_id', 'history_dates', 'target_dates', 'cutoff_dates', 'issue_time_utc',
            'x_raw', 'x_scaled', 'available_mask', 'historical_calendar', 'target_calendar',
            'y_raw', 'y_scaled',
        )}
        result['feature_names'] = names
        result['calendar_names'] = data['calendar_names'].copy()
    return result


def make_model_sequence(batch):
    
    values = batch['x_scaled']
    assert batch['feature_names'][-1] == 'local_ci'
    sequence = np.concatenate([
        values[:, :, :-1], batch['available_mask'].astype('float32'),
        batch['historical_calendar'], values[:, :, -1:],
    ], axis=-1)
    assert np.isfinite(sequence).all()
    return sequence, batch['target_calendar']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--country', default='FRA', choices=['FRA', 'DEU', 'BEL'])
    parser.add_argument('--group', default='C', choices=['L', 'N', 'F', 'C'])
    parser.add_argument('--split', default='train', choices=['train', 'validation', 'development'])
    args = parser.parse_args()
    batch = load_windows(args.country, args.group, args.split)
    sequence, future_calendar = make_model_sequence(batch)
    print('x_raw:', batch['x_raw'].shape)
    print('x_scaled:', batch['x_scaled'].shape)
    print('available_mask:', batch['available_mask'].shape)
    print('optional_model_sequence:', sequence.shape)
    print('known_target_calendar:', future_calendar.shape)
    print('y_raw:', batch['y_raw'].shape)
    print('first_target:', batch['target_dates'][0])
    print('first_history:', batch['history_dates'][0, 0], 'through', batch['history_dates'][0, -1])
