
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from load_windows import load_windows, make_model_sequence


class WindowContractTests(unittest.TestCase):
    def test_known_forecast_date_and_gap(self):
        for country in ('FRA', 'DEU', 'BEL'):
            data = load_windows(country, 'C', 'development')
            pos = np.flatnonzero(data['target_dates'] == np.datetime64('2023-06-10')).item()
            self.assertEqual(str(data['history_dates'][pos, 0]), '2023-05-12')
            self.assertEqual(str(data['history_dates'][pos, -1]), '2023-06-08')
            self.assertEqual(data['issue_time_utc'][pos], '2023-06-09T18:00:00Z')
            self.assertEqual(len(data['history_dates'][pos]), 28)

    def test_leap_day_inside_history(self):
        data = load_windows('FRA', 'L', 'train')
        pos = np.flatnonzero(data['target_dates'] == np.datetime64('2020-03-02')).item()
        self.assertEqual(str(data['history_dates'][pos, -1]), '2020-02-29')
        self.assertEqual(len(np.unique(data['history_dates'][pos])), 28)

    def test_changing_labels_cannot_change_model_inputs(self):
        data = load_windows('DEU', 'C', 'development')
        before, cal_before = make_model_sequence(data)
        data['y_raw'][:] = -123456789.
        data['y_scaled'][:] = 987654321.
        after, cal_after = make_model_sequence(data)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(cal_before, cal_after)
        self.assertNotIn('target_flag_audit_only', data)
        np.testing.assert_array_equal(after[:, :, -1], data['x_scaled'][:, :, -1])

    def test_quality_filters_are_explicit_and_consistent(self):
        date = np.datetime64('2023-05-28')
        for country in ('FRA', 'DEU', 'BEL'):
            all_labels = load_windows(country, 'C', 'development', quality='all')
            original = load_windows(country, 'C', 'development', quality='N')
            common = load_windows(country, 'C', 'development', quality='common_N')
            self.assertEqual(len(all_labels['y_raw']), 363)
            self.assertEqual(len(common['y_raw']), 362)
            self.assertNotIn(date, common['target_dates'])
            self.assertEqual(len(original['y_raw']), 362 if country == 'DEU' else 363)

    def test_unknowns_remain_unknown_in_raw_arrays(self):
        data = load_windows('BEL', 'F', 'train')
        missing = data['available_mask'] == 0
        self.assertTrue(missing.any())
        self.assertTrue(np.isnan(data['x_raw'][missing]).all())
        self.assertTrue(np.isfinite(data['x_scaled']).all())
        observed_zero = (data['x_raw'] == 0)
        self.assertTrue(observed_zero.any())
        self.assertTrue((data['available_mask'][observed_zero] == 1).all())

    def test_2024_is_not_a_loadable_split(self):
        with self.assertRaises(ValueError):
            load_windows('FRA', 'C', '2024')


if __name__ == '__main__':
    unittest.main(verbosity=2)
