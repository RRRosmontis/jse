import importlib.util
import json
import sys
import tarfile
import unittest
from pathlib import Path

import numpy as np


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("e4a", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class E4aTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(__file__).resolve().parents[1]
        cls.base = base
        sys.path.insert(0, str(base / "src"))
        cls.mod = load_module(base / "src" / "e4a_pressure_decomposition.py")
        cls.protocol = json.loads((base / "protocols" / "e4a_pressure_decomposition_v1.json").read_text(encoding="utf-8"))

    def test_scenario_families_partition_all22(self):
        scenarios = [s for family in self.protocol["scenario_families"].values() for s in family]
        self.assertEqual(len(scenarios), 22)
        self.assertEqual(len(set(scenarios)), 22)
        self.assertEqual(len(self.protocol["scenario_families"]["random"]), 9)
        self.assertEqual(len(self.protocol["scenario_families"]["block"]), 9)
        self.assertEqual(len(self.protocol["scenario_families"]["delay"]), 3)

    def test_code_families_match_protocol_exactly(self):
        self.assertEqual(self.mod.FAMILIES, self.protocol["scenario_families"])
        self.assertEqual(self.mod.ALL_SCENARIOS, [s for f in self.protocol["scenario_families"].values() for s in f])

    def test_severe_sets_are_design_fixed(self):
        severe = self.protocol["severe_family_definitions"]
        self.assertEqual(severe["random"], "equal mean of random50_p101/random50_p202/random50_p303")
        self.assertEqual(severe["block"], "equal mean of block7_p101/block7_p202/block7_p303")
        self.assertEqual(severe["delay"], "delay7")

    def test_archive_has_264_payload_files(self):
        tar_path = self.base / "inputs" / "remote_pressure_method_predictions_20261125.tar.gz"
        with tarfile.open(tar_path, "r:gz") as archive:
            files = [m for m in archive.getmembers() if m.isfile()
                     and len(Path(m.name).parts) == 4
                     and Path(m.name).parts[2] == "method_predictions"
                   and m.name.endswith(".csv")]
        self.assertEqual(len(files), 264)
        self.assertTrue(all(m.name.endswith(".csv") for m in files))

    def test_holm_rows_uses_one_family(self):
        import pandas as pd
        frame = pd.DataFrame({
            "unit": ["a", "b", "c", "d"],
            "difference": [-1.0, 0.5, -0.2, 0.1],
            "p_value_unadjusted": [0.001, 0.02, 0.04, 0.2],
        })
        result = self.mod.holm_rows(frame, 4)
        self.assertEqual(len(result), 4)
        self.assertTrue(result.loc[result.unit == "a", "holm_reject_05"].iloc[0])
        self.assertAlmostEqual(result.loc[result.unit == "a", "holm_adjusted_p"].iloc[0], 0.004)

    def test_build_errors_averages_seeds_before_method_table(self):
        import pandas as pd
        raw = pd.DataFrame({
            "backbone": ["msgnet"] * 3, "training_mode": ["natural"] * 3,
            "country": ["FRA"] * 3, "target_date": pd.to_datetime(["2024-01-01"] * 3),
            "seed": [11, 22, 33], "scenario": ["natural"] * 3,
        })
        for method in self.mod.METHODS:
            raw[f"pred__{method}"] = [10.0, 14.0, 12.0]
        labels = pd.DataFrame({"country": ["FRA"], "target_date": pd.to_datetime(["2024-01-01"]), "y": [12.0]})
        strategy_rows, errors = self.mod.build_errors(raw, labels)
        self.assertEqual(strategy_rows, 3)
        self.assertEqual(len(errors), 8)
        row = errors[errors.method == "mono_full"].iloc[0]
        self.assertAlmostEqual(row.abs_error, 4.0 / 3.0)

    def test_simultaneous_interval_averages_countries_before_quantile(self):
        rng = np.random.default_rng(4)
        daily = np.column_stack([
            -0.5 + rng.normal(0, 0.05, 366),
            -0.4 + rng.normal(0, 0.05, 366),
            -0.6 + rng.normal(0, 0.05, 366),
        ])
        low, high = self.mod.simultaneous_interval(daily, 4, 14, 300, 20261105)
        self.assertLess(high, 0.0)

    def test_holm_requires_declared_family_size(self):
        import pandas as pd
        frame = pd.DataFrame({"difference": [-1.0, 0.1, 0.2],
                              "p_value_unadjusted": [0.01, 0.2, 0.3]})
        with self.assertRaises(ValueError):
            self.mod.holm_rows(frame, 4)

    def test_flat_stats_drops_nested_country_rows(self):
        stats = {"difference": -0.1, "country_rows": [{"country": "FRA"}]}
        self.assertEqual(self.mod.flat_stats(stats), {"difference": -0.1})

    def test_scalar_stats_negative_shift(self):
        rng = np.random.default_rng(5)
        daily = -0.5 + rng.normal(0, 0.05, 366)
        stats = self.mod.scalar_stats(daily, 14, 300, 20261105)
        self.assertLess(stats["ci95_high"], 0.0)
        self.assertLess(stats["p_value_unadjusted"], 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
