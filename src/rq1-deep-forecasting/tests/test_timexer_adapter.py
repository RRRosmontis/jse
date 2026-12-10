
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from timexer_adapter import DailyTimeXer, verify_author_source
from timexer_experiment import load_phase, model_spec, baselines


class FakeNative(nn.Module):
    def forward(self, x, _marks, decoder, decoder_marks):
        assert decoder is None and decoder_marks is None
        result = torch.zeros((len(x), 2, 1))
        result[:, 0, 0] = 99999.
        result[:, 1, 0] = 2.
        return result


class TimeXerAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = json.loads((HERE/'configs/smoke/timexer_fra.json').read_text(encoding='utf-8'))
        cls.source = verify_author_source()
        cls.batch = load_phase(cls.config, 'L', 'train')
        cls.spec = model_spec(cls.config, 'L', cls.batch, cls.source)

    def test_selects_D_step_and_maps_two_different_scales(self):
        model = DailyTimeXer(self.spec)
        model.backbone = FakeNative()
        prediction = model(torch.zeros((2, 28, self.spec['input_channels'])), torch.zeros((2, 6)))
        expected = (2*self.spec['feature_ci_scale'] + self.spec['feature_ci_mean'] - self.spec['target_mean'])/self.spec['target_scale']
        torch.testing.assert_close(prediction, torch.full((2,), expected), atol=1e-6, rtol=1e-6)

    def test_known_target_calendar_has_an_explicit_path(self):
        model = DailyTimeXer(self.spec)
        model.backbone = FakeNative()
        x = torch.zeros((2, 28, self.spec['input_channels']))
        cal = torch.zeros((2, 6))
        before = model(x, cal)
        with torch.no_grad():
            model.calendar_head.weight[0, 0] = 1
        cal[:, 0] = 3.
        torch.testing.assert_close(model(x, cal)-before, torch.full((2,), 3.), atol=1e-6, rtol=1e-6)

    def test_real_backbone_forward_backward_and_input_preservation(self):
        model = DailyTimeXer(self.spec)
        x = torch.from_numpy(self.batch['sequence'][:2].copy())
        original = x.clone()
        cal = torch.from_numpy(self.batch['known_target_calendar'][:2])
        prediction = model(x, cal)
        prediction.square().mean().backward()
        self.assertEqual(prediction.shape, (2,))
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertTrue(any(p.grad is not None for p in model.backbone.parameters()))
        torch.testing.assert_close(x, original, rtol=0, atol=0)

    def test_weekly_baseline_uses_D_minus_7(self):
        batch = load_phase(self.config, 'C', 'development')
        frames = baselines(self.config, batch, 'development')
        weekly = next(f for f in frames if f.model.iloc[0] == 'weekly')
        dates = batch['target_dates']-np.timedelta64(7, 'D')
        for i, day in enumerate(dates):
            location = np.flatnonzero(batch['history_dates'][i] == day).item()
            self.assertEqual(weekly.y_pred.iloc[i], batch['x_raw'][i, location, -1])

    def test_author_files_stay_unchanged(self):
        self.assertEqual(verify_author_source()['commit'], self.source['commit'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
