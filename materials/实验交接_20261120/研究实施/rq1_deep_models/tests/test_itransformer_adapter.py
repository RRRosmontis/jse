
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from itransformer_adapter import DailyITransformer, verify_author_source
from itransformer_experiment import load_phase, model_spec


class FakeNative(nn.Module):
    def forward(self, x, _marks, decoder, decoder_marks):
        assert decoder is None and decoder_marks is None
        result = torch.full((len(x), 2, x.shape[-1]), -99999.)
        result[:, 0, -1] = 99999.
        result[:, 1, -1] = 2.
        return result


class ITransformerAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = json.loads((HERE/'configs/smoke/itransformer_fra.json').read_text(encoding='utf-8'))
        cls.source = verify_author_source()
        cls.batch = load_phase(cls.config, 'C', 'train')
        cls.spec = model_spec(cls.config, 'C', cls.batch, cls.source)

    def test_second_step_last_channel_and_scale_conversion(self):
        model = DailyITransformer(self.spec)
        model.backbone = FakeNative()
        prediction = model(torch.zeros((2,28,self.spec['input_channels'])), torch.zeros((2,6)))
        expected = (2*self.spec['feature_ci_scale']+self.spec['feature_ci_mean']-self.spec['target_mean'])/self.spec['target_scale']
        torch.testing.assert_close(prediction, torch.full((2,), expected), atol=1e-6, rtol=1e-6)

    def test_known_target_calendar_path(self):
        model = DailyITransformer(self.spec)
        model.backbone = FakeNative()
        x = torch.zeros((2,28,self.spec['input_channels']))
        calendar = torch.zeros((2,6))
        before = model(x,calendar)
        with torch.no_grad():
            model.calendar_head.weight[0,0] = 1.
        calendar[:,0] = 3.
        torch.testing.assert_close(model(x,calendar)-before, torch.full((2,),3.), atol=1e-6,rtol=1e-6)

    def test_real_model_backward_and_cross_input_dependency(self):
        torch.manual_seed(11)
        model = DailyITransformer(self.spec).eval()
        # The author's in-place normalization does not support input attribution
        # gradients. Training inputs have requires_grad=False, as in this task.
        x = torch.tensor(self.batch['sequence'][:2])
        original = x.clone()
        calendar = torch.from_numpy(self.batch['known_target_calendar'][:2])
        prediction = model(x,calendar)
        prediction.sum().backward()
        neighbor = self.spec['input_names'].index('neighbor_ci_BEL')
        perturbed = x.clone()
        perturbed[0,-1,neighbor] += 3.
        with torch.no_grad():
            changed_prediction = model(perturbed,calendar)
        self.assertNotEqual(changed_prediction[0].item(),prediction[0].item())
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertTrue(any(p.grad is not None for p in model.backbone.parameters()))
        torch.testing.assert_close(x.detach(),original,atol=0,rtol=0)

    def test_own_source_and_data_do_not_depend_on_timexer_import(self):
        self.assertIn('iTransformer', self.source['repository'])
        self.assertNotIn('_rq1_author_timexer_model',sys.modules)
        self.assertEqual(verify_author_source()['commit'],self.source['commit'])

    def test_identical_sample_selection_and_preprocessing_with_timexer(self):
        previous = json.loads((HERE/'configs/smoke/timexer_fra.json').read_text(encoding='utf-8'))
        for field in ['data_directory','country','quality','seed','batch_size','max_epochs',
                      'learning_rate','weight_decay','development_max_samples']:
            self.assertEqual(self.config[field],previous[field])
        self.assertEqual(len(load_phase(self.config,'L','train')['y_raw']),1061)
        self.assertEqual(len(load_phase(self.config,'C','validation')['y_raw']),361)
        self.assertEqual(len(load_phase(self.config,'C','development')['y_raw']),30)


if __name__ == '__main__':
    unittest.main(verbosity=2)
