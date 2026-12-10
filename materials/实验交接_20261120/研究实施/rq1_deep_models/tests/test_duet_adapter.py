
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from duet_adapter import DailyDUET,verify_author_source
from duet_experiment import load_phase,model_spec


class FakeNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.aux_parameter = nn.Parameter(torch.tensor(0.25))
        self.channels_received = None

    def forward(self,x):
        self.channels_received = x.shape[-1]
        result = torch.full((len(x),2,x.shape[-1]),-99999.)
        result[:,0,-1] = 99999.
        result[:,1,-1] = 2.
        return result,self.aux_parameter.square()


class DUETAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = json.loads((HERE/'configs/smoke/duet_fra.json').read_text(encoding='utf-8'))
        cls.source = verify_author_source()
        cls.batch = load_phase(cls.config,'C','train')
        cls.spec = model_spec(cls.config,'C',cls.batch,cls.source)

    def test_target_step_channel_scale_and_all_inputs(self):
        model = DailyDUET(self.spec)
        model.backbone = FakeNative()
        prediction = model(torch.zeros((2,28,self.spec['input_channels'])),torch.zeros((2,6)))
        expected = (2*self.spec['feature_ci_scale']+self.spec['feature_ci_mean']-self.spec['target_mean'])/self.spec['target_scale']
        torch.testing.assert_close(prediction,torch.full((2,),expected),atol=1e-6,rtol=1e-6)
        self.assertEqual(model.backbone.channels_received,52)

    def test_auxiliary_loss_retains_gradient(self):
        model = DailyDUET(self.spec)
        model.backbone = FakeNative()
        prediction = model(torch.zeros((2,28,self.spec['input_channels'])),torch.zeros((2,6)))
        objective = prediction.abs().mean()+self.config['auxiliary_loss_weight']*model.last_auxiliary_loss
        objective.backward()
        torch.testing.assert_close(model.backbone.aux_parameter.grad,torch.tensor(0.5))

    def test_real_training_backward_and_input_preservation(self):
        torch.manual_seed(11)
        model = DailyDUET(self.spec).train()
        x = torch.from_numpy(self.batch['sequence'][:2].copy())
        original = x.clone()
        prediction = model(x,torch.from_numpy(self.batch['known_target_calendar'][:2]))
        (prediction.square().mean()+model.last_auxiliary_loss).backward()
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertTrue(torch.isfinite(model.last_auxiliary_loss).item())
        self.assertIsNotNone(model.backbone.cluster.gate.distribution_fit[0].weight.grad)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()))
        torch.testing.assert_close(x,original,atol=0,rtol=0)

    def test_eval_repeat_batch_order_and_rng_invariance(self):
        torch.manual_seed(11)
        model = DailyDUET(self.spec).eval()
        x = torch.from_numpy(self.batch['sequence'][:2].copy())
        calendar = torch.from_numpy(self.batch['known_target_calendar'][:2])
        state = torch.get_rng_state().clone()
        with torch.no_grad():
            together = model(x,calendar)
            separate = torch.cat([model(x[i:i+1],calendar[i:i+1]) for i in range(2)])
            reversed_values = model(x.flip(0),calendar.flip(0)).flip(0)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))
        torch.testing.assert_close(together,separate,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(together,reversed_values,atol=1e-6,rtol=1e-6)

    def test_known_target_calendar_path(self):
        model = DailyDUET(self.spec)
        model.backbone = FakeNative()
        x = torch.zeros((2,28,self.spec['input_channels']))
        calendar = torch.zeros((2,6))
        before = model(x,calendar)
        with torch.no_grad():
            model.calendar_head.weight[0,0] = 1.
        calendar[:,0] = 3.
        torch.testing.assert_close(model(x,calendar)-before,torch.full((2,),3.),atol=1e-6,rtol=1e-6)

    def test_same_sample_counts_and_original_source(self):
        self.assertEqual(len(load_phase(self.config,'L','train')['y_raw']),1061)
        self.assertEqual(len(load_phase(self.config,'L','validation')['y_raw']),361)
        self.assertEqual(len(load_phase(self.config,'C','development')['y_raw']),30)
        self.assertEqual(verify_author_source()['commit'],self.source['commit'])


if __name__=='__main__':
    unittest.main(verbosity=2)
