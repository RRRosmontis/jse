
from pathlib import Path
import copy
import json
import sys
import unittest

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from msgnet_adapter import DailyMSGNet,verify_author_source
from msgnet_experiment import load_phase,model_spec


class FakeNative(nn.Module):
    def forward(self,x,_marks,decoder,decoder_marks):
        assert decoder is None and decoder_marks is None
        output = torch.full((len(x),2,x.shape[-1]),-99999.)
        output[:,0,-1] = 99999.
        output[:,1,-1] = 2.
        return output


class BatchPoolingNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.received_sizes = []

    def forward(self,x,_marks,decoder,decoder_marks):
        self.received_sizes.append(len(x))
        output = torch.zeros((len(x),2,x.shape[-1]))
        output[:,1,-1] = x[:,0,-1].mean()
        return output


class MSGNetAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.config = json.loads((HERE/'configs/smoke/msgnet_fra.json').read_text(encoding='utf-8'))
        cls.source = verify_author_source()
        cls.batch = load_phase(cls.config,'C','train')
        cls.spec = model_spec(cls.config,'C',cls.batch,cls.source)

    def test_target_step_channel_and_scale(self):
        model = DailyMSGNet(self.spec)
        model.backbone = FakeNative()
        value = model(torch.zeros((2,28,52)),torch.zeros((2,6)))
        expected = (2*self.spec['feature_ci_scale']+self.spec['feature_ci_mean']-self.spec['target_mean'])/self.spec['target_scale']
        torch.testing.assert_close(value,torch.full((2,),expected),atol=1e-6,rtol=1e-6)

    def test_dimension_constraint_rejects_negative_kernel(self):
        spec = copy.deepcopy(self.spec)
        spec['native_model']['d_model'] = 32
        with self.assertRaisesRegex(ValueError,'d_model>=input_channels'):
            DailyMSGNet(spec)

    def test_real_graph_parameter_training_and_input_preservation(self):
        torch.manual_seed(11)
        model = DailyMSGNet(self.spec).train()
        x = torch.from_numpy(self.batch['sequence'][:2].copy())
        original = x.clone()
        prediction = model(x,torch.from_numpy(self.batch['known_target_calendar'][:2]))
        prediction.square().mean().backward()
        self.assertTrue(torch.isfinite(prediction).all().item())
        self.assertIsNotNone(model.backbone.model[0].gconv[0].nodevec1.grad)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()))
        torch.testing.assert_close(x,original,atol=0,rtol=0)

    def test_other_forecast_origins_cannot_affect_current_prediction(self):
        model = DailyMSGNet(self.spec).eval()
        model.backbone = BatchPoolingNative()
        x = torch.zeros((2,28,52))
        x[0,0,-1] = 1.
        x[1,0,-1] = 1000.
        calendar = torch.zeros((2,6))
        with torch.no_grad():
            together = model(x,calendar)
            alone = model(x[:1],calendar[:1])
        torch.testing.assert_close(together[:1],alone,atol=0,rtol=0)
        self.assertEqual(model.backbone.received_sizes,[1,1,1])

    def test_real_eval_batch_order_and_repeat_invariance(self):
        torch.manual_seed(11)
        model = DailyMSGNet(self.spec).eval()
        x = torch.from_numpy(self.batch['sequence'][:2].copy())
        calendar = torch.from_numpy(self.batch['known_target_calendar'][:2])
        state = torch.get_rng_state().clone()
        with torch.no_grad():
            a = model(x,calendar)
            b = torch.cat([model(x[i:i+1],calendar[i:i+1]) for i in range(2)])
            reverse = model(x.flip(0),calendar.flip(0)).flip(0)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(a,reverse,atol=1e-6,rtol=1e-6)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_constant_numerical_inputs_have_finite_predictions(self):
        model = DailyMSGNet(self.spec).eval()
        with torch.no_grad():
            prediction = model(torch.zeros((2,28,52)),torch.zeros((2,6)))
        self.assertTrue(torch.isfinite(prediction).all().item())

    def test_known_target_calendar_path(self):
        model = DailyMSGNet(self.spec)
        model.backbone = FakeNative()
        x = torch.zeros((2,28,52))
        calendar = torch.zeros((2,6))
        before = model(x,calendar)
        with torch.no_grad():
            model.calendar_head.weight[0,0] = 1.
        calendar[:,0] = 3.
        torch.testing.assert_close(model(x,calendar)-before,torch.full((2,),3.),atol=1e-6,rtol=1e-6)

    def test_sample_counts_and_original_source(self):
        self.assertEqual(len(load_phase(self.config,'L','train')['y_raw']),1061)
        self.assertEqual(len(load_phase(self.config,'L','validation')['y_raw']),361)
        self.assertEqual(len(load_phase(self.config,'C','development')['y_raw']),30)
        self.assertEqual(verify_author_source()['commit'],self.source['commit'])


if __name__=='__main__':
    unittest.main(verbosity=2)
