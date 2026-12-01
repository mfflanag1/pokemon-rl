"""F44 conditioning preserves native legal ratios while removing masked mass."""
import unittest
import torch
from metamon.rl.metamon_to_amago import MetamonDiscrete
from pokemon_metamon_runtime.runtime import LegalMetamonDiscrete

class LegalDistribution(unittest.TestCase):
    def test_conditions_native_clipping_not_raw_softmax(self):
        logits=torch.tensor([[[[-20.,2.,float('-inf'),0.,float('-inf')]]]])
        native=MetamonDiscrete(d_action=5)(logits)
        self.assertGreater(float(native.probs[...,2]),0.)
        fixed=LegalMetamonDiscrete(d_action=5)
        rng=torch.get_rng_state().clone();result=fixed(logits)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        expected=native.probs.clone();expected[...,2]=0;expected[...,4]=0;expected/=expected.sum(-1,keepdim=True)
        torch.testing.assert_close(result.probs,expected,atol=0,rtol=0)
        self.assertEqual(float(result.probs[...,2]),0.)
        self.assertGreater(float(result.probs[...,0]),1e-4)

    def test_single_legal_option_is_exact_without_rng_in_forward(self):
        logits=torch.full((1,1,3,13),float('-inf'));logits[...,6]=0.
        result=LegalMetamonDiscrete(d_action=13)(logits)
        self.assertTrue(torch.equal(result.probs[...,6],torch.ones(1,1,3)))
        self.assertEqual(int(torch.count_nonzero(result.probs)),3)

    def test_fail_closed_on_invalid_logits(self):
        fixed=LegalMetamonDiscrete(d_action=2)
        for values in ([float('-inf'),float('-inf')],[0,float('nan')],[0,float('inf')]):
            with self.subTest(values=values),self.assertRaises(ValueError):fixed(torch.tensor(values))
