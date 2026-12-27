"""Analytical cases distinguish temporal dependence from edge-position bias."""
import unittest
from refine_reliability_analysis import exact_hit_probability

class ExactRejectionChecks(unittest.TestCase):
    def test_known_probabilities_and_linear_edge_bias(self):
        self.assertAlmostEqual(exact_hit_probability(6,3,[0,1],'scattered'),.8)
        self.assertAlmostEqual(exact_hit_probability(6,3,[0,1],'circular_block'),2/3)
        self.assertAlmostEqual(exact_hit_probability(6,3,[0,1],'linear_block'),.75)
        self.assertAlmostEqual(exact_hit_probability(6,3,[2,3],'linear_block'),.5)

    def test_circular_shift_invariance(self):
        probabilities=[exact_hit_probability(7,4,[(i+shift)%7 for i in [0,1,3]],'circular_block') for shift in range(7)]
        self.assertTrue(all(abs(v-probabilities[0])<1e-12 for v in probabilities))

    def test_no_evidence_and_rejection_extremes(self):
        for control in ['scattered','linear_block','circular_block']:
            self.assertEqual(exact_hit_probability(6,0,[1,3],control),1.)
            self.assertEqual(exact_hit_probability(6,6,[1,3],control),0.)
            self.assertEqual(exact_hit_probability(6,0,[],control),0.)

if __name__=='__main__':unittest.main()
