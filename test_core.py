"""Checks for strict threshold semantics, insufficiency and rank selection."""
import unittest
import numpy as np
from scipy.stats import binom
from core import rank_threshold, score, calibrate, choose_weight
class CoreTests(unittest.TestCase):
    def test_minimum(self):
        for a,n in [(.05,72),(.02,183)]:
            self.assertEqual(rank_threshold(np.arange(n-1),a,.025),(-np.inf,0))
            self.assertEqual(rank_threshold(np.arange(n),a,.025),(0.,1))
    def test_largest_rank(self):
        for n,a in [(600,.05),(400,.02)]:
            _,k=rank_threshold(np.arange(n),a,.025)
            self.assertLessEqual(binom.cdf(k-1,n,a),.025)
            self.assertGreater(binom.cdf(k,n,a),.025)
    def test_ties_and_fallback(self):
        p=np.tile([.1,.2,.3,.4],(300,1)); y=np.repeat([2,3],[100,200])
        t,_=calibrate(p,y,2); self.assertTrue(np.all(score(p,2)>=t))
        self.assertEqual(calibrate(p[:10],y[:10],0)[0],-np.inf)
    def test_score(self):
        self.assertAlmostEqual(score([[.1,.2,.3,.4]],2)[0],1.5)
        with self.assertRaises(ValueError): score([[.1,.2,.3,.3]])
    def test_pilot(self):
        p=np.tile([.1,.2,.3,.4],(300,1)); y=np.repeat([2,3],[100,200]); self.assertEqual(choose_weight(p,y),0)
if __name__=='__main__': unittest.main()
