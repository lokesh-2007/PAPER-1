"""A counterexample checks why sample metrics cannot replace event outcomes."""
import unittest
import numpy as np
from benchmark_event_rejection import measures

class EventMetricChecks(unittest.TestCase):
    def test_equal_coverage_and_error_can_hide_different_event_recall(self):
        y=np.array([1,1,0,0,1,1,0,0])
        p=np.array([.9,.9,.1,.1,.9,.9,.1,.1])
        t=np.array([0.,1.,20.,21.,0.,1.,20.,21.])
        records=np.array(['A']*4+['B']*4)
        concentrated=np.array([1,1,0,0,0,0,1,1],dtype=bool)
        distributed=np.array([1,0,1,0,1,0,1,0],dtype=bool)
        args=(y,p,t,records,np.ones(8,dtype=bool),np.zeros(8))
        a=measures(*args,concentrated);b=measures(*args,distributed)
        self.assertEqual(a['coverage'],b['coverage'])
        self.assertEqual(a['accepted_error'],b['accepted_error'])
        self.assertEqual(a['window_f1'],b['window_f1'])
        self.assertEqual(a['event_hits'],1)
        self.assertEqual(b['event_hits'],2)

if __name__=='__main__':unittest.main()
