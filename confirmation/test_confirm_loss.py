import unittest
import numpy as np
from scipy import sparse
from confirm_loss import split, permute, exact_p, holm

class ConfirmationTests(unittest.TestCase):
    def test_partition(self):
        full=sparse.csr_matrix(np.ones((4,10),np.float32))
        train,test=split(full)
        self.assertEqual((train.nnz,test.nnz),(32,8))
        self.assertEqual(train.multiply(test).nnz,0)
        self.assertEqual((train+test!=full).nnz,0)
        self.assertEqual((split(full)[0]!=train).nnz,0)
    def test_strength(self):
        w=np.array([.6,1.,1.4,1.,1.2,.8])
        p=permute(w,{0:[0,2],1:[4,5]},np.array([.8,0,.2,0,.9,.1]))
        np.testing.assert_equal(p,[1.4,1.,.6,1.,.8,1.2])
        np.testing.assert_equal(np.sort(p),np.sort(w))
    def test_stats(self):
        self.assertEqual(exact_p([1]*8),2/256)
        self.assertEqual(holm({'u':.01,'s':.03}),{'u':.02,'s':.03})

if __name__=='__main__':unittest.main()
