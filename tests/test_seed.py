import unittest
import math
import numpy as np
from src.seed_bound import matrices, coefficients, log_bound, product, cutoff

class SeedTests(unittest.TestCase):
    def test_metric_and_shear(self):
        for z in [-15+0j,-3+20j,-3-20j,20j]:
            for j in [1,4,10]:
                a,b=coefficients(z,j)
                A,U,H=matrices(z,j)
                self.assertGreater(np.linalg.eigvalsh(H)[0],0.)
                np.testing.assert_allclose(U.conj().T@H@U,H,atol=1e-13)
                S=np.array([[1,0],[2*a,1]],complex)
                np.testing.assert_allclose(U@S,A,atol=1e-13)
                L=np.linalg.cholesky(H).conj().T
                expected=math.exp(math.asinh(a/math.sqrt(1-b*b)))
                self.assertAlmostEqual(np.linalg.norm(L@S@np.linalg.inv(L),2),expected,places=12)
    def test_subinterval(self):
        rng=np.random.default_rng(42)
        for _ in range(200):
            R=float(rng.uniform(20,500)); angle=float(rng.uniform(-math.pi/2,math.pi/2))
            z=complex(-R*math.cos(angle),R*math.sin(angle))
            n=int(rng.integers(1,max(2,int(min(R*.8,math.sqrt(R)*5)))))
            m=int(rng.integers(1,n+1))
            self.assertLessEqual(math.log(np.linalg.norm(product(z,m,n),2)),log_bound(z,m,n)+1e-10)
    def test_cutoff(self):
        for z in [-100+0j,-1+100j,100j,-1-100j]:
            n,lb=cutoff(z,cap=10,limit=1000)
            self.assertLessEqual(lb,math.log(10))
            self.assertGreater(log_bound(z,1,n+1),math.log(10))
    def test_empty(self):
        self.assertEqual(log_bound(-10+2j,5,4),0.)
        np.testing.assert_array_equal(product(-10+2j,5,4),np.eye(2))

if __name__=='__main__': unittest.main()
