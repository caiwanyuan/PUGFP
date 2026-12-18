import unittest
import numpy as np
from core.phase_pipeline import quadratures_to_phase, transport_quadratures_to_cell_center

class QuadratureTransportChecks(unittest.TestCase):
    def test_affine_fields_map_all_parities_to_the_same_raw_center(self):
        yy,xx=np.indices((6,7))
        expected=np.stack((10+.3*(2*xx+.5)+.2*(2*yy+.5),
                           -5+.1*(2*xx+.5)-.25*(2*yy+.5)),axis=-1)
        cov0=np.array([[2.,.4],[.4,1.]])
        cov=np.broadcast_to(cov0,(6,7,2,2))
        for row,col in ((0,0),(0,1),(1,0),(1,1)):
            q=np.stack((10+.3*(2*xx+col)+.2*(2*yy+row),
                        -5+.1*(2*xx+col)-.25*(2*yy+row)),axis=-1)
            result=transport_quadratures_to_cell_center(q,cov,np.ones((6,7),bool),(row,col))
            good=result['valid']
            np.testing.assert_allclose(result['quadratures'][good],expected[good],atol=1e-13)
            np.testing.assert_allclose(result['covariance'][good],np.broadcast_to(cov0,(good.sum(),2,2)),atol=1e-13)
            np.testing.assert_allclose(result['covariance_independent'][good],np.broadcast_to(.390625*cov0,(good.sum(),2,2)),atol=1e-13)

    def test_covariance_bound_dominates_arbitrary_spatial_correlations(self):
        rng=np.random.default_rng(27)
        weights=np.array([.5625,.1875,.1875,.0625])
        for _ in range(20):
            # A common latent noise vector induces arbitrary correlations
            # among the four native quadrature pairs.
            L=rng.normal(size=(4,2,7))
            cov=np.einsum('cik,cjk->cij',L,L).reshape(2,2,2,2)
            actual=np.einsum('ik,jk->ij',np.einsum('c,cik->ik',weights,L),np.einsum('c,cik->ik',weights,L))
            result=transport_quadratures_to_cell_center(np.ones((2,2,2)),cov,np.ones((2,2),bool),(0,0))
            self.assertTrue(result['valid'][0,0])
            self.assertGreaterEqual(np.linalg.eigvalsh(result['covariance'][0,0]-actual).min(),-1e-12)

    def test_invalid_support_roi_and_invalid_covariance_remain_invalid(self):
        q=np.ones((5,6,2));cov=np.broadcast_to(np.eye(2),(5,6,2,2)).copy()
        valid=np.ones((5,6),bool);valid[2,2]=False
        roi=np.ones_like(valid);roi[0,0]=False
        cov[3,4]=np.diag([-1.,1.])
        result=transport_quadratures_to_cell_center(q,cov,valid,(0,0),roi)
        for point in ((0,0),(1,1),(2,2),(2,3),(3,4),(4,0),(0,5)):
            self.assertFalse(result['valid'][point])
            self.assertTrue(np.isnan(result['quadratures'][point]).all())
            self.assertTrue(np.isnan(result['covariance'][point]).all())

    def test_phase_covariance_cross_term_matches_finite_difference_gradient(self):
        q=np.array([[12.,-8.],[0.,0.],[3.,4.]])
        cov=np.broadcast_to(np.array([[2.,.7],[.7,3.]]),(3,2,2)).copy()
        result=quadratures_to_phase(q,cov,b_min=1.)
        epsilon=1e-5;gradient=[]
        for axis in range(2):
            plus=q[0].copy();minus=q[0].copy()
            plus[axis]+=epsilon;minus[axis]-=epsilon
            gradient.append((np.arctan2(-plus[1],plus[0])-np.arctan2(-minus[1],minus[0]))/(2*epsilon))
        gradient=np.array(gradient)
        self.assertAlmostEqual(result['variance'][0],float(gradient@cov[0]@gradient),places=11)
        self.assertFalse(result['valid'][1]);self.assertTrue(np.isnan(result['phase'][1]))
        self.assertTrue(np.isinf(result['variance'][1]))

if __name__=="__main__": unittest.main()
