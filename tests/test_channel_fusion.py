import unittest
import numpy as np
from core.channel_fusion import fuse_phase_channels


TAU = 2*np.pi


class PhaseFusionChecks(unittest.TestCase):
    def test_equal_noise_reduces_variance_and_wrap_seam(self):
        p = np.array([[TAU-.01], [.01], [TAU-.02], [.02]])
        v = np.ones_like(p)*.01
        f = fuse_phase_channels(p, v, np.ones_like(p, bool))
        self.assertLess(abs(np.angle(np.exp(1j*f['phase'][0]))), 1e-12)
        self.assertAlmostEqual(float(f['variance'][0]), .0025, places=6)
        self.assertEqual(int(f['n_contributors'][0]), 4)
        np.testing.assert_allclose(f['weights'], .25)
        self.assertAlmostEqual(float(f['variance_bound'][0]), .01, places=6)

    def test_inconsistent_channel_rejected_single_exact_and_no_information_invalid(self):
        p = np.array([[.1, 2., 0.], [.11, 2.1, 0.], [2., 2.2, 0.], [.12, 2.3, 0.]])
        v = np.full_like(p, .01)
        valid = np.array([[True, True, False], [True, False, False], [True, False, False], [True, False, False]])
        f = fuse_phase_channels(p, v, valid)
        self.assertEqual(f['weights'][2, 0], 0)
        self.assertEqual(f['phase'][1], p[0, 1]); self.assertEqual(f['variance'][1], v[0, 1])
        self.assertFalse(f['valid'][2]); self.assertTrue(np.isnan(f['phase'][2]))
        self.assertEqual(f['anchor_index'][2], 255)


if __name__ == '__main__':
    unittest.main()
