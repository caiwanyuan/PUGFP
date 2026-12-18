import unittest

import numpy as np

from core.ols_phase import fit_ols_phase, phase_design


class OLSPhaseChecks(unittest.TestCase):
    def test_complete_noise_free_and_closed_form_variance_both_signs(self):
        phi = np.array([.1, 2., 5.8])
        beta = np.stack((np.full(3, 120.), 60*np.cos(phi), -60*np.sin(phi)), axis=1)
        for sign in (-1, 1):
            y = phase_design(12, sign) @ beta.T
            fit = fit_ols_phase(y, sigma=2., phase_step_sign=sign)
            self.assertTrue(fit['valid'].all())
            np.testing.assert_allclose(fit['beta'], beta, atol=1e-12)
            np.testing.assert_allclose(np.angle(np.exp(1j*(fit['phase']-phi))), 0, atol=1e-12)
            np.testing.assert_allclose(fit['phase_variance_proxy'], 2*4/(12*60**2), atol=1e-15)

    def test_partial_saturation_uses_only_reliable_samples(self):
        phi = .4
        beta = np.array([180., 115*np.cos(phi), -115*np.sin(phi)])
        y = np.clip((phase_design(12) @ beta)[:, None], 0, 255)
        fit = fit_ols_phase(y, sigma=2.)
        self.assertTrue(fit['valid'][0])
        self.assertGreater(fit['clipped_count'][0], 0)
        np.testing.assert_allclose(fit['beta'][0], beta, atol=1e-11)
        self.assertAlmostEqual(fit['phase'][0], phi, places=12)
        inside = y[:, 0] < 255
        x = phase_design(12)[inside]
        np.testing.assert_allclose(fit['beta_covariance'][0], 4*np.linalg.inv(x.T@x), atol=1e-13)

    def test_heteroscedastic_covariance_still_uses_ols_coefficients(self):
        x = phase_design(12)
        y = (100+40*np.cos(np.arange(12)*2*np.pi/12+.5)+np.linspace(-1, 1, 12))[:, None]
        sigma = np.linspace(.5, 3, 12)[:, None]
        fit = fit_ols_phase(y, sigma=sigma)
        inverse = np.linalg.inv(x.T@x)
        np.testing.assert_allclose(fit['beta'][0], inverse@x.T@y[:, 0], atol=1e-12)
        expected = inverse@x.T@np.diag(sigma[:, 0]**2)@x@inverse
        np.testing.assert_allclose(fit['beta_covariance'][0], expected, atol=1e-13)

    def test_constant_and_insufficient_support_are_invalid(self):
        y = np.column_stack((np.full(12, 100.), np.full(12, 255.), np.full(12, np.nan)))
        fit = fit_ols_phase(y)
        self.assertFalse(fit['valid'].any())
        self.assertTrue(np.isnan(fit['phase']).all())
        self.assertTrue(np.isinf(fit['phase_variance_proxy']).all())

    def test_realized_noise_matches_local_prediction(self):
        rng = np.random.default_rng(123)
        phi, amplitude, sigma, repeats = .7, 35., 1.5, 2000
        y = 100+amplitude*np.cos(np.arange(12)[:, None]*2*np.pi/12+phi)+rng.normal(0, sigma, (12,repeats))
        fit = fit_ols_phase(y, sigma=sigma)
        error = np.angle(np.exp(1j*(fit['phase']-phi)))
        ratio = np.var(error, ddof=1)/np.mean(fit['phase_variance_proxy'])
        self.assertLess(abs(ratio-1), .12)


if __name__ == '__main__':
    unittest.main()
