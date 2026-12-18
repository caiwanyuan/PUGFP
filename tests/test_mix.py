"""检查实测数据的一致性，避免把不同评价区的覆盖率混用。"""
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from analysis_mix import ROOT, check_fusion, check_roi_versions, read_csv, summarize_coverage
from mix_io import read_roi
from plots.weights import summarize


class MixChecks(unittest.TestCase):
    def test_measured_columns(self):
        cfg = json.loads((ROOT/'experiment_mixed.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            result = check_fusion(ROOT/'data/mix', Path(tmp), cfg['phase_config'])
        self.assertEqual(result['columns'], 1000)
        self.assertLess(result['max_weight_abs_diff'], 1e-6)
        self.assertLess(result['max_sigma_diff_rad'], 1e-8)
        self.assertLess(result['max_phase_circular_diff_rad'], 5e-5)

    def test_coverage_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = check_roi_versions(ROOT/'data/mix', Path(tmp))
            self.assertEqual([r['union_roi_pixels'] for r in rows], [663592]*2 + [633003]*2)
            self.assertEqual([r['phase_valid_pixels'] for r in rows], [657546]*2 + [627007]*2)
            counts = read_csv(ROOT/'data/mix/coverage_by_capture.csv')
            summarize_coverage(counts, Path(tmp), compare_paper=True)
            audit = read_csv(Path(tmp)/'coverage_check.csv')
            self.assertEqual(len(audit), 24)
            self.assertEqual([(r['method'],r['roi']) for r in audit if r['same_at_2_decimals']=='False'],
                             [('ols_select_partial','union'), ('ols_fusion','union')])

    def test_overlapping_materials_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'m.npz'
            ones = np.ones((3,4), bool)
            np.savez(path, standard_plane=ones, metal=ones)
            with self.assertRaises(ValueError):
                read_roi(path)

    def test_mean_weights_include_zero_and_reorder(self):
        a = np.ones((1,3), bool)
        w = np.zeros((4,1,3))
        w[1,0,0] = 1.0  # 135 degrees
        w[3,0,1] = 1.0  # 90 degrees
        w[0,0,2] = 1.0  # invalid phase
        row, _ = summarize('x',24,'metal',a,np.array([[True,True,False]]),w,None)
        self.assertEqual([row[f'mean_w{n}_pct'] for n in (0,45,90,135)], [0,0,50,50])
