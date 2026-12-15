import unittest

import numpy as np

from bearings.analysis import FS, W, features, metrics, read_data


class BearingTests(unittest.TestCase):
    def test_tone_and_gain(self):
        # Целое число периодов в окне, остаток второго окна отбрасывается.
        x = np.cos(2 * np.pi * 300 * np.arange(W + 50) / W)
        a, bands = features(x)
        b, scaled = features(3 * x)
        self.assertEqual(a.shape, (1, 12))
        self.assertAlmostEqual(a[0, 5], 300 * FS / W)
        self.assertAlmostEqual(bands[0, 1], 1)
        np.testing.assert_allclose(b[0, :2], 3 * a[0, :2])
        np.testing.assert_allclose(b[0, 2:], a[0, 2:], atol=1e-10)
        np.testing.assert_allclose(scaled, bands, atol=1e-10)

    def test_files(self):
        d = read_data()
        tr = d["train"]
        self.assertEqual((tr.sum(), (~tr).sum()), (678, 237))
        self.assertEqual(set(d["ids"][~tr]), {100, 108, 121, 133})
        self.assertEqual(len(np.unique(d["ids"][tr])), 12)
        self.assertEqual(d["records"][2][3], 485063)
        np.testing.assert_allclose(d["bands"].sum(axis=1), 1)
        for row in d["records"]:
            self.assertEqual(row[4], row[5] * W + row[6])

    def test_noise_and_undefined_metrics(self):
        x = np.arange(100).reshape(-1, 1)
        for y in [np.full(100, -1), np.zeros(100), np.r_[0, 0, 1, 1, np.full(96, -1)]]:
            self.assertTrue(np.isnan(metrics(x, y)[-2:]).all())
        a = metrics(x, np.repeat([0, 1, -1], [40, 40, 20]))
        self.assertEqual(a[0], 2)
        self.assertAlmostEqual(a[2], 0.2)
        self.assertTrue(np.isfinite(a[-2:]).all())


if __name__ == "__main__":
    unittest.main()
