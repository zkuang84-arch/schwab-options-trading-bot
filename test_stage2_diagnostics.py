import datetime as dt
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import options_backtester as ob
import signal_diagnostics as sd


class _SyntheticStore:
    def __init__(self, daily_map):
        self._daily = daily_map

    def daily(self, ticker):
        return self._daily[ticker]

    def splits(self, ticker):
        return []


class TestStage2Diagnostics(unittest.TestCase):
    def test_newey_west_zero_lags_matches_iid_tstat_and_penalizes_autocorrelation(self):
        rng = np.random.default_rng(123)
        iid = rng.normal(0.01, 0.05, size=80)
        nw0 = sd.newey_west_tstat(iid, maxlags=0)
        expected_t = float(iid.mean() / (iid.std(ddof=1) / math.sqrt(len(iid))))
        self.assertAlmostEqual(nw0["t_stat"], expected_t, places=11)

        # Positive AR(1) series (phi=0.8) with positive mean -> HAC SE > i.i.d. SE, so |t_HAC| < |t_iid|
        eps = rng.normal(0.0, 0.02, size=200)
        ar = np.zeros(200)
        for t in range(1, 200):
            ar[t] = 0.8 * ar[t - 1] + eps[t]
        ar += 0.015
        nw_iid = sd.newey_west_tstat(ar, maxlags=0)
        nw_hac = sd.newey_west_tstat(ar, maxlags=5)
        self.assertLess(abs(nw_hac["t_stat"]), abs(nw_iid["t_stat"]))

    def test_daily_cohort_aggregation_eliminates_same_day_cross_ticker_inflation(self):
        dates = [dt.date(2025, 1, 2) + dt.timedelta(days=i) for i in range(30)]
        rows = []
        for idx, d in enumerate(dates):
            val = 0.02 if idx % 2 == 0 else -0.01
            # 10 identical signals on the same date across correlated tickers
            for k in range(10):
                rows.append({"date": d, "ticker": f"T{k}", "r5": val})
        df = pd.DataFrame(rows)
        stats = sd.daily_cohort_stats(df, "r5", maxlags=0)
        self.assertEqual(stats["n_signals"], 300)
        self.assertEqual(stats["n_days"], 30)
        # Naive t-stat is inflated by sqrt(10) (~3.16x) relative to unique daily cohorts!
        self.assertGreater(stats["t_naive"], stats["t_hac"] * 3.0)

    def test_evaluate_scan_aligns_forward_horizons_and_benchmarks(self):
        dates = pd.bdate_range("2025-01-02", periods=20)
        # Ticker AAA rises +1% per session: Close[0]=100, Close[1]=101, Close[5]=100*(1.01^5)
        aaa_closes = 100.0 * (1.01 ** np.arange(20))
        # SPY rises +0.5% per session
        spy_closes = 500.0 * (1.005 ** np.arange(20))

        def _frame(closes):
            return pd.DataFrame(
                {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1000.0},
                index=dates,
            )

        store = _SyntheticStore({"AAA": _frame(aaa_closes), "SPY": _frame(spy_closes)})
        sig_ts = pd.Timestamp("2025-01-02 10:00:00-05:00")
        # Entry spot at 10:00 ET is 99.0; same-day Close[0] is 100.0; next-day Close[1] is 101.0
        scan = {
            "AAA": {
                "decisions": [
                    {
                        "t": sig_ts.isoformat(),
                        "ticker": "AAA",
                        "candidates": [{"side": "call", "S": 99.0, "iv": 0.20}],
                    }
                ]
            }
        }
        df, summary = sd.evaluate_scan(scan, store, dt.date(2025, 1, 2), dt.date(2025, 1, 15), horizons=(1, 3, 5, 10))
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        # r0 uses same-day Close[0]=100.0; r1 MUST use next-day Close[1]=101.0 (NOT Close[0]!)
        self.assertAlmostEqual(row["r0"], 100.0 / 99.0 - 1.0, places=9)
        self.assertAlmostEqual(row["r1"], 101.0 / 99.0 - 1.0, places=9)
        self.assertAlmostEqual(row["r5"], float(aaa_closes[5]) / 99.0 - 1.0, places=9)
        # Timestamp-matched Close[0]->Close[1] excess vs SPY = 1.0% - 0.5% = +0.5%
        self.assertAlmostEqual(row["cc1"], 0.01, places=9)
        self.assertAlmostEqual(row["excess_spy1"], 0.005, places=9)
        # Non-signal control days on AAA ALSO rose +1.0%/day -> ctrl_diff1 == 0.0!
        self.assertAlmostEqual(row["ctrl_diff1"], 0.0, places=9)

    def test_scan_code_fingerprint_and_block_bootstrap(self):
        fp1 = ob.compute_scan_code_fingerprint()
        self.assertEqual(len(fp1), 12)
        with tempfile.TemporaryDirectory() as tmpdir:
            p = f"{tmpdir}/signal_generator.py"
            with open(p, "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")
            with patch.object(ob, "HERE", tmpdir), patch.object(ob, "SCAN_CODE_FILES", ("signal_generator.py",)):
                a = ob.compute_scan_code_fingerprint()
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write("x = 2\n")
                b = ob.compute_scan_code_fingerprint()
        self.assertNotEqual(a, b)

        rng = np.random.default_rng(7)
        rets = rng.normal(-0.0005, 0.008, size=250)
        bb = ob.block_bootstrap_daily(rets, block_size=10, n=2000, seed=7)
        self.assertEqual(bb["n_days"], 250)
        self.assertEqual(bb["block_size"], 10)
        self.assertLess(bb["ci95_annualized_pct"][0], bb["ci95_annualized_pct"][1])
        self.assertGreaterEqual(bb["finite_resample_prop_gt_0"], 0.0)
        self.assertLessEqual(bb["finite_resample_prop_gt_0"], 1.0)
        self.assertIn("simulation assumptions", bb["note"])


if __name__ == "__main__":
    unittest.main()
