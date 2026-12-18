import ast
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from algo import strategy_config_from_env
from helpers import (StrategyConfig, calculate_signal_target, is_paper_account, nyse_sessions,
                     prepare_research_data, run_single_iteration, export_strategy_json)


class FakeAPI:
    def __init__(self):
        self.orders = []
        self.status = "filled"

    def get_account(self):
        return SimpleNamespace(id="test", equity="100000", cash="1000",
                               buying_power="200000", trading_blocked=False)

    def list_positions(self):
        return [SimpleNamespace(symbol="SGOV", qty="100"),
                SimpleNamespace(symbol="OTHER", qty="25")]

    def get_clock(self):
        return SimpleNamespace(is_open=True)

    def list_orders(self):
        return []

    def submit_order(self, **order):
        self.orders.append(order)
        return SimpleNamespace(id=str(len(self.orders)))

    def get_order(self, order_id):
        return SimpleNamespace(status=self.status)


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.state = Path(self.temp.name) / "state.json"
        self.cfg = StrategyConfig()
        rng = np.random.default_rng(123)
        dates = nyse_sessions("2023-01-01", "2026-09-30")
        self.prices = pd.DataFrame(100 * np.exp(np.cumsum(
            rng.normal(0.001, 0.01, (len(dates), 6)), axis=0)),
            index=dates, columns=[*self.cfg.universe, self.cfg.cash])
        self.api = FakeAPI()

    def run_iteration(self, **kwargs):
        now = kwargs.pop("now", "2026-09-30 10:00")
        return run_single_iteration(self.api, prices=self.prices,
                                    execution_prices=self.prices.iloc[-2],
                                    state_path=self.state, now=now, **kwargs)

    def test_preview_uses_total_equity_and_completed_month(self):
        result = self.run_iteration(equity_fraction=0.25)
        self.assertEqual(result["allocation_value"], 25000)
        self.assertEqual(result["signal_date"], "2026-09-29")
        self.assertGreater(sum(result["target_values"].values()), 0)
        self.assertGreaterEqual(result["target_weights"][self.cfg.cash], 0)
        self.assertEqual(self.api.orders, [])
        self.assertFalse(self.state.exists())
        self.assertNotIn("OTHER", [o["symbol"] for o in result["orders"]])
        self.assertIn("SPY", result["target_weights"])
        self.assertIn("SGOV", result["target_weights"])
        self.assertLessEqual(sum(result["target_weights"].values()), 1.0 + 1e-9)

    def test_strategy_environment_defaults_and_leverage_override(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(strategy_config_from_env(), self.cfg)
        with patch.dict("os.environ", {
            "CASH_ETF": "BIL",
            "ETF_UNIVERSE": "QQQ,VXUS,TLT,GLD,VNQ",
            "USE_MOMENTUM_LEVERAGE_GATE": "true",
            "MAX_GROSS_EXPOSURE": "1.5",
        }, clear=True):
            config = strategy_config_from_env()
        self.assertEqual(config.universe[0], "QQQ")
        self.assertEqual(config.cash, "BIL")
        self.assertTrue(config.use_momentum_leverage_gate)
        self.assertEqual(config.max_gross_exposure, 1.5)

    def test_missing_previous_session_is_not_used_for_orders(self):
        self.prices = self.prices.drop(pd.Timestamp("2026-09-29"))
        with self.assertRaisesRegex(ValueError, "stale or missing"):
            self.run_iteration(is_live_trade=True)
        self.assertEqual(self.api.orders, [])

    def test_live_switch_requires_reconciling_held_retired_etf(self):
        self.state.write_text(json.dumps({"account_id": "test", "selected": ["QQQ"]}))
        self.api.list_positions = lambda: [SimpleNamespace(symbol="QQQ", qty="2")]
        self.assertTrue(self.run_iteration()["target_weights"])
        with self.assertRaisesRegex(RuntimeError, "still held.*QQQ"):
            self.run_iteration(is_live_trade=True)
        self.assertEqual(self.api.orders, [])

    def test_monthly_gate_and_force(self):
        self.assertEqual(self.run_iteration(is_live_trade=True)["status"], "rebalanced")
        count = len(self.api.orders)
        self.assertEqual(self.run_iteration(is_live_trade=True)["reason"], "already_rebalanced_this_month")
        self.assertEqual(len(self.api.orders), count)
        forced = self.run_iteration(force_rebalance=True)
        self.assertEqual(forced["signal_date"], "2026-09-29")
        sides = [o["side"] for o in self.api.orders]
        self.assertEqual(sides, sorted(sides, key=lambda s: s != "sell"))

    def test_failed_order_blocks_repeat_even_when_forced(self):
        self.api.status = "rejected"
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.run_iteration(is_live_trade=True)
        with self.assertRaisesRegex(RuntimeError, "Unfinished"):
            self.run_iteration(is_live_trade=True, force_rebalance=True)
        self.assertEqual(len(self.api.orders), 1)
        self.assertNotIn("last_rebalance_month", json.loads(self.state.read_text()))

    def test_closed_market_queues_and_reconciles_orders(self):
        self.api.get_clock = lambda: SimpleNamespace(is_open=False)
        result = self.run_iteration(is_live_trade=True)
        self.assertEqual(result["status"], "orders_queued")
        self.assertEqual(result["reason"], "orders_queued_for_next_session")
        self.assertTrue(result["weights"])
        self.assertTrue(result["orders"])
        self.assertTrue(result["meta"]["trade_today"])
        self.assertEqual(len(self.api.orders), len(result["orders"]))
        state = json.loads(self.state.read_text())
        self.assertTrue(state["pending"]["submission_complete"])
        submitted_count = len(self.api.orders)
        self.api.status = "accepted"
        pending = self.run_iteration(is_live_trade=True)
        self.assertEqual(pending["status"], "pending")
        self.assertEqual(len(self.api.orders), submitted_count)
        self.api.status = "filled"
        reconciled = self.run_iteration(is_live_trade=True)
        self.assertEqual(reconciled["reason"], "queued_orders_filled")
        self.assertIsNone(json.loads(self.state.read_text())["pending"])

    def test_paper_account_setting(self):
        with patch.dict("os.environ", {"ALPACA_PAPER": "true"}):
            self.assertTrue(is_paper_account())
        with patch.dict("os.environ", {"ALPACA_PAPER": "false"}):
            self.assertFalse(is_paper_account())

    def test_observe_cadence_and_snapshot_do_not_write_state(self):
        result = self.run_iteration(persist_state=False, now="2026-09-21 10:00")
        self.assertEqual(result["reason"], "not_scheduled_rebalance_day")
        self.assertFalse(result["meta"]["trade_today"])
        snapshot = self.run_iteration(persist_state=False, force_rebalance=True)
        self.assertTrue(snapshot["weights"])
        self.assertEqual(list(Path(self.temp.name).iterdir()), [])
        self.assertEqual(self.api.orders, [])

    def test_paper_simulation_persists_without_orders(self):
        result = self.run_iteration(is_live_trade=False, persist_state=True)
        self.assertEqual(result["status"], "simulated")
        self.assertTrue(result["meta"]["trade_today"])
        self.assertEqual(self.api.orders, [])
        self.assertEqual(self.run_iteration(persist_state=True)["reason"], "already_rebalanced_this_month")

    def test_export_matches_rotation_weights(self):
        result = self.run_iteration()
        path = str(Path(self.temp.name) / "export.json")
        payload = export_strategy_json(result, output_path=path, trade_today=False)
        self.assertEqual(payload["holding_period_days"], 30)
        self.assertEqual(payload["strategy"], "etf-adaptive-rotation")
        self.assertFalse(payload["trade_today"])
        self.assertEqual({p["symbol"]: p["target_weight"] for p in payload["positions"]},
                         {s: w for s, w in result["weights"].items() if abs(w) > 1e-12})
        self.assertEqual(json.loads(Path(path).read_text()), payload)

    def test_notebook_calculation_parity(self):
        notebook = Path(__file__).resolve().parents[1] / "backtest/strategy/diversified_etf_rotation_backtest.ipynb"
        cells = json.loads(notebook.read_text())["cells"]
        names = {"calculate_momentum", "calculate_trend_filter", "calculate_volatility",
                 "calculate_leverage_momentum", "prepare_research_data", "rebalance_schedule",
                 "generate_global_selection", "apply_high_vol_adjustment",
                 "calculate_pre_leverage_weights", "apply_vol_target"}
        definitions = []
        for cell in cells:
            if cell["cell_type"] == "code":
                definitions.extend(node for node in ast.parse("".join(cell["source"])).body
                                   if isinstance(node, ast.FunctionDef) and node.name in names)
        namespace = {"np": np, "pd": pd}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(notebook), "exec"), namespace)
        expected = namespace["prepare_research_data"](self.prices, self.cfg)
        actual = prepare_research_data(self.prices, self.cfg)
        for key in actual:
            if isinstance(actual[key], dict):
                for subkey in actual[key]:
                    pd.testing.assert_frame_equal(actual[key][subkey], expected[key][subkey])
            else:
                pd.testing.assert_frame_equal(actual[key], expected[key])
        sessions = self.prices.index
        month_ends = pd.Series(sessions, index=sessions).resample("ME").last()
        schedule = namespace["rebalance_schedule"](
            self.prices, pd.DatetimeIndex(month_ends), self.cfg
        )
        selection = namespace["generate_global_selection"](
            expected, pd.DatetimeIndex(schedule), self.cfg
        )
        configs = (self.cfg, replace(
            self.cfg, max_gross_exposure=1.50, use_momentum_leverage_gate=True
        ))
        for config in configs:
            targets, diagnostics = namespace["apply_vol_target"](
                selection, expected, self.prices, config
            )
            for date in schedule.tail(6):
                with self.subTest(date=date, cap=config.max_gross_exposure):
                    latest = calculate_signal_target(
                        self.prices.loc[:date], actual, date, config
                    )
                    for symbol in config.universe:
                        self.assertAlmostEqual(
                            latest["risky"].get(symbol, 0), targets.at[date, symbol]
                        )
                    self.assertEqual(
                        latest["momentum_leverage_state"],
                        diagnostics.at[date, "Momentum_Leverage_State"],
                    )
                    self.assertAlmostEqual(
                        latest["current_gross_cap"], diagnostics.at[date, "Current_Gross_Cap"]
                    )
