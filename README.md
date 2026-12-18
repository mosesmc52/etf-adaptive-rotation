# adaptive-etf-rotation
 Transparent multi-asset ETF rotation using multi-horizon momentum, trend filters, rank, hysteresis, inverse-volatility sizing, and volatility targeting.

Install with `poetry install --no-root`. Set `ALPACA_KEY_ID`,
`ALPACA_SECRET_KEY`, and `ALPACA_PAPER` (defaults to `true`) in the environment
or `.env`.

Strategy settings are read in `algo.py` and passed as `config` to
`run_single_iteration`. Environment variables and their defaults:

```dotenv
ETF_UNIVERSE=SPY,VXUS,TLT,GLD,VNQ
CASH_ETF=SGOV
HISTORY_START=2007-01-01
TOP_N=2
EXIT_RANK=5
MOMENTUM_LOOKBACKS=63,126,252
MOMENTUM_WEIGHTS=0.50,0.30,0.20
TREND_MA=150
VOL_LOOKBACK=20
TARGET_VOL=0.20
MAX_GROSS_EXPOSURE=1.00
USE_MOMENTUM_LEVERAGE_GATE=false
NORMAL_GROSS_CAP=1.00
LEVERAGE_MOMENTUM_LOOKBACKS=63,126,252
LEVERAGE_ON_REQUIRED_POSITIVE=3
LEVERAGE_OFF_MIN_POSITIVE=2
HIGH_VOL_ADJUSTMENT_ENABLED=true
HIGH_VOL_THRESHOLD=1.20
HIGH_VOL_WEIGHT_MULTIPLIER=0.40
HIGH_VOL_REFERENCE_LOOKBACK=252
USE_EMA_SMOOTHING=true
EMA_ALPHA=0.30
USE_HYSTERESIS=true
EQUITY_FRACTION=1.0
APP_STATE=OBSERVE
FORCED_REBALANCE=false
```

Lists use comma-separated values. Booleans accept `true/false`, `yes/no`, or
`1/0`. Existing environment variables take precedence over `.env`. CLI options
override environment defaults; `--no-force-rebalance` disables forced rebalancing.
`FORCE_REBALANCE` remains a fallback alias for `FORCED_REBALANCE`.
`STATE_PATH` optionally overrides the journal path.

The Docker scheduler runs at 10:00 America/New_York on weekdays. With
`FORCED_REBALANCE=false`, the strategy acts only on the final NYSE trading
session of each month and uses the most recent completed daily prices (normally
the prior session). `FORCED_REBALANCE=true` bypasses this calendar gate. Restore
it to `false` after a successful forced run, or every weekday run can rebalance.
When LIVE runs while the market is closed, it calculates its targets and submits
DAY market orders to Alpaca. Alpaca queues these orders for the next trading
session. The state journal retains their order IDs and blocks duplicate orders;
later runs reconcile them as pending, filled, canceled, expired, or rejected.

Observe: `APP_STATE=OBSERVE poetry run python algo.py --equity-fraction 0.5`

Submit to the configured account: `APP_STATE=LIVE poetry run python algo.py --equity-fraction 0.5`

`APP_STATE` must be `LIVE`, `PAPER`, or `OBSERVE` (`RUN_MODE` is a fallback).
Following the reporting workflow, only LIVE submits orders. `ALPACA_PAPER`
independently selects the broker endpoint: LIVE with ALPACA_PAPER=true submits
to Alpaca's paper account. PAPER simulates allocations and persists monthly
completion in a separate default simulation journal without submitting orders.
OBSERVE changes no journal files and signals trading only on the final NYSE
session of the month, unless forced. Off-schedule observations still calculate
current allocations for reports while retaining `trade_today=false`.

Set `EMAIL_POSITIONS=true` to send HTML reports using `SES.py`. Configure
`FROM_ADDRESS`, comma-separated `TO_ADDRESSES`, `AWS_SES_REGION_NAME`,
`AWS_SES_ACCESS_KEY_ID`, and `AWS_SES_SECRET_ACCESS_KEY`.

Set `SYNC_STRATEGY_JSON_TO_SPACES=true` to export `etf-adaptive-rotation.json`
and upload it using the existing Spaces helper. Configure `SPACES_REGION`,
`SPACES_BUCKET`, `SPACES_KEY`, and `SPACES_SECRET`; `SPACES_OBJECT_KEY_PATH`
optionally prefixes the filename. Both integrations default to disabled.
`.example.env` includes the settings and credential placeholders.

`algo.py` constructs the adapter and reports portfolio value.
`helpers.run_single_iteration(api, equity_fraction=1.0, is_live_trade=False,
force_rebalance=False)` implements the notebook strategy. The fraction applies
to total account equity. Strategy-symbol holdings are managed in full; other
symbols are left alone. Do not share strategy symbols with another strategy.

By default, the strategy trades on the final NYSE session of the month using the
latest completed session as its signal. This avoids using that day's closing
price before it exists. `--force-rebalance` bypasses the monthly calendar gate.
Preview runs do not mark a month traded.
Alpaca adjusted daily bars drive signals; unadjusted recent closes estimate order
quantities. Results can differ from the notebook's Yahoo data and simulated fills.
The default matches the notebook's unlevered SPY top-two variant. To opt into
its gated leverage variant, set `USE_MOMENTUM_LEVERAGE_GATE=true` and
`MAX_GROSS_EXPOSURE=1.50`. With the gate enabled, exposure can exceed
`NORMAL_GROSS_CAP=1.00` after every selected ETF shows positive returns across
all three leverage momentum horizons. The gate stays on while every selected
ETF has at least two positive horizons. If the gate is disabled and the cap is
raised above 1.00, volatility targeting can use leverage without the momentum
check. Target caps apply at rebalance. Actual exposure can drift with prices.
The strategy replays signals from the NYSE session before each historical
month-end rebalance to reproduce selection and gate state. During leverage,
the cash ETF stays at zero and `financing_value` reports the amount above 100%.

If you switch `CASH_ETF` from BIL to SGOV, review any BIL held for the strategy
before the next live rebalance. The switch leaves existing BIL outside the
strategy's order plan.

Before switching an existing QQQ allocation to SPY, reconcile any QQQ still
held for this strategy. Symbols outside the configured universe are left alone.
If the journal identifies an ETF that was previously selected and is still
held outside the new universe, a `LIVE` run stops before submitting new orders.

Keep the account-specific `.rotation-state-*.json` file on persistent storage
(or supply `--state-path`). It records monthly completion and selection history.
Orders execute sells first and wait for fills. A failure or timeout leaves a
pending journal and blocks further submissions, including forced runs. Reconcile
the journal against broker orders and positions before clearing its `pending`
field; submission may have succeeded even if the response was interrupted.

Run checks with `poetry run python -m unittest discover -s tests -v`.
