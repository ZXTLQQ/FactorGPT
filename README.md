# FactorGPT 2.0

**Leakage-aware, cost-aware, and auditable A-share factor research.**

FactorGPT is a research platform for building causal features, training reproducible models, and evaluating portfolios under explicit execution assumptions. It prioritizes trustworthy evidence over model complexity: point-in-time data, a shared information clock, isolated walk-forward evaluation, and trade-level audit artifacts are built into the main workflow.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![CI](https://github.com/ZXTLQQ/FactorGPT/actions/workflows/ci.yml/badge.svg)](https://github.com/ZXTLQQ/FactorGPT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![FactorGPT architecture and information flow](docs/assets/architecture.png)

## Why FactorGPT 2.0

Version 2.0 is a ground-up rebuild. It removes static survivorship-biased universes, present-day industry and market-cap snapshots, inconsistent forward labels, headline returns without costs, untrained random-network signals, and silent LLM fallbacks.

The main experiment path now enforces five rules:

1. **Information availability:** financial reports become usable only after their effective announcement date; index membership is represented by dated intervals.
2. **Explicit execution timing:** a signal generated after the close cannot execute at that same close.
3. **Out-of-sample discipline:** train, validation, test, purge, embargo, and confirmation dates are explicit; insufficient data raises an error instead of triggering an in-sample fallback.
4. **Economic execution:** cash, holdings drift, fees, slippage, suspensions, price limits, participation limits, and partial fills share one ledger.
5. **Auditable evidence:** every run stores configuration, data fingerprints, fold boundaries, predictions, model metadata, trades, metrics, and artifact hashes.

## Example experiment output

The figure below is generated from the included synthetic demonstration artifacts. It shows confirmation-period NAV and drawdown, isolated walk-forward folds, and itemized execution costs—not a live-trading record.

![Synthetic FactorGPT experiment output](docs/assets/synthetic_demo.png)

> **Synthetic data only.** The demonstration validates software behavior. Its short samples and numerical results are not evidence of investment performance.

## Capabilities and boundaries

| Layer | Implemented | Deliberate boundary |
|---|---|---|
| Data | Strict bar schema, explicit units and adjustment declarations, PIT announcements, historical membership intervals, four-quarter TTM, data fingerprints | Licensed real-world data is not bundled; schema validation does not prove completeness or PIT coverage |
| Factors | Causal price, liquidity, and quality factors; daily MAD clipping, z-scores, industry/log-cap neutralization; factor registry | Missing daily covariates skip neutralization explicitly; no static snapshot backfill |
| Labels | One forward-return implementation with configurable horizon and execution lag; daily cross-sectional rank labels | A complete market calendar is required; sparse observations cannot jump across missing dates |
| Validation | Walk-forward folds, validation windows, `purge = lag + horizon`, embargo, and held-out confirmation | No random row split and no full-sample fallback when a causal split is infeasible |
| Models | Ridge, HistGradientBoosting, and a trainable PyTorch GRU with causal windows, missing-value masks, AdamW, early stopping, and checkpoint recovery | An unfitted model cannot predict or save; random untrained outputs are never presented as alpha |
| Portfolio | Long-only top-k targets, name and industry caps, cash and holdings drift, suspensions, directional price limits, share-volume participation, and partial fills | Daily close execution; fractional shares are allowed; board lots and short selling are not modeled |
| Costs | Two-sided commission, minimum commission, sell-side stamp tax, two-sided transfer fee, adverse slippage, gross and net metrics | The engine is not a full market-impact or live-order matching simulator |
| Statistics | IC/RankIC/ICIR, return and risk metrics, Newey–West tests, BH-FDR, Deflated Sharpe Ratio, and CSCV/PBO | Insufficient inputs return `insufficient`; a statistical gate is not a profit guarantee |
| LLM copilot | OpenAI-compatible client, strict JSON, citation-bearing proposals, field/operator allowlists, temporal context checks, and hash-only provenance | Hypothesis generation only: no arbitrary code execution, orders, or silent template fallback |

## Quick start

FactorGPT requires Python 3.11 or newer.

```bash
git clone https://github.com/ZXTLQQ/FactorGPT.git
cd FactorGPT
python -m venv .venv

# Linux/macOS
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

python -m pip install -U pip
pip install -e ".[dev,sequence]"
pytest -q
factorgpt demo --config config.yaml --output runs
```

The demo is offline and needs neither external data nor an API key. Existing run directories are protected by default; use a new `experiment_id` or explicitly pass `--overwrite`.

### Browse results in a local dashboard

A read-only local dashboard is included for browsing and analyzing artifacts produced by `demo` or `run`:

```bash
factorgpt dashboard --runs runs
```

It prints `http://127.0.0.1:8765/` and opens that URL in the default browser. Use `--host` and `--port` to change the local binding, or `--no-browser` to print the URL without opening a browser. Press Ctrl+C in the terminal to stop the server. The server only reads files under the selected runs directory and never writes experiment data.

Each run page renders the analysis directly in the browser:

- run context and key metric cards, with a synthetic-data warning when applicable
- confirmation NAV, gross NAV, drawdown, and turnover charts
- per-fold walk-forward returns and a train/validation/purge/test/embargo/confirmation timeline
- transaction cost composition, prediction distribution, and daily ledger and trade tables

All charts are server-rendered inline SVG, so the dashboard needs no frontend build step and no external network access. Raw JSON and the Markdown report remain available in a collapsed section, and every artifact can be downloaded from the same page.

### Register local data sources and talk to a local AI

The interactive console lets you register your own data sources and converse with a local, OpenAI-compatible model without editing configuration files:

```bash
pip install -e ".[connectors]"   # SQLAlchemy, tushare, akshare; all imported lazily
factorgpt console --ai-base-url http://localhost:11434/v1 --ai-model your-local-model
```

Inside the console, `help` lists every command:

```text
data add-file local C:\data\bars.csv --volume-unit shares --amount-unit CNY --price-adjustment none
data add-db warehouse --dsn postgresql+psycopg://user:secret@localhost:5432/db --table bars --limit 100000
data add-tushare ts --symbols 000001.SZ,600000.SH --start 20200101 --end 20241231 --token-env TUSHARE_TOKEN
data add-akshare ak --symbols 000001 --start 20200101 --end 20241231 --adjust forward
data list
data inspect local
data export local C:\data\bars.parquet

ai status
ai model your-local-model
ai endpoint http://localhost:11434/v1
ai key-env LOCAL_LLM_KEY
ai context --search-start 2021-01-01 --search-end 2024-12-31 --knowledge-cutoff 2024-12-31 --train-start 2020-01-01 --train-end 2022-12-31
ai chat which factors does this dataset support?
ai ask propose a low-turnover price-volume hypothesis
quit
```

Every source declares its units and adjustment explicitly; nothing is inferred from magnitude, and each loaded table passes the same strict bar contract as `validate-data`. `data export` writes a Parquet file you can reference from an experiment with `data.source: files`.

Safety boundaries of the console:

- Credentials are never printed: DSNs are shown without user information, and Tushare tokens are read from the environment variable named by `--token-env`.
- The AI can explain data and propose guarded factor hypotheses only. It cannot execute code, run SQL, place orders, or modify files.
- `ai ask` runs the same constrained research path as `factorgpt propose`, so temporal context, citations, and field/operator allowlists are still enforced.
- Non-local endpoints must use HTTPS; API keys are read from the environment variable named by `--ai-api-key-env` and are excluded from provenance logs.

Inspect the factor registry or validate your own bar file:

```bash
factorgpt factors
factorgpt validate-data --bars /path/to/bars.parquet \
  --volume-unit shares \
  --amount-unit CNY \
  --price-adjustment none
```

Units are never inferred from magnitude. Internally, `volume` is expressed in shares and `amount` in CNY.

## One shared information clock

A signal is formed after the close at date \(t\), entered at the close \(lag\) global trading-calendar dates later, and exited \(h\) calendar dates after entry:

\[
R_{t,lag,h}=\frac{P_{t+lag+h}}{P_{t+lag}}-1,\qquad lag\ge 1.
\]

Portfolio weights are indexed by **execution date**, not signal date. Each walk-forward fold starts its portfolio with fresh initial capital; validation, purge, embargo, and inter-fold gaps are not compounded into out-of-sample portfolio returns.

## Use your own data

Prepare three CSV or Parquet tables:

1. **Bars:** `date,symbol,open,high,low,close,volume,amount`; optional dated columns include `industry,market_cap,tradable,limit_up,limit_down,is_st,list_date`.
2. **Announcements:** `symbol,report_date,ann_date,value`, with an optional `version`. `ann_date` is the actual availability date, not the accounting period end.
3. **Membership:** `symbol,start_date,end_date`; an empty `end_date` represents an open interval.

```yaml
experiment_id: csi300_ridge_v1
output_dir: runs
n_trials: 1
factors: [momentum_20_5, reversal_5, volatility_20, amihud_20, quality_roe]

data:
  source: files
  bars_path: /data/bars.parquet
  announcements_path: /data/roe_announcements.parquet
  membership_path: /data/index_membership.parquet
  volume_unit: shares
  amount_unit: CNY
  price_adjustment: backward
  vwap_adjustment: backward

split:
  train_size: 500
  validation_size: 60
  test_size: 60
  n_splits: 4
  execution_lag: 1
  horizon: 5
  embargo: 5
  confirmation_size: 120

model:
  kind: ridge
  seed: 42
  options: {alpha: 10.0}
```

Run the experiment:

```bash
factorgpt run --config /path/to/experiment.yaml
```

File mode requires all unit and adjustment declarations. See the [data contract](docs/data-contract.md) for schema details and the real-data acceptance checklist.

## Trainable sequence models

Install the optional PyTorch extra:

```bash
pip install -e ".[sequence]"
```

Then select the GRU in YAML:

```yaml
model:
  kind: gru
  seed: 42
  options:
    lookback: 32
    hidden_size: 32
    num_layers: 1
    learning_rate: 0.001
    batch_size: 64
    max_epochs: 30
    patience: 4
    device: cpu
```

The GRU uses only current and past observations for each symbol. Its normalizer is fitted on exact training dates, embargo endpoints are excluded, and validation is supplied by the external fold rather than randomly inferred. Checkpoints contain configuration, weights, normalization statistics, metadata, and training history.

## Constrained LLM research copilot

The quantitative engine does not require an LLM. The optional `propose` command requests a structured factor hypothesis with a citation:

```bash
export OPENAI_API_KEY="..."
factorgpt propose "Propose a low-turnover price-volume hypothesis" \
  --base-url https://api.openai.com/v1 \
  --model-name your-model \
  --provider openai \
  --knowledge-cutoff 2024-12-31 \
  --search-start 2021-01-01 \
  --search-end 2024-12-31 \
  --train-start 2020-01-01 \
  --train-end 2022-12-31
```

The high-level research path validates temporal context, JSON structure, citations, fields, and operators. A syntactically valid citation is not automatically a verified citation; independent bibliographic verification remains necessary. Provenance logs store request and response hashes, not credentials or raw private text.

## Experiment artifacts

```text
runs/<experiment_id>/
├── config.json                 # Effective configuration
├── manifest.json               # Data lineage, model metadata, and artifact SHA-256
├── folds.json                  # Exact train/validation/test/confirmation boundaries
├── metrics.json                # Strict JSON; unavailable metrics are null
├── predictions.parquet         # Walk-forward and confirmation predictions
├── walk_forward_daily.csv      # Isolated fold execution windows only
├── confirmation_daily.csv
├── confirmation_trades.csv     # Actual fills, costs, and partial-fill status
├── model.joblib                # Or a PyTorch model/ directory
└── report.md
```

## Documentation

- [Architecture and research workflow](docs/architecture.md)
- [2021–2026 literature, industry requirements, and training roadmap](docs/research.md)
- [Data contract and real-data acceptance checklist](docs/data-contract.md)
- [Migration from FactorGPT v1](docs/migration.md)

## Project layout

```text
src/factorgpt/
├── data/          # Schemas, PIT alignment, membership, file I/O, user data-source adapters
├── factors/       # Factor protocol, registry, causal implementations, preprocessing
├── models/        # sklearn baselines, PyTorch GRU, rolling-retraining utilities
├── backtest/      # Target weights, costs, cash/holdings/trade ledger
├── validation/    # Metrics, causal splits, Newey–West, FDR, DSR, PBO
├── llm/           # Strict schemas, temporal guardrails, client, provenance
├── config.py      # Strict YAML configuration
├── console.py     # Interactive data-source and local-AI console
├── experiment.py  # End-to-end research workflow
└── cli.py         # run, demo, factors, validate-data, propose, dashboard, console
tests/             # Unit, integration, causal-regression, and PyTorch tests
```

## Development and CI

```bash
ruff check src tests
ruff format --check src tests
pytest -q --cov=factorgpt --cov-fail-under=80
```

CI runs the same checks on Python 3.11 and 3.12, then executes an end-to-end synthetic smoke test and validates its artifacts. Changes to labels, dates, costs, or execution semantics should include a counterexample regression test.

## Scope and disclaimer

Live trading, short selling, board-lot optimization, a complete corporate-actions ledger, production HIST/MASTER/iTransformer implementations, and an LLM fine-tuning pipeline are not claimed as implemented features.

FactorGPT is provided for research and software-engineering validation under the [MIT License](LICENSE). **Nothing in this repository constitutes investment advice. Historical or synthetic backtests do not guarantee future results.**
