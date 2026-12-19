from __future__ import annotations

import json
from pathlib import Path

import pytest

from factorgpt.visualization import (
    context_cards,
    cost_svg,
    fold_returns_svg,
    fold_timeline_svg,
    load_json,
    metric_cards,
    performance_svg,
    prediction_svg,
    read_csv_rows,
    render_analysis,
    synthetic_warning,
    table_html,
    trade_summary,
)


def _make_full_run(root: Path) -> Path:
    run = root / "demo_1"
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(
        json.dumps(
            {
                "confirmation": {
                    "backtest": {
                        "net": {
                            "total_return": 0.12,
                            "annual_return": 0.2,
                            "sharpe": 1.5,
                            "max_drawdown": -0.05,
                        },
                        "total_fees": 100.0,
                        "total_slippage": 50.0,
                        "total_cost": 150.0,
                        "total_turnover": 8.9,
                        "total_unfilled_notional": 1000.0,
                    },
                    "rank_ic": {"mean": 0.2},
                }
            }
        ),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "data": {
                    "synthetic": True,
                    "keyed_rows": 4860,
                    "raw_rows": 5280,
                    "start": "2020-01-02",
                    "end": "2020-11-04",
                },
                "factorgpt_version": "2.0.0",
                "python": "3.11.0",
            }
        ),
        encoding="utf-8",
    )
    (run / "config.json").write_text(
        json.dumps({"model": {"kind": "ridge"}, "split": {"n_splits": 2}}),
        encoding="utf-8",
    )
    (run / "folds.json").write_text(
        json.dumps(
            [
                {
                    "fold_id": 0,
                    "train_dates": ["2020-01-02T00:00:00", "2020-01-03T00:00:00"],
                    "validation_dates": ["2020-01-06T00:00:00"],
                    "purge_dates": ["2020-01-07T00:00:00"],
                    "test_dates": ["2020-01-08T00:00:00"],
                    "embargo_dates": ["2020-01-09T00:00:00"],
                    "confirmation_dates": ["2020-01-10T00:00:00"],
                }
            ]
        ),
        encoding="utf-8",
    )
    (run / "confirmation_daily.csv").write_text(
        "date,nav,gross_nav,net_return,drawdown,turnover,total_cost,holdings\n"
        "2020-01-10,1.00,1.00,0.0,0.0,0.1,10,5\n"
        "2020-01-13,1.01,1.02,0.01,-0.01,0.2,20,5\n",
        encoding="utf-8",
    )
    (run / "walk_forward_daily.csv").write_text(
        "date,net_return,gross_return,fold_id\n2020-01-08,0.01,0.02,0\n2020-01-09,-0.01,-0.005,0\n",
        encoding="utf-8",
    )
    (run / "confirmation_trades.csv").write_text(
        "date,symbol,side,shares,price,notional,total_cost,status\n"
        "2020-01-10,000001.SZ,buy,100,10.0,1000.0,5.0,filled\n"
        "2020-01-10,000002.SZ,sell,50,20.0,1000.0,6.0,partial\n",
        encoding="utf-8",
    )
    return run


def test_load_json_and_read_csv_rows(tmp_path: Path) -> None:
    assert load_json(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    assert load_json(bad) is None
    good = tmp_path / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    assert load_json(good) == {"a": 1}

    assert read_csv_rows(tmp_path / "missing.csv") == []
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    assert read_csv_rows(csv_path) == [{"a": "1", "b": "2"}]


def test_metric_and_context_cards() -> None:
    metrics = {
        "confirmation": {
            "backtest": {
                "net": {
                    "total_return": 0.1,
                    "annual_return": 0.2,
                    "sharpe": 1.5,
                    "max_drawdown": -0.05,
                },
                "total_cost": 150.0,
            },
            "rank_ic": {"mean": 0.2},
        }
    }
    cards = metric_cards(metrics)
    assert "Net return" in cards
    assert "10.00%" in cards
    assert "Net Sharpe" in cards
    assert "1.50" in cards
    assert metric_cards(None) == ""
    assert "—" in metric_cards({"confirmation": "bad"})

    context = context_cards(
        {
            "data": {"keyed_rows": 10, "raw_rows": 20, "start": "a", "end": "b"},
            "factorgpt_version": "2.0.0",
            "python": "3.11.0",
        },
        {"model": {"kind": "ridge"}, "split": {"n_splits": 2}},
    )
    assert "ridge" in context
    assert "2.0.0" in context
    assert "3.11.0" in context
    assert "—" in context_cards(None, None)


def test_synthetic_warning() -> None:
    assert "Synthetic data" in synthetic_warning({"data": {"synthetic": True}})
    assert synthetic_warning({"data": {"synthetic": False}}) == ""
    assert synthetic_warning(None) == ""


def test_performance_svg() -> None:
    assert performance_svg([]) == ""
    assert performance_svg([{"date": "a"}, {"date": "b"}]) == ""
    assert performance_svg([{"date": "2020-01-01", "nav": "1.0"}]) == ""
    rows = [
        {
            "date": "2020-01-01",
            "nav": "1.0",
            "gross_nav": "1.0",
            "drawdown": "0.0",
            "turnover": "0.1",
        },
        {
            "date": "2020-01-02",
            "nav": "1.01",
            "gross_nav": "1.02",
            "drawdown": "-0.01",
            "turnover": "0.2",
        },
    ]
    svg = performance_svg(rows)
    assert svg.startswith("<svg")
    assert "Net / gross NAV" in svg
    assert "Drawdown" in svg
    assert "Turnover" in svg
    assert "2020-01-01" in svg


def test_fold_returns_svg() -> None:
    assert fold_returns_svg([]) == ""
    assert fold_returns_svg([{"fold_id": "0", "net_return": "x"}]) == ""
    rows = [
        {"fold_id": "0", "net_return": "0.01", "gross_return": "0.02"},
        {"fold_id": "0", "net_return": "-0.01", "gross_return": "-0.005"},
        {"fold_id": "1", "net_return": "0.02", "gross_return": "0.03"},
    ]
    svg = fold_returns_svg(rows)
    assert "Fold 0" in svg
    assert "Fold 1" in svg
    assert "Net return" in svg


def test_fold_timeline_svg() -> None:
    assert fold_timeline_svg([]) == ""
    assert fold_timeline_svg("bad") == ""
    assert fold_timeline_svg([{"fold_id": 0}]) == ""
    folds = [
        {
            "fold_id": 0,
            "train_dates": ["2020-01-02T00:00:00"],
            "validation_dates": ["2020-01-03T00:00:00"],
            "purge_dates": [],
            "test_dates": ["2020-01-06T00:00:00"],
            "embargo_dates": ["2020-01-07T00:00:00"],
            "confirmation_dates": ["2020-01-08T00:00:00"],
        }
    ]
    svg = fold_timeline_svg(folds)
    assert "Fold 0" in svg
    assert "Confirmation" in svg
    assert "2020-01-02" in svg


def test_cost_svg() -> None:
    assert cost_svg(None) == ""
    assert cost_svg({"confirmation": {"backtest": {}}}) == ""
    metrics = {
        "confirmation": {
            "backtest": {
                "total_fees": 100.0,
                "total_slippage": 50.0,
                "total_cost": 150.0,
                "total_turnover": 8.9,
                "total_unfilled_notional": 1000.0,
            }
        }
    }
    svg = cost_svg(metrics)
    assert "Transaction cost composition" in svg
    assert "Fees" in svg
    assert "Slippage" in svg


def test_prediction_svg(tmp_path: Path) -> None:
    assert prediction_svg(tmp_path / "missing.parquet") == ""
    pd = pytest.importorskip("pandas")

    path = tmp_path / "predictions.parquet"
    pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "symbol": ["a", "b"],
            "prediction": [0.1, -0.2],
            "sample": ["walk_forward", "confirmation"],
        }
    ).to_parquet(path)
    svg = prediction_svg(path)
    assert "Predictions" in svg
    assert "walk_forward" in svg

    empty = tmp_path / "empty.parquet"
    pd.DataFrame({"prediction": []}).to_parquet(empty)
    assert prediction_svg(empty) == ""

    no_column = tmp_path / "no_column.parquet"
    pd.DataFrame({"other": [1.0]}).to_parquet(no_column)
    assert prediction_svg(no_column) == ""

    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"not parquet")
    assert prediction_svg(bad) == ""


def test_table_html_and_trade_summary() -> None:
    assert "No rows" in table_html([], (("date", "Date"),))
    rows = [
        {
            "date": "2020-01-01",
            "net_return": "0.01",
            "total_cost": "10",
            "shares": "100",
            "nav": "1.0",
        }
    ]
    rendered = table_html(
        rows,
        (
            ("date", "Date"),
            ("net_return", "Net return"),
            ("total_cost", "Cost"),
            ("shares", "Shares"),
            ("nav", "NAV"),
        ),
        limit=1,
    )
    assert "2020-01-01" in rendered
    assert "1.00%" in rendered
    assert "10.00" in rendered
    assert "100.00" in rendered
    assert "Showing 1 of 1 rows" in rendered
    assert "—" in table_html([{"date": ""}], (("date", "Date"),))

    assert trade_summary([]) == ""
    summary = trade_summary(
        [{"side": "buy", "status": "filled"}, {"side": "sell", "status": "partial"}]
    )
    assert "2 trades" in summary
    assert "buy/filled: 1" in summary
    assert "sell/partial: 1" in summary


def test_render_analysis_full_run(tmp_path: Path) -> None:
    page = render_analysis(_make_full_run(tmp_path))
    assert "Synthetic data" in page
    assert "Overview" in page
    assert "Confirmation performance" in page
    assert "Walk-forward folds" in page
    assert "Execution costs" in page
    assert "Confirmation daily ledger" in page
    assert "Confirmation trades" in page
    assert "Artifact not available" in page


def test_render_analysis_missing_artifacts(tmp_path: Path) -> None:
    run = tmp_path / "empty"
    run.mkdir()
    page = render_analysis(run)
    assert "Artifact not available" in page
    assert "Synthetic data" not in page
