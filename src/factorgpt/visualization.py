"""Server-rendered visual analysis fragments for FactorGPT experiment runs."""

from __future__ import annotations

import csv
import html
import json
import math
from datetime import date, datetime
from pathlib import Path

_MAX_TABLE_ROWS = 50
_PERCENT_COLUMNS = {
    "active_return",
    "benchmark_return",
    "drawdown",
    "gross_return",
    "net_return",
}
_MONEY_COLUMNS = {
    "buy_notional",
    "cash",
    "commission",
    "equity",
    "fees",
    "notional",
    "participation_cap",
    "reference_notional",
    "requested_notional",
    "sell_notional",
    "slippage_cost",
    "stamp_tax",
    "total_cost",
    "transfer_fee",
    "unfilled_notional",
}
_FOLD_CATEGORIES = (
    ("train_dates", "Train", "#2e90fa"),
    ("validation_dates", "Validation", "#7a5af8"),
    ("purge_dates", "Purge", "#f79009"),
    ("test_dates", "Test", "#12b76a"),
    ("embargo_dates", "Embargo", "#f04438"),
)


def load_json(path: Path) -> object | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return []


def _number(value: object) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _pct(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _num(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _money(value: float | None) -> str:
    return "—" if value is None else f"{value:,.2f}"


def _tone(value: float | None) -> str:
    if value is None or value == 0:
        return "neutral"
    return "positive" if value > 0 else "negative"


def _parse_date(value: object) -> date | None:
    try:
        return datetime.fromisoformat(str(value)).date()
    except (TypeError, ValueError):
        return None


def _metric_value(metrics: object, *path: str) -> float | None:
    current: object = metrics
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return _number(current)


def metric_cards(metrics: object) -> str:
    if not isinstance(metrics, dict):
        return ""
    specs = (
        (
            "Net return",
            _pct(_metric_value(metrics, "confirmation", "backtest", "net", "total_return")),
            _tone(_metric_value(metrics, "confirmation", "backtest", "net", "total_return")),
        ),
        (
            "Annual return",
            _pct(_metric_value(metrics, "confirmation", "backtest", "net", "annual_return")),
            _tone(_metric_value(metrics, "confirmation", "backtest", "net", "annual_return")),
        ),
        (
            "Net Sharpe",
            _num(_metric_value(metrics, "confirmation", "backtest", "net", "sharpe"), 2),
            _tone(_metric_value(metrics, "confirmation", "backtest", "net", "sharpe")),
        ),
        (
            "Max drawdown",
            _pct(_metric_value(metrics, "confirmation", "backtest", "net", "max_drawdown")),
            "negative",
        ),
        (
            "RankIC mean",
            _num(_metric_value(metrics, "confirmation", "rank_ic", "mean")),
            _tone(_metric_value(metrics, "confirmation", "rank_ic", "mean")),
        ),
        (
            "Total cost",
            _money(_metric_value(metrics, "confirmation", "backtest", "total_cost")),
            "neutral",
        ),
    )
    cards = "".join(
        f'<div class="metric-card {tone}"><span class="metric-label">{html.escape(label)}</span>'
        f'<strong class="metric-value">{html.escape(value)}</strong></div>'
        for label, value, tone in specs
    )
    return f'<div class="metrics-grid">{cards}</div>'


def context_cards(manifest: object, config: object) -> str:
    manifest = manifest if isinstance(manifest, dict) else {}
    config = config if isinstance(config, dict) else {}
    data = manifest.get("data") if isinstance(manifest.get("data"), dict) else {}
    model = config.get("model") if isinstance(config.get("model"), dict) else {}
    split = config.get("split") if isinstance(config.get("split"), dict) else {}
    specs = (
        ("Model", str(model.get("kind", "—"))),
        ("Data", f"{data.get('keyed_rows', '—')} rows / {data.get('raw_rows', '—')} raw"),
        ("Period", f"{data.get('start', '—')} → {data.get('end', '—')}"),
        ("Folds", str(split.get("n_splits", "—"))),
        ("Version", str(manifest.get("factorgpt_version", "—"))),
        ("Python", str(manifest.get("python", "—"))),
    )
    cards = "".join(
        f'<div class="context-card"><span class="metric-label">{html.escape(label)}</span>'
        f"<strong>{html.escape(value)}</strong></div>"
        for label, value in specs
    )
    return f'<div class="context-grid">{cards}</div>'


def synthetic_warning(manifest: object) -> str:
    data = manifest.get("data") if isinstance(manifest, dict) else None
    if isinstance(data, dict) and data.get("synthetic") is True:
        return (
            '<div class="warning"><strong>Synthetic data.</strong> This run validates '
            "software behavior and is not evidence of investment performance.</div>"
        )
    return ""


def _svg_text(x: float, y: float, text: str, *, anchor: str = "start", size: int = 10) -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="#667085" '
        f'text-anchor="{anchor}">{html.escape(text)}</text>'
    )


def performance_svg(rows: list[dict[str, str]]) -> str:
    points = []
    for row in rows:
        nav = _number(row.get("nav"))
        if nav is None:
            continue
        gross = _number(row.get("gross_nav"))
        drawdown = _number(row.get("drawdown"))
        turnover = _number(row.get("turnover"))
        points.append(
            {
                "date": str(row.get("date", "")),
                "nav": nav,
                "gross": nav if gross is None else gross,
                "drawdown": 0.0 if drawdown is None else drawdown,
                "turnover": 0.0 if turnover is None else turnover,
            }
        )
    if len(points) < 2:
        return ""

    width, left, right = 1000, 72, 24
    plot_width = width - left - right
    height = 480
    panels = ((24, 170, "Net / gross NAV"), (224, 100, "Drawdown"), (354, 90, "Turnover"))
    count = len(points)
    xs = [left + plot_width * index / (count - 1) for index in range(count)]

    nav_values = [point["nav"] for point in points] + [point["gross"] for point in points]
    nav_min, nav_max = min(nav_values), max(nav_values)
    nav_span = nav_max - nav_min or 1.0
    nav_min -= nav_span * 0.05
    nav_max += nav_span * 0.05

    drawdowns = [point["drawdown"] for point in points]
    drawdown_min = min(drawdowns)
    if drawdown_min >= 0:
        drawdown_min = -1.0

    turnovers = [point["turnover"] for point in points]
    turnover_max = max(turnovers) or 1.0

    def y_nav(value: float) -> float:
        return panels[0][0] + panels[0][1] - (value - nav_min) / (nav_max - nav_min) * panels[0][1]

    def y_drawdown(value: float) -> float:
        return panels[1][0] + panels[1][1] - value / drawdown_min * panels[1][1]

    def y_turnover(value: float) -> float:
        return panels[2][0] + panels[2][1] - value / turnover_max * panels[2][1]

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Confirmation performance">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for top, panel_height, title in panels:
        parts.append(
            f'<rect x="{left}" y="{top}" width="{plot_width}" height="{panel_height}" '
            'fill="#fcfcfd" stroke="#eaecf0"/>'
        )
        parts.append(_svg_text(left, top - 6, title, size=12))

    for fraction in (0.0, 0.5, 1.0):
        value = nav_max - (nav_max - nav_min) * fraction
        y = panels[0][0] + panels[0][1] * fraction
        parts.append(
            f'<line x1="{left}" x2="{left + plot_width}" y1="{y:.2f}" y2="{y:.2f}" stroke="#eaecf0"/>'
        )
        parts.append(_svg_text(left - 8, y + 4, f"{value:.3f}", anchor="end"))

        value = 0.0 - (0.0 - drawdown_min) * fraction
        y = panels[1][0] + panels[1][1] * fraction
        parts.append(
            f'<line x1="{left}" x2="{left + plot_width}" y1="{y:.2f}" y2="{y:.2f}" stroke="#eaecf0"/>'
        )
        parts.append(_svg_text(left - 8, y + 4, _pct(value), anchor="end"))

        value = turnover_max * (1 - fraction)
        y = panels[2][0] + panels[2][1] * fraction
        parts.append(
            f'<line x1="{left}" x2="{left + plot_width}" y1="{y:.2f}" y2="{y:.2f}" stroke="#eaecf0"/>'
        )
        parts.append(_svg_text(left - 8, y + 4, f"{value:.2f}", anchor="end"))

    gross_points = " ".join(
        f"{x:.2f},{y_nav(point['gross']):.2f}" for x, point in zip(xs, points, strict=True)
    )
    net_points = " ".join(
        f"{x:.2f},{y_nav(point['nav']):.2f}" for x, point in zip(xs, points, strict=True)
    )
    parts.append(
        f'<polyline points="{gross_points}" fill="none" stroke="#98a2b3" stroke-width="1.5"/>'
    )
    parts.append(f'<polyline points="{net_points}" fill="none" stroke="#1f5fa8" stroke-width="2"/>')

    zero_y = y_drawdown(0.0)
    area = [f"{xs[0]:.2f},{zero_y:.2f}"]
    area += [
        f"{x:.2f},{y_drawdown(point['drawdown']):.2f}" for x, point in zip(xs, points, strict=True)
    ]
    area.append(f"{xs[-1]:.2f},{zero_y:.2f}")
    parts.append(f'<polygon points="{" ".join(area)}" fill="#d92d20" fill-opacity="0.18"/>')
    drawdown_points = " ".join(
        f"{x:.2f},{y_drawdown(point['drawdown']):.2f}" for x, point in zip(xs, points, strict=True)
    )
    parts.append(
        f'<polyline points="{drawdown_points}" fill="none" stroke="#d92d20" stroke-width="1.5"/>'
    )

    bar_width = max(1.5, plot_width / count * 0.6)
    for x, point in zip(xs, points, strict=True):
        y = y_turnover(point["turnover"])
        parts.append(
            f'<rect x="{x - bar_width / 2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
            f'height="{panels[2][0] + panels[2][1] - y:.2f}" fill="#7a5af8" fill-opacity="0.75"/>'
        )

    for index in (0, count // 2, count - 1):
        anchor = "start" if index == 0 else "end" if index == count - 1 else "middle"
        parts.append(_svg_text(xs[index], height - 12, points[index]["date"], anchor=anchor))

    legend_x = left + plot_width - 220
    parts.append(
        f'<line x1="{legend_x}" y1="14" x2="{legend_x + 24}" y2="14" stroke="#1f5fa8" stroke-width="2"/>'
    )
    parts.append(_svg_text(legend_x + 30, 18, "Net NAV"))
    parts.append(
        f'<line x1="{legend_x + 100}" y1="14" x2="{legend_x + 124}" y2="14" stroke="#98a2b3" stroke-width="2"/>'
    )
    parts.append(_svg_text(legend_x + 130, 18, "Gross NAV"))
    parts.append("</svg>")
    return "".join(parts)


def _fold_sort_key(value: str) -> tuple[int, str]:
    try:
        return (0, f"{int(value):06d}")
    except (TypeError, ValueError):
        return (1, value)


def fold_returns_svg(rows: list[dict[str, str]]) -> str:
    groups: dict[str, list[float]] = {}
    for row in rows:
        net = _number(row.get("net_return"))
        if net is None:
            continue
        gross = _number(row.get("gross_return"))
        current = groups.setdefault(str(row.get("fold_id", "")), [1.0, 1.0])
        current[0] *= 1.0 + net
        current[1] *= 1.0 + (net if gross is None else gross)
    if not groups:
        return ""

    items = sorted(groups.items(), key=lambda item: _fold_sort_key(item[0]))
    returns = [(values[0] - 1.0, values[1] - 1.0) for _, values in items]
    minimum = min(0.0, min(value for pair in returns for value in pair))
    maximum = max(0.0, max(value for pair in returns for value in pair))
    if maximum == minimum:
        maximum = minimum + 1.0

    width, left, right, top, bottom = 1000, 72, 24, 30, 60
    plot_width = width - left - right
    plot_height = 220
    height = top + plot_height + bottom

    def y_value(value: float) -> float:
        return top + (maximum - value) / (maximum - minimum) * plot_height

    zero_y = y_value(0.0)
    group_width = plot_width / len(items)
    bar_width = group_width * 0.3
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Walk-forward fold returns">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#fcfcfd" stroke="#eaecf0"/>',
        f'<line x1="{left}" x2="{left + plot_width}" y1="{zero_y:.2f}" y2="{zero_y:.2f}" stroke="#667085"/>',
    ]
    for index, ((fold_id, _), (net, gross)) in enumerate(zip(items, returns, strict=True)):
        base_x = left + index * group_width
        for offset, value, color in ((0.2, net, "#1f5fa8"), (0.5, gross, "#98a2b3")):
            x = base_x + group_width * offset
            y = min(zero_y, y_value(value))
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
                f'height="{abs(zero_y - y_value(value)):.2f}" fill="{color}"/>'
            )
            parts.append(_svg_text(x + bar_width / 2, y - 6, _pct(value), anchor="middle"))
        parts.append(
            _svg_text(base_x + group_width / 2, height - 20, f"Fold {fold_id}", anchor="middle")
        )
    parts.append(_svg_text(left, 18, "Net return", size=11))
    parts.append(_svg_text(left + 80, 18, "Gross return", size=11))
    parts.append("</svg>")
    return "".join(parts)


def fold_timeline_svg(folds: object) -> str:
    if not isinstance(folds, list) or not folds:
        return ""
    parsed_rows: list[tuple[str, list[tuple[str, str, list[date]]]]] = []
    confirmation: set[date] = set()
    all_dates: list[date] = []
    for fold in folds:
        if not isinstance(fold, dict):
            continue
        categories = []
        for key, label, color in _FOLD_CATEGORIES:
            dates = [
                parsed
                for parsed in (_parse_date(value) for value in fold.get(key, []) or [])
                if parsed is not None
            ]
            categories.append((label, color, dates))
            all_dates.extend(dates)
        confirmation.update(
            parsed
            for parsed in (_parse_date(value) for value in fold.get("confirmation_dates", []) or [])
            if parsed is not None
        )
        parsed_rows.append((f"Fold {fold.get('fold_id', '')}", categories))
    if confirmation:
        ordered = sorted(confirmation)
        parsed_rows.append(("Confirmation", [("Confirmation", "#475467", ordered)]))
        all_dates.extend(ordered)
    if not all_dates:
        return ""

    minimum, maximum = min(all_dates), max(all_dates)
    span = max((maximum - minimum).days, 1)
    width, left, right, top, row_height = 1000, 110, 24, 30, 34
    plot_width = width - left - right
    height = top + len(parsed_rows) * row_height + 54
    day_width = plot_width / span
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Walk-forward timeline">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for row_index, (label, categories) in enumerate(parsed_rows):
        y = top + row_index * row_height
        parts.append(_svg_text(left - 10, y + 16, label, anchor="end", size=11))
        parts.append(
            f'<line x1="{left}" x2="{left + plot_width}" y1="{y + 12}" y2="{y + 12}" stroke="#eaecf0"/>'
        )
        for _, color, dates in categories:
            for value in dates:
                x = left + (value - minimum).days * day_width
                parts.append(
                    f'<rect x="{x:.2f}" y="{y + 6}" width="{max(1.5, day_width * 0.8):.2f}" '
                    f'height="12" fill="{color}"/>'
                )
    parts.append(_svg_text(left, height - 14, minimum.isoformat(), anchor="start"))
    parts.append(_svg_text(left + plot_width, height - 14, maximum.isoformat(), anchor="end"))
    legend_x = left
    for _, label, color in _FOLD_CATEGORIES:
        parts.append(
            f'<rect x="{legend_x}" y="{height - 40}" width="10" height="10" fill="{color}"/>'
        )
        parts.append(_svg_text(legend_x + 14, height - 31, label))
        legend_x += 110
    parts.append("</svg>")
    return "".join(parts)


def cost_svg(metrics: object) -> str:
    fees = _metric_value(metrics, "confirmation", "backtest", "total_fees")
    slippage = _metric_value(metrics, "confirmation", "backtest", "total_slippage")
    if fees is None or slippage is None:
        return ""
    total = _metric_value(metrics, "confirmation", "backtest", "total_cost")
    if total is None or total <= 0:
        total = fees + slippage
    if total <= 0:
        return ""
    width, height, bar_x, bar_width, bar_y, bar_height = 1000, 150, 120, 820, 34, 38
    fees_width = bar_width * fees / total
    slippage_width = bar_width - fees_width
    turnover = _metric_value(metrics, "confirmation", "backtest", "total_turnover")
    unfilled = _metric_value(metrics, "confirmation", "backtest", "total_unfilled_notional")
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Transaction cost composition">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{bar_x}" y="{bar_y}" width="{fees_width:.2f}" height="{bar_height}" fill="#1f5fa8"/>',
        f'<rect x="{bar_x + fees_width:.2f}" y="{bar_y}" width="{slippage_width:.2f}" height="{bar_height}" fill="#f79009"/>',
        _svg_text(bar_x, 20, "Transaction cost composition", size=12),
        _svg_text(bar_x, bar_y + bar_height + 20, f"Fees {_money(fees)} ({fees / total:.1%})"),
        _svg_text(
            bar_x + bar_width / 2,
            bar_y + bar_height + 20,
            f"Slippage {_money(slippage)} ({slippage / total:.1%})",
        ),
        _svg_text(bar_x, bar_y + bar_height + 44, f"Total cost {_money(total)}"),
        _svg_text(bar_x + bar_width / 2, bar_y + bar_height + 44, f"Turnover {_num(turnover, 2)}"),
        _svg_text(
            bar_x + bar_width - 4,
            bar_y + bar_height + 44,
            f"Unfilled {_money(unfilled)}",
            anchor="end",
        ),
        "</svg>",
    ]
    return "".join(parts)


def prediction_svg(path: Path) -> str:
    if not path.is_file():
        return ""
    try:
        import numpy as np
        import pandas as pd

        frame = pd.read_parquet(path)
    except Exception:
        return ""
    if "prediction" not in frame:
        return ""
    values = frame["prediction"].dropna().astype(float)
    if values.empty:
        return ""
    counts, edges = np.histogram(values, bins=20)
    maximum = max(counts) or 1
    width, left, right, top, bottom = 1000, 60, 24, 34, 50
    plot_width = width - left - right
    plot_height = 210
    height = top + plot_height + bottom
    bar_width = plot_width / len(counts)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Prediction distribution">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" fill="#fcfcfd" stroke="#eaecf0"/>',
        _svg_text(
            left,
            20,
            f"Predictions: n={len(values)} mean={values.mean():.4f} std={values.std():.4f}",
            size=12,
        ),
    ]
    for index, count in enumerate(counts):
        bar_height = plot_height * count / maximum
        x = left + index * bar_width
        y = top + plot_height - bar_height
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width - 2:.2f}" height="{bar_height:.2f}" fill="#2e90fa"/>'
        )
    parts.append(_svg_text(left, height - 14, f"{edges[0]:.3f}"))
    parts.append(_svg_text(left + plot_width, height - 14, f"{edges[-1]:.3f}", anchor="end"))
    if "sample" in frame:
        samples = ", ".join(
            f"{name}: {count}" for name, count in frame["sample"].value_counts().items()
        )
        parts.append(_svg_text(left + plot_width / 2, height - 14, samples, anchor="middle"))
    parts.append("</svg>")
    return "".join(parts)


def _format_cell(column: str, value: object) -> str:
    if value in (None, ""):
        return "—"
    number = _number(value)
    if number is None:
        return str(value)
    if column in _PERCENT_COLUMNS:
        return _pct(number)
    if column in _MONEY_COLUMNS:
        return _money(number)
    if column in {"holdings", "shares"}:
        return f"{number:,.2f}"
    return _num(number)


def table_html(
    rows: list[dict[str, str]], columns: tuple[tuple[str, str], ...], limit: int = _MAX_TABLE_ROWS
) -> str:
    if not rows:
        return '<p class="muted">No rows available.</p>'
    header = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(_format_cell(key, row.get(key)))}</td>" for key, _ in columns)
        + "</tr>"
        for row in rows[:limit]
    )
    note = f'<p class="muted">Showing {min(len(rows), limit)} of {len(rows)} rows.</p>'
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"{header}</tr></thead><tbody>{body}</tbody></table></div>{note}"
    )


def trade_summary(rows: list[dict[str, str]]) -> str:
    if not rows:
        return ""
    counts: dict[str, int] = {}
    for row in rows:
        key = f"{row.get('side', '?')}/{row.get('status', '?')}"
        counts[key] = counts.get(key, 0) + 1
    details = " · ".join(f"{key}: {count}" for key, count in sorted(counts.items()))
    return f'<p class="muted">{len(rows)} trades · {html.escape(details)}</p>'


def _section(anchor: str, title: str, content: str) -> str:
    body = content or '<p class="muted">Artifact not available for this run.</p>'
    return f'<section id="{anchor}"><h2>{html.escape(title)}</h2>{body}</section>'


def render_analysis(run_dir: Path) -> str:
    metrics = load_json(run_dir / "metrics.json")
    manifest = load_json(run_dir / "manifest.json")
    config = load_json(run_dir / "config.json")
    folds = load_json(run_dir / "folds.json")
    confirmation = read_csv_rows(run_dir / "confirmation_daily.csv")
    walk_forward = read_csv_rows(run_dir / "walk_forward_daily.csv")
    trades = read_csv_rows(run_dir / "confirmation_trades.csv")

    navigation = (
        '<nav class="section-nav"><a href="#overview">Overview</a>'
        '<a href="#performance">Performance</a><a href="#folds">Folds</a>'
        '<a href="#costs">Costs</a><a href="#predictions">Predictions</a>'
        '<a href="#daily">Daily ledger</a><a href="#trades">Trades</a>'
        '<a href="#artifacts">Artifacts</a></nav>'
    )
    performance = performance_svg(confirmation)
    fold_returns = fold_returns_svg(walk_forward)
    timeline = fold_timeline_svg(folds)
    costs = cost_svg(metrics)
    predictions = prediction_svg(run_dir / "predictions.parquet")
    sections = [
        synthetic_warning(manifest),
        navigation,
        _section("overview", "Overview", context_cards(manifest, config) + metric_cards(metrics)),
        _section(
            "performance",
            "Confirmation performance",
            f'<div class="chart">{performance}</div>' if performance else "",
        ),
        _section(
            "folds",
            "Walk-forward folds",
            f'<div class="chart">{fold_returns}</div>' + f'<div class="chart">{timeline}</div>',
        ),
        _section("costs", "Execution costs", f'<div class="chart">{costs}</div>' if costs else ""),
        _section(
            "predictions",
            "Prediction distribution",
            f'<div class="chart">{predictions}</div>' if predictions else "",
        ),
        _section(
            "daily",
            "Confirmation daily ledger",
            table_html(
                confirmation,
                (
                    ("date", "Date"),
                    ("nav", "Net NAV"),
                    ("gross_nav", "Gross NAV"),
                    ("net_return", "Net return"),
                    ("drawdown", "Drawdown"),
                    ("turnover", "Turnover"),
                    ("total_cost", "Cost"),
                    ("holdings", "Holdings"),
                ),
            ),
        ),
        _section(
            "trades",
            "Confirmation trades",
            trade_summary(trades)
            + table_html(
                trades,
                (
                    ("date", "Date"),
                    ("symbol", "Symbol"),
                    ("side", "Side"),
                    ("shares", "Shares"),
                    ("price", "Price"),
                    ("notional", "Notional"),
                    ("total_cost", "Cost"),
                    ("status", "Status"),
                ),
            ),
        ),
    ]
    return "".join(sections)
