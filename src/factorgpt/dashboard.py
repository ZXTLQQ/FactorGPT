"""Read-only local dashboard for browsing FactorGPT experiment artifacts."""

from __future__ import annotations

import html
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import quote, unquote, urlsplit

from .visualization import render_analysis

_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_INLINE_BYTES = 256_000
_JSON_ARTIFACTS = ("metrics.json", "manifest.json", "folds.json", "config.json")
_TEXT_ARTIFACTS = ("report.md",)
_CONTENT_TYPES = {
    ".csv": "text/csv; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".joblib": "application/octet-stream",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".parquet": "application/octet-stream",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
}
_STYLE = """
:root { color-scheme: light; }
body { margin: 0; background: #f6f7f9; color: #1d2430;
       font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 24px; margin: 0 0 8px; }
h2 { font-size: 17px; margin: 28px 0 10px; }
a { color: #1f5fa8; }
.muted { color: #667085; }
.card { background: #fff; border: 1px solid #e4e7ec; border-radius: 8px;
        padding: 16px 20px; margin: 16px 0; }
ul { padding-left: 20px; }
li { margin: 6px 0; }
pre { margin: 0; padding: 14px; overflow: auto; max-height: 460px;
      background: #101828; color: #e4e7ec; border-radius: 6px;
      font: 12px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace; }
.summary { font-weight: 600; color: #344054; }
footer { margin-top: 48px; color: #98a2b3; font-size: 12px; }
.warning { background: #fffaeb; border: 1px solid #fec84b; color: #93370d;
           border-radius: 8px; padding: 12px 16px; margin: 16px 0; }
.section-nav { display: flex; flex-wrap: wrap; gap: 10px; margin: 18px 0 8px; }
.section-nav a { background: #fff; border: 1px solid #e4e7ec; border-radius: 999px;
                 padding: 5px 12px; text-decoration: none; }
.metrics-grid, .context-grid { display: grid; gap: 12px; margin: 16px 0;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
.metric-card, .context-card { background: #fff; border: 1px solid #e4e7ec;
    border-radius: 8px; padding: 14px 16px; }
.metric-label { display: block; color: #667085; font-size: 12px; margin-bottom: 4px; }
.metric-value { font-size: 22px; }
.metric-card.positive .metric-value { color: #067647; }
.metric-card.negative .metric-value { color: #b42318; }
.chart { background: #fff; border: 1px solid #e4e7ec; border-radius: 8px;
         padding: 12px; margin: 16px 0; overflow: auto; }
.chart svg { display: block; width: 100%; height: auto; }
.table-wrap { overflow: auto; max-height: 440px; border: 1px solid #e4e7ec;
              border-radius: 8px; background: #fff; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #eaecf0; padding: 8px 10px;
         text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { position: sticky; top: 0; background: #f9fafb; }
details { margin-top: 28px; }
summary { cursor: pointer; font-weight: 600; }
"""


def _page(title: str, body: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head>"
        f"<body><main>{body}</main></body></html>\n"
    )


def _read_preview(path: Path) -> str:
    raw = path.read_bytes()
    if len(raw) > _MAX_INLINE_BYTES:
        raw = raw[:_MAX_INLINE_BYTES] + b"\n... [truncated] ..."
    return raw.decode("utf-8", errors="replace")


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, int):
        return str(value)
    return str(value)


def _summary(metrics: dict) -> str:
    confirmation = metrics.get("confirmation")
    if not isinstance(confirmation, dict):
        return ""
    backtest = confirmation.get("backtest")
    net = backtest.get("net") if isinstance(backtest, dict) else {}
    rank_ic = confirmation.get("rank_ic")
    parts = []
    if isinstance(net, dict):
        for key, label in (
            ("total_return", "Net return"),
            ("sharpe", "Net Sharpe"),
            ("max_drawdown", "Max drawdown"),
        ):
            if isinstance(net.get(key), (int, float)):
                parts.append(f"{label}: {_fmt(net[key])}")
    if isinstance(rank_ic, dict) and isinstance(rank_ic.get("mean"), (int, float)):
        parts.append(f"RankIC mean: {_fmt(rank_ic['mean'])}")
    return " · ".join(parts)


def _json_block(run_dir: Path, filename: str) -> str:
    path = run_dir / filename
    if not path.is_file():
        return ""
    text = _read_preview(path)
    try:
        rendered = json.dumps(json.loads(text), indent=2, ensure_ascii=False, sort_keys=True)
    except (json.JSONDecodeError, TypeError):
        rendered = text
    return f"<section><h2>{html.escape(filename)}</h2><pre>{html.escape(rendered)}</pre></section>"


def _text_block(run_dir: Path, filename: str) -> str:
    path = run_dir / filename
    if not path.is_file():
        return ""
    return (
        f"<section><h2>{html.escape(filename)}</h2>"
        f"<pre>{html.escape(_read_preview(path))}</pre></section>"
    )


def _run_dirs(runs_dir: Path) -> list[Path]:
    if not runs_dir.is_dir():
        return []
    return sorted(
        (path for path in runs_dir.iterdir() if path.is_dir()), key=lambda p: p.name, reverse=True
    )


def _run_summary(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        return ""
    try:
        return _summary(json.loads(_read_preview(metrics_path)))
    except (json.JSONDecodeError, TypeError):
        return ""


def render_index(runs_dir: Path) -> str:
    runs = _run_dirs(runs_dir)
    if runs:
        items = []
        for path in runs:
            summary = _run_summary(path)
            summary_html = f'<div class="muted">{html.escape(summary)}</div>' if summary else ""
            items.append(
                f'<li><a href="/run/{quote(path.name, safe="")}">{html.escape(path.name)}</a>'
                f"{summary_html}</li>"
            )
        listing = f"<ul>{''.join(items)}</ul>"
    else:
        listing = '<p class="muted">No experiment runs found under runs/.</p>'
    body = (
        "<h1>FactorGPT runs</h1>"
        f'<p class="muted">{len(runs)} run(s) found in '
        f"<code>{html.escape(str(runs_dir))}</code></p>"
        f'<div class="card">{listing}</div>'
        "<footer>Read-only local dashboard. Press Ctrl+C in the terminal to stop.</footer>"
    )
    return _page("FactorGPT runs", body)


def _artifact_links(run_dir: Path) -> str:
    files = sorted(path for path in run_dir.iterdir() if path.is_file())
    if not files:
        return '<p class="muted">No artifact files found.</p>'
    items = "".join(
        '<li><a href="/file/'
        f'{quote(run_dir.name, safe="")}/{quote(path.name, safe="")}">'
        f"{html.escape(path.name)}</a> "
        f'<span class="muted">({path.stat().st_size:,} bytes)</span></li>'
        for path in files
    )
    return f"<ul>{items}</ul>"


def render_run(run_dir: Path) -> str:
    blocks = "".join(_json_block(run_dir, name) for name in _JSON_ARTIFACTS)
    blocks += "".join(_text_block(run_dir, name) for name in _TEXT_ARTIFACTS)
    body = (
        '<p><a href="/">← All runs</a></p>'
        f"<h1>{html.escape(run_dir.name)}</h1>"
        f"{render_analysis(run_dir)}"
        '<section id="artifacts"><h2>Artifact files</h2>'
        f'<div class="card">{_artifact_links(run_dir)}</div></section>'
        f"<details><summary>Raw JSON and report</summary>{blocks}</details>"
    )
    return _page(run_dir.name, body)


def _resolve_run(runs_dir: Path, run_id: str) -> Path | None:
    if not _SAFE_NAME.fullmatch(run_id):
        return None
    root = runs_dir.resolve()
    candidate = (root / run_id).resolve()
    if not candidate.is_dir() or not candidate.is_relative_to(root):
        return None
    return candidate


def _resolve_artifact(runs_dir: Path, run_id: str, filename: str) -> Path | None:
    if not _SAFE_NAME.fullmatch(filename):
        return None
    run_dir = _resolve_run(runs_dir, run_id)
    if run_dir is None:
        return None
    candidate = (run_dir / filename).resolve()
    if not candidate.is_file() or not candidate.is_relative_to(run_dir):
        return None
    return candidate


def _content_type(path: Path) -> str:
    return _CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")


class DashboardHandler(BaseHTTPRequestHandler):
    runs_dir: ClassVar[Path] = Path("runs")

    def _respond(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _not_found(self) -> None:
        self._respond(404, "text/plain; charset=utf-8", b"Not found\n")

    def do_GET(self) -> None:
        path = unquote(urlsplit(self.path).path)
        try:
            if path in {"", "/"}:
                payload = render_index(self.runs_dir).encode("utf-8")
                self._respond(200, "text/html; charset=utf-8", payload)
                return
            if path.startswith("/run/"):
                run_dir = _resolve_run(self.runs_dir, path.removeprefix("/run/").strip("/"))
                if run_dir is None:
                    self._not_found()
                    return
                payload = render_run(run_dir).encode("utf-8")
                self._respond(200, "text/html; charset=utf-8", payload)
                return
            if path.startswith("/file/"):
                run_id, separator, filename = path.removeprefix("/file/").partition("/")
                artifact = _resolve_artifact(self.runs_dir, run_id, filename) if separator else None
                if artifact is None:
                    self._not_found()
                    return
                self._respond(200, _content_type(artifact), artifact.read_bytes())
                return
        except OSError:
            self._not_found()
            return
        self._not_found()

    def log_message(self, fmt: str, *args: object) -> None:
        return None


def serve_dashboard(
    runs_dir: Path | str = Path("runs"),
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> int:
    root = Path(runs_dir).expanduser().resolve()
    handler = type("BoundDashboardHandler", (DashboardHandler,), {"runs_dir": root})
    try:
        server = ThreadingHTTPServer((host, port), handler)
    except OSError as exc:
        raise RuntimeError(f"cannot bind dashboard to {host}:{port}: {exc}") from exc

    display_host = f"[{host}]" if ":" in host else host
    url = f"http://{display_host}:{server.server_address[1]}/"
    print(f"FactorGPT dashboard: {url}", flush=True)
    if open_browser:
        threading.Timer(0.25, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nDashboard stopped.", flush=True)
    finally:
        server.server_close()
    return 0
