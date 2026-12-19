from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

import factorgpt.cli as cli_module
import factorgpt.dashboard as dashboard
from factorgpt.cli import main
from factorgpt.dashboard import (
    DashboardHandler,
    _fmt,
    _resolve_artifact,
    _resolve_run,
    render_index,
    render_run,
)


def _make_run(root: Path, run_id: str = "demo_1") -> Path:
    run = root / run_id
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(
        json.dumps(
            {
                "confirmation": {
                    "backtest": {"net": {"total_return": 0.125, "sharpe": 2.5}},
                    "rank_ic": {"mean": 0.42},
                }
            }
        ),
        encoding="utf-8",
    )
    (run / "manifest.json").write_text(
        json.dumps({"experiment_id": run_id, "schema_version": 1}), encoding="utf-8"
    )
    (run / "report.md").write_text("# Report\nhello from artifact\n", encoding="utf-8")
    (run / "confirmation_daily.csv").write_text("date,ret\n2020-01-02,0.01\n", encoding="utf-8")
    return run


@contextmanager
def _serve(runs_dir: Path) -> Iterator[str]:
    handler = type("TestDashboardHandler", (DashboardHandler,), {"runs_dir": runs_dir.resolve()})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _get(url: str) -> bytes:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=5) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        exc.close()
        raise


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, "True"), (7, "7"), (1.23456, "1.2346"), ("x", "x")],
)
def test_fmt_formats_scalars(value: object, expected: str) -> None:
    assert _fmt(value) == expected


def test_render_index_lists_runs_and_handles_missing_directory(tmp_path: Path) -> None:
    _make_run(tmp_path, "demo_a")
    page = render_index(tmp_path)
    assert "demo_a" in page
    assert "/run/demo_a" in page
    assert "No experiment runs found" not in page
    assert "No experiment runs found" in render_index(tmp_path / "missing")


def test_render_run_shows_summary_and_artifacts(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    page = render_run(run)
    assert "Net Sharpe" in page
    assert "2.50" in page
    assert "RankIC mean" in page
    assert "0.4200" in page
    assert "Overview" in page
    assert "hello from artifact" in page
    assert "/file/demo_1/report.md" in page


def test_render_run_tolerates_malformed_metrics(tmp_path: Path) -> None:
    run = tmp_path / "broken"
    run.mkdir()
    (run / "metrics.json").write_text("{not json", encoding="utf-8")
    page = render_run(run)
    assert "{not json" in page
    assert "Net Sharpe" not in page


def test_preview_truncates_large_files(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    (run / "report.md").write_text("x" * (dashboard._MAX_INLINE_BYTES + 10), encoding="utf-8")
    assert "[truncated]" in render_run(run)


def test_path_resolution_rejects_unsafe_names(tmp_path: Path) -> None:
    run = _make_run(tmp_path)
    (tmp_path.parent / "secret.txt").write_text("secret", encoding="utf-8")
    assert _resolve_run(tmp_path, "../secret") is None
    assert _resolve_run(tmp_path, "missing") is None
    assert _resolve_artifact(tmp_path, "demo_1", "../secret.txt") is None
    assert _resolve_artifact(tmp_path, "demo_1", "sub/file.csv") is None
    assert _resolve_artifact(tmp_path, "demo_1", "missing.csv") is None
    assert _resolve_artifact(tmp_path, "demo_1", "report.md") == (run / "report.md").resolve()


def test_http_serves_index_run_page_and_raw_artifact(tmp_path: Path) -> None:
    _make_run(tmp_path)
    with _serve(tmp_path) as base:
        index = _get(f"{base}/").decode("utf-8")
        assert "demo_1" in index
        page = _get(f"{base}/run/demo_1").decode("utf-8")
        assert "Net Sharpe" in page
        csv = _get(f"{base}/file/demo_1/confirmation_daily.csv").decode("utf-8")
        assert "2020-01-02" in csv


def test_http_returns_404_for_unknown_routes_and_traversal(tmp_path: Path) -> None:
    _make_run(tmp_path)
    (tmp_path.parent / "secret.txt").write_text("secret", encoding="utf-8")
    with _serve(tmp_path) as base:
        for path in (
            "/unknown",
            "/run/missing",
            "/file/demo_1",
            "/file/demo_1/..%2F..%2Fsecret.txt",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                _get(f"{base}{path}")
            assert exc.value.code == 404


def test_serve_dashboard_handles_interrupt_and_optional_browser(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    calls: dict[str, object] = {}

    class FakeServer:
        server_address = ("127.0.0.1", 8765)

        def __init__(self, address: tuple[str, int], handler: type) -> None:
            calls["address"] = address
            calls["handler"] = handler

        def serve_forever(self, poll_interval: float = 0.2) -> None:
            raise KeyboardInterrupt

        def server_close(self) -> None:
            calls["closed"] = True

    class FakeTimer:
        def __init__(self, delay: float, function: object, args: tuple[str]) -> None:
            calls["timer_args"] = (delay, args)

        def start(self) -> None:
            calls["timer_started"] = True

    monkeypatch.setattr(dashboard, "ThreadingHTTPServer", FakeServer)
    monkeypatch.setattr(dashboard.threading, "Timer", FakeTimer)
    monkeypatch.setattr(dashboard.webbrowser, "open", lambda url: calls.update(opened=url))

    assert dashboard.serve_dashboard(tmp_path, open_browser=True) == 0
    output = capsys.readouterr().out.lower()
    assert "http://127.0.0.1:8765/" in output
    assert "dashboard stopped" in output
    assert calls["timer_started"] is True
    assert calls["closed"] is True


def test_serve_dashboard_reports_bind_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("port busy")

    monkeypatch.setattr(dashboard, "ThreadingHTTPServer", fail)
    with pytest.raises(RuntimeError, match="cannot bind dashboard"):
        dashboard.serve_dashboard(tmp_path, open_browser=False)


def test_cli_dashboard_passes_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def fake_serve(**kwargs: object) -> int:
        calls.update(kwargs)
        return 0

    monkeypatch.setattr(cli_module, "serve_dashboard", fake_serve)
    assert (
        main(
            [
                "dashboard",
                "--runs",
                str(tmp_path),
                "--host",
                "127.0.0.1",
                "--port",
                "9999",
                "--no-browser",
            ]
        )
        == 0
    )
    assert calls == {
        "runs_dir": str(tmp_path),
        "host": "127.0.0.1",
        "port": 9999,
        "open_browser": False,
    }
