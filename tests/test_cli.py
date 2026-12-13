from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import factorgpt.cli as cli_module
from factorgpt.cli import main


def test_factor_catalog_cli(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["factors"]) == 0
    payload = json.loads(capsys.readouterr().out)
    names = {row["name"] for row in payload}
    assert {"momentum_20_5", "quality_roe"}.issubset(names)


def test_cli_reports_configuration_errors(capsys: pytest.CaptureFixture[str], tmp_path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("model: {kind: tensorflow}\n", encoding="utf-8")
    assert main(["run", "--config", str(config)]) == 2
    captured = capsys.readouterr()
    assert "model.kind" in captured.err


@pytest.mark.parametrize("kind", ["hist_gradient_boosting", "gru"])
def test_cli_model_switch_clears_incompatible_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
    kind: str,
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("model: {kind: ridge, options: {alpha: 10.0}}\n", encoding="utf-8")
    captured = {}

    def fake_run(config, **kwargs):
        captured["model"] = config.model
        return SimpleNamespace(
            run_dir=tmp_path,
            manifest={"data": {"synthetic": True}},
            metrics={"confirmation": {}},
        )

    monkeypatch.setattr(cli_module, "run_experiment", fake_run)
    assert main(["demo", "--config", str(config), "--model", kind]) == 0
    assert captured["model"].kind == kind
    assert captured["model"].options == {}
    capsys.readouterr()
