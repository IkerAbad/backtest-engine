"""Square-root market impact: opt-in, checked against a hand computation."""

from __future__ import annotations

import math

import pytest
from backtest_engine import (
    EngineConfig,
    MovingAverage,
    PointInTimeStore,
    check_lookahead,
    run_backtest,
)
from backtest_engine.cli import main

from .helpers import DATA, load_store


@pytest.fixture(scope="module")
def store() -> PointInTimeStore:
    return load_store()


def test_linear_is_the_default() -> None:
    assert EngineConfig().impact_model == "linear"
    assert EngineConfig(impact_model="sqrt").variant(masked=True).impact_model == "sqrt"


def test_unknown_impact_model_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="impact_model"):
        EngineConfig(impact_model="cubic")


@pytest.mark.parametrize("model", ["linear", "sqrt"])
def test_every_fill_matches_the_formula(store: PointInTimeStore, model: str) -> None:
    result = run_backtest(MovingAverage(window=20), store, EngineConfig(impact_model=model))
    volume = {bar.ts: bar.volume for bar in store.rows() if bar.version == 1}
    assert result.trades
    for trade in result.trades:
        participation = trade.quantity / volume[trade.ts]
        impact = math.sqrt(participation) if model == "sqrt" else participation
        side = 1.0 if trade.side == "buy" else -1.0
        bps = 1.0 + 100.0 * impact
        assert trade.price == pytest.approx(trade.reference_price * (1.0 + side * bps / 10_000.0))
        assert trade.slippage_cost == pytest.approx(trade.notional * 100.0 * impact / 10_000.0)


def test_report_names_the_model_only_when_it_is_not_linear(store: PointInTimeStore) -> None:
    def render(model: str) -> str:
        result = run_backtest(MovingAverage(window=20), store, EngineConfig(impact_model=model))
        return result.render_html("ma", "title", "PASSED")

    assert "square root of participation" not in render("linear")
    assert "100% participation, square root of participation" in render("sqrt")


def test_detector_keeps_the_impact_model(store: PointInTimeStore) -> None:
    report = check_lookahead(
        lambda: MovingAverage(window=20), store, EngineConfig(impact_model="sqrt")
    )
    assert report.passed
    assert report.normal.config.impact_model == "sqrt"
    assert report.masked.config.impact_model == "sqrt"


def test_cli_accepts_the_impact_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", "--data", str(DATA), "--impact-model", "sqrt"]) == 0
    assert "PASSED" in capsys.readouterr().out
