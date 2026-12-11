"""Rust 엔진(rust/)과 Python 엔진의 결정론적 부분이 같은지 확인.

`cargo build --release` 로 rust/target/release/lotto 를 만든 경우에만 실행되고, 없으면 건너뛴다.
난수를 쓰는 부분(최적화 탐색, 후보 샘플링)은 두 엔진의 난수 생성기가 달라 비교하지 않는다.
점수가 동점인 전략의 top-6 적중 수는 정렬의 동점 처리 차이로 달라질 수 있어 비교하지 않는다.
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import pytest

from src.config import AppConfig
from src.data_loader import load_history
from src.engine import STRUCT_METRICS, backtest_start_index, learn_filters
from src.optimizer import collect_fold_scores, strategy_report
from src.strategies import default_strategies

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "rust" / "target" / "release" / ("lotto.exe" if (ROOT / "rust/target/release/lotto.exe").exists() else "lotto")
CSV = ROOT / "data" / "korealotto_1224V_CSV2.csv"
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="Rust 바이너리 없음 (cd rust && cargo build --release)")


@pytest.fixture(scope="module")
def rust_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("rs")
    subprocess.run([str(BIN), "run", "--data", str(CSV), "--samples", "2000", "--outdir", str(out)],
                   check=True, capture_output=True)
    return out


@pytest.fixture(scope="module")
def draws():
    return load_history(CSV, None)


def test_full_history_strategy_scores_match(rust_out, draws):
    rows = list(csv.DictReader(open(rust_out / "number_scores.csv", encoding="utf-8-sig")))
    py = {s.name: s.score(draws).scores for s in default_strategies()}
    assert len(rows) == 45
    for r in rows:
        for name, sc in py.items():
            assert abs(float(r[name]) - sc[int(r["number"])]) < 1e-9, (name, r["number"])


def test_learned_filters_match(rust_out, draws):
    rs = json.loads((rust_out / "prediction_result.json").read_text(encoding="utf-8"))["filters"]
    py = learn_filters(draws, 0.95)
    for k in STRUCT_METRICS:
        for f in ("low", "high", "mean", "std", "pass_rate"):
            assert abs(rs[k][f] - py[k][f]) < 1e-9, (k, f)
    assert abs(rs["_joint_pass_rate"]["value"] - py["_joint_pass_rate"]["value"]) < 1e-12


def test_walk_forward_strategy_edges_match(draws):
    rs = json.loads(subprocess.run([str(BIN), "backtest", "--data", str(CSV), "--json"],
                                   check=True, capture_output=True, text=True).stdout)
    cache = collect_fold_scores(draws, default_strategies(), backtest_start_index(draws, AppConfig()))
    py = {r["strategy"]: r for r in strategy_report(cache)}
    assert {r["strategy"] for r in rs} == set(py)
    for r in rs:
        assert abs(r["ll_edge"] - py[r["strategy"]]["ll_edge"]) < 1e-9, r["strategy"]
        assert r["folds"] == py[r["strategy"]]["folds"]
