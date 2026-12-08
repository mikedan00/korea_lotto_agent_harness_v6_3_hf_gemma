//! 통합 테스트: 실제 데이터 스모크, 미래 누수, 신호 주입 데이터 탐지(감사·영가설 보정), 가짜 Claude CLI 리뷰 보드.

use lotto_harness::config::AppConfig;
use lotto_harness::data::{self, Draw};
use lotto_harness::harness::{run_harness, HarnessOptions};
use lotto_harness::nulltest::null_calibration;
use lotto_harness::optimizer::{
    collect_fold_scores, holdout_evaluation, optimize_ensemble, FoldCache, OptimizeOpts,
    DEFAULT_BETAS,
};
use lotto_harness::review::apply_suggestions;
use lotto_harness::strategies::default_strategies;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use std::path::PathBuf;

fn repo_csv() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/korealotto_1224V_CSV2.csv")
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lotto_rs_test_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn small_cfg(out: &std::path::Path) -> AppConfig {
    AppConfig {
        candidate_samples: 3000,
        backtest_window: 120,
        opt_random: 120,
        opt_refine: 120,
        llm_provider: "none".into(),
        output_dir: out.display().to_string(),
        ..AppConfig::default()
    }
}

#[test]
fn real_data_smoke_and_outputs() {
    let out = tmpdir("smoke");
    let run = run_harness(
        small_cfg(&out),
        &HarnessOptions {
            data_paths: vec![repo_csv()],
            include_llm: false,
            null_sims: 0,
            save: true,
        },
        &|_| {},
    );
    assert!(
        run.agent_results.iter().all(|a| a.status == "ok"),
        "{:?}",
        run.agent_results
    );
    let p = run.pipeline.as_ref().unwrap();
    assert!(run.draws.len() >= 1224);
    assert_eq!(p.final_sets.len(), 2);
    for s in &p.final_sets {
        assert!(s.windows(2).all(|w| w[0] < w[1]) && s.iter().all(|n| (1..=45).contains(n)));
    }
    assert!(
        p.final_sets[0]
            .iter()
            .filter(|n| p.final_sets[1].contains(n))
            .count()
            <= 2
    );
    // 점수 = 네 성분의 합
    for c in p.candidates.iter().take(50) {
        assert!((c.score - (c.c_prob + c.c_pair + c.c_typical + c.c_prime)).abs() < 1e-9);
    }
    for f in [
        "prediction_result.json",
        "harness_report.json",
        "candidates.csv",
        "backtest_summary.csv",
        "number_scores.csv",
        "history.csv",
    ] {
        assert!(out.join(f).exists(), "{f}");
    }
    // 같은 seed → 같은 결과 (스레드 수와 무관)
    let run2 = run_harness(
        small_cfg(&out),
        &HarnessOptions {
            data_paths: vec![repo_csv()],
            save: false,
            ..Default::default()
        },
        &|_| {},
    );
    assert_eq!(run2.pipeline.unwrap().final_sets, p.final_sets);
}

#[test]
fn fold_cache_has_no_future_leakage() {
    let draws = data::load_csv(&repo_csv()).unwrap();
    let strategies = default_strategies();
    let start = draws.len() - 3;
    let cache = collect_fold_scores(&draws, &strategies, start);
    for i in 0..3 {
        for (k, s) in strategies.iter().enumerate() {
            assert_eq!(cache.strat(i, k), &s.score(&draws[..start + i])[..]);
        }
        let mut a = cache.actual[i].map(|x| x as u8 + 1);
        a.sort_unstable();
        assert_eq!(a, draws[start + i].numbers);
    }
}

fn planted_cache(f: usize, seed: u64) -> FoldCache {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let nrm = Normal::new(0.0, 1.0).unwrap();
    let mut scores = Vec::with_capacity(f * 3 * 45);
    let mut actual = Vec::new();
    for _ in 0..f {
        let nums: Vec<usize> = rand::seq::index::sample(&mut rng, 45, 6).into_vec();
        for k in 0..3 {
            for n in 0..45 {
                let mut v: f64 = nrm.sample(&mut rng);
                if k == 1 && nums.contains(&n) {
                    v += 1.5; // 전략 1만 실제 신호 보유
                }
                scores.push(v);
            }
        }
        actual.push([nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]]);
    }
    FoldCache {
        rounds: (1..=f as i64).collect(),
        names: vec!["noise_a".into(), "signal".into(), "noise_b".into()],
        scores,
        actual,
    }
}

#[test]
fn optimizer_finds_planted_signal_and_beats_equal_baseline() {
    let cache = planted_cache(200, 0);
    let fit = optimize_ensemble(
        &cache,
        &OptimizeOpts {
            tune_ratio: 0.7,
            n_random: 100,
            n_refine: 100,
            seed: 7,
            l2: 0.01,
            betas: &DEFAULT_BETAS,
        },
    );
    assert!(fit.holdout_edge > 0.0 && !fit.shrunk);
    let top = fit
        .weights
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert_eq!(top.0, "signal");
    let ho = holdout_evaluation(&cache, &fit, 0.7, 0).unwrap();
    assert_eq!(ho.holdout_folds, 60);
    assert_eq!(ho.holdout_rounds, (141, 200));
    assert!(ho.edge_ci95.0 > 0.0);
    assert!(ho.hits_p_one_sided < 0.01);
    assert!(ho.ensemble_minus_equal_edge_ci95.0 > 0.0);
}

/// 번호 1~9 가 두 배 잘 나오는 "불공정" 추첨 이력.
fn biased_history(n: usize, seed: u64) -> Vec<Draw> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (1..=n as i64)
        .map(|r| {
            let mut pool: Vec<u8> = (1..=45).collect();
            let mut pick = Vec::new();
            while pick.len() < 7 {
                let w: Vec<f64> = pool
                    .iter()
                    .map(|&x| if x <= 9 { 2.0 } else { 1.0 })
                    .collect();
                let tot: f64 = w.iter().sum();
                let mut u = rng.gen::<f64>() * tot;
                let mut i = 0;
                while u > w[i] {
                    u -= w[i];
                    i += 1;
                }
                pick.push(pool.remove(i.min(pool.len() - 1)));
            }
            let mut nums = [pick[0], pick[1], pick[2], pick[3], pick[4], pick[5]];
            nums.sort_unstable();
            Draw {
                round: r,
                date: String::new(),
                numbers: nums,
                bonus: pick[6],
                source: "biased".into(),
            }
        })
        .collect()
}

#[test]
fn audit_and_null_calibration_detect_biased_draws() {
    let draws = biased_history(900, 3);
    let dir = tmpdir("biased");
    let csv_path = dir.join("biased.csv");
    let mut csv = String::from("회차,추첨일,n1,n2,n3,n4,n5,n6,bonus\n");
    for d in &draws {
        csv += &format!(
            "{},x,{},{},{},{},{},{},{}\n",
            d.round,
            d.numbers[0],
            d.numbers[1],
            d.numbers[2],
            d.numbers[3],
            d.numbers[4],
            d.numbers[5],
            d.bonus
        );
    }
    std::fs::write(&csv_path, csv).unwrap();
    let mut cfg = small_cfg(&dir);
    cfg.backtest_window = 200;
    let run = run_harness(
        cfg.clone(),
        &HarnessOptions {
            data_paths: vec![csv_path],
            save: false,
            ..Default::default()
        },
        &|_| {},
    );
    let audit = run.audit.unwrap();
    let ho = run
        .pipeline
        .as_ref()
        .unwrap()
        .optimization
        .holdout
        .clone()
        .unwrap();
    assert!(ho.edge_ci95.0 > 0.0, "edge CI {:?}", ho.edge_ci95);
    assert!(ho.hits_p_one_sided < 0.01);
    assert_eq!(audit.verdict, "signal", "{:?}", audit.risk_flags);
    let n = null_calibration(&draws, &cfg, 30, &|_| {});
    assert!(
        n.holdout_edge.empirical_p <= 1.0 / 31.0 + 1e-12,
        "p={}",
        n.holdout_edge.empirical_p
    );
}

#[cfg(unix)]
#[test]
fn review_board_with_fake_claude_cli() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tmpdir("fakeclaude");
    let script = dir.join("claude");
    std::fs::write(
        &script,
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo "9.9.9 (fake)"; exit 0; fi
IN=$(cat)
case "$IN" in
  *"최적화 자문"*) R='{\"param_suggestions\": {\"backtest_window\": 9999, \"coverage_weight\": 0.5, \"evil\": 1}, \"score_weights\": {\"pair\": 0.1}, \"rationale\": [\"r\"], \"next_experiments\": []}' ;;
  *"비평가"*) R='```json\n{\"verdict\": \"revise\", \"confidence\": 0.7, \"risk_flags\": [], \"analyst_errors\": [], \"summary\": \"s\"}\n```' ;;
  *) R='## 분석\n- 우위 증거 없음' ;;
esac
printf '{"type":"result","is_error":false,"result":"%s","total_cost_usd":0.001}' "$R"
"#,
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut cfg = small_cfg(&dir);
    cfg.llm_provider = "claude_cli".into();
    cfg.claude_cli_path = script.display().to_string();
    cfg.candidate_samples = 1000;
    let run = run_harness(
        cfg.clone(),
        &HarnessOptions {
            data_paths: vec![repo_csv()],
            include_llm: true,
            null_sims: 0,
            save: false,
        },
        &|_| {},
    );
    let llm = run.llm.unwrap();
    assert_eq!(llm["ok"], true, "{llm}");
    assert_eq!(llm["critic"]["verdict"], "revise");
    let s = &llm["suggestions"];
    assert_eq!(s["backtest_window"], 600); // 허용 범위로 클램프
    assert!(s.get("evil").is_none());
    assert!((llm["total_cost_usd"].as_f64().unwrap() - 0.003).abs() < 1e-9);
    let mut cfg2 = cfg.clone();
    apply_suggestions(&mut cfg2, s);
    assert_eq!(cfg2.backtest_window, 600);
    assert_eq!(cfg2.coverage_weight, 0.5);
    assert_eq!(cfg2.score_weights.pair, 0.1);
}
