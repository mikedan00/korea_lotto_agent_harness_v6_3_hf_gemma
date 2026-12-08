//! 영가설 보정(Null calibration) — Rust 버전에서 새로 추가.
//!
//! 공정 추첨(45개 중 6개 균등 무작위 + 보너스)으로 실제와 같은 길이의 가짜 이력을 S 번 만들고,
//! 각 이력에 **똑같은** walk-forward 캐싱 → 앙상블 최적화 → holdout 평가를 돌린다.
//! 이렇게 얻은 "신호가 전혀 없을 때"의 holdout edge·적중·최소 전략 p 값 분포와 실제 값을 비교해
//! 경험적 p-value 를 낸다. 최적화·다중비교·부트스트랩 근사에서 오는 낙관 편향을 통째로 보정한다.
//! Python 에서는 시뮬레이션 1회가 수십 초라 비현실적이었고, Rust + rayon 으로 가능해졌다.

use crate::config::AppConfig;
use crate::data::Draw;
use crate::engine::backtest_start_index;
use crate::optimizer::{
    collect_fold_scores, ensemble_hits, mean_edge, optimize_ensemble, strategy_report, tune_cut,
    OptimizeOpts, DEFAULT_BETAS,
};
use crate::stats::{mean, quantile_linear, std};
use crate::strategies::default_strategies;
use rand::seq::index::sample;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct NullSample {
    pub holdout_edge: f64,
    pub holdout_hits: f64,
    pub min_strategy_p: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Dist {
    pub real: f64,
    pub null_mean: f64,
    pub null_sd: f64,
    pub null_p05: f64,
    pub null_p50: f64,
    pub null_p95: f64,
    /// 단측 경험적 p: P_null(X ≥ real) (min_strategy_p 는 P_null(X ≤ real))
    pub empirical_p: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct NullCalibration {
    pub sims: usize,
    pub seed: u64,
    pub holdout_edge: Dist,
    pub holdout_hits: Dist,
    pub min_strategy_p: Dist,
    pub samples: Vec<NullSample>,
    pub elapsed_ms: f64,
    pub interpretation: String,
}

/// 실제 이력과 같은 회차 번호를 갖는 공정 무작위 이력.
pub fn synthetic_fair_history(template: &[Draw], seed: u64) -> Vec<Draw> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    template
        .iter()
        .map(|d| {
            let idx = sample(&mut rng, 45, 7).into_vec();
            let mut nums = [0u8; 6];
            for (k, i) in idx[..6].iter().enumerate() {
                nums[k] = (*i + 1) as u8;
            }
            nums.sort_unstable();
            Draw {
                round: d.round,
                date: d.date.clone(),
                numbers: nums,
                bonus: (idx[6] + 1) as u8,
                source: "null".into(),
            }
        })
        .collect()
}

/// 한 이력에 대해 엔진의 통계 부분(후보 생성 제외)을 실행.
pub fn evaluate_history(draws: &[Draw], cfg: &AppConfig) -> NullSample {
    let strategies = default_strategies();
    let cache = collect_fold_scores(draws, &strategies, backtest_start_index(draws, cfg));
    let f = cache.folds();
    let fit = optimize_ensemble(
        &cache,
        &OptimizeOpts {
            tune_ratio: cfg.tune_ratio,
            n_random: if cfg.optimize { cfg.opt_random } else { 0 },
            n_refine: if cfg.optimize { cfg.opt_refine } else { 0 },
            seed: cfg.seed,
            l2: 0.01,
            betas: &DEFAULT_BETAS,
        },
    );
    let cut = tune_cut(f, cfg.tune_ratio);
    let w = fit.weight_vec();
    let beta = if fit.tuned_beta > 0.0 {
        fit.tuned_beta
    } else {
        fit.beta.max(1e-6)
    };
    let min_p = strategy_report(&cache)
        .iter()
        .map(|r| r.p_value)
        .fold(1.0, f64::min);
    NullSample {
        holdout_edge: mean_edge(&cache, cut..f, &w, beta),
        holdout_hits: mean(&ensemble_hits(&cache, cut..f, &w)),
        min_strategy_p: min_p,
    }
}

fn dist(real: f64, xs: &[f64], lower_is_extreme: bool) -> Dist {
    let s = xs.len() as f64;
    let extreme = xs
        .iter()
        .filter(|&&x| {
            if lower_is_extreme {
                x <= real
            } else {
                x >= real
            }
        })
        .count() as f64;
    Dist {
        real,
        null_mean: mean(xs),
        null_sd: std(xs),
        null_p05: quantile_linear(xs, 0.05),
        null_p50: quantile_linear(xs, 0.5),
        null_p95: quantile_linear(xs, 0.95),
        empirical_p: (1.0 + extreme) / (1.0 + s),
    }
}

pub fn null_calibration(
    draws: &[Draw],
    cfg: &AppConfig,
    sims: usize,
    progress: &(dyn Fn(&str) + Sync),
) -> NullCalibration {
    let t0 = std::time::Instant::now();
    let real = evaluate_history(draws, cfg);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let samples: Vec<NullSample> = (0..sims)
        .into_par_iter()
        .map(|i| {
            let h =
                synthetic_fair_history(draws, cfg.seed.wrapping_add(1_000_003 * (i as u64 + 1)));
            let s = evaluate_history(&h, cfg);
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n % 25 == 0 || n == sims {
                progress(&format!("null 시뮬레이션 {n}/{sims}"));
            }
            s
        })
        .collect();
    let col = |f: fn(&NullSample) -> f64| samples.iter().map(f).collect::<Vec<_>>();
    let edge = dist(real.holdout_edge, &col(|s| s.holdout_edge), false);
    let hits = dist(real.holdout_hits, &col(|s| s.holdout_hits), false);
    let minp = dist(real.min_strategy_p, &col(|s| s.min_strategy_p), true);
    let interpretation = if edge.empirical_p <= 0.05 {
        format!("실제 holdout edge 가 공정 무작위 이력 {sims}개 중 상위 {:.1}% — 무작위로 설명하기 어려움 (추가 검증 필요)", edge.empirical_p * 100.0)
    } else {
        format!("실제 holdout edge 는 공정 무작위 이력의 분포 안에 있음 (경험적 p={:.3}) — 신호 증거 없음", edge.empirical_p)
    };
    NullCalibration {
        sims,
        seed: cfg.seed,
        holdout_edge: edge,
        holdout_hits: hits,
        min_strategy_p: minp,
        samples,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        interpretation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_history_is_valid() {
        let tmpl: Vec<Draw> = (1..=50)
            .map(|r| Draw {
                round: r,
                date: String::new(),
                numbers: [1, 2, 3, 4, 5, 6],
                bonus: 7,
                source: String::new(),
            })
            .collect();
        let h = synthetic_fair_history(&tmpl, 1);
        assert_eq!(crate::data::validate_draws(h.clone()).unwrap().len(), 50);
        assert_ne!(h[0].numbers, h[1].numbers);
    }
}
