//! walk-forward 앙상블 최적화기 (Python `src/optimizer.py` 포팅).
//!
//! 1. 백테스트 구간 fold t 마다 draws[..t] 만으로 14개 전략 점수를 계산해 (F, K, 45) 로 캐싱한다.
//!    fold 들은 서로 독립이므로 rayon 으로 병렬 계산한다.
//! 2. q = softmax(β·Σ w_k z_k) 의 로그우도 edge(균등 6·ln(1/45) 대비, nats)를 tune fold 에서 최대화한다.
//!    (Dirichlet 랜덤 탐색 → 가우시안 섭동 hill-climb, 균등 가중치 쪽 L2 정규화)
//! 3. holdout fold 에서 검증하고, edge ≤ 0 이면 β 를 1/4 로 수축한다.

use crate::data::Draw;
use crate::stats::{self, bootstrap_ci, hits_significance, mean, HitsSig, EXPECTED_HITS, N};
use crate::strategies::Strategy;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma, Normal};
use rayon::prelude::*;
use serde::Serialize;

pub const DEFAULT_BETAS: [f64; 7] = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45];
const REPORT_BETAS: [f64; 5] = [0.02, 0.05, 0.1, 0.2, 0.35];

#[derive(Debug, Clone)]
pub struct FoldCache {
    pub rounds: Vec<i64>,
    pub names: Vec<String>,
    /// 길이 F*K*45, 인덱스 (f*K + k)*45 + n
    pub scores: Vec<f64>,
    /// fold 별 실제 당첨번호 6개 (0-기반 인덱스)
    pub actual: Vec<[usize; 6]>,
}

impl FoldCache {
    pub fn folds(&self) -> usize {
        self.rounds.len()
    }
    pub fn k(&self) -> usize {
        self.names.len()
    }
    pub fn strat(&self, f: usize, k: usize) -> &[f64] {
        let o = (f * self.k() + k) * N;
        &self.scores[o..o + N]
    }
    /// fold f 의 Σ_k w_k z_k
    pub fn combined(&self, f: usize, w: &[f64]) -> [f64; N] {
        let mut out = [0.0; N];
        for (k, &wk) in w.iter().enumerate() {
            if wk == 0.0 {
                continue;
            }
            for (o, s) in out.iter_mut().zip(self.strat(f, k)) {
                *o += wk * s;
            }
        }
        out
    }
}

pub fn collect_fold_scores(
    draws: &[Draw],
    strategies: &[Box<dyn Strategy>],
    start_idx: usize,
) -> FoldCache {
    let idxs: Vec<usize> = (start_idx..draws.len()).collect();
    let per_fold: Vec<Vec<f64>> = idxs
        .par_iter()
        .map(|&idx| {
            let train = &draws[..idx];
            strategies.iter().flat_map(|s| s.score(train)).collect()
        })
        .collect();
    FoldCache {
        rounds: idxs.iter().map(|&i| draws[i].round).collect(),
        names: strategies.iter().map(|s| s.name().to_string()).collect(),
        scores: per_fold.concat(),
        actual: idxs
            .iter()
            .map(|&i| draws[i].numbers.map(|n| n as usize - 1))
            .collect(),
    }
}

pub fn log_softmax(x: &[f64; N], beta: f64) -> [f64; N] {
    let m = x.iter().map(|v| beta * v).fold(f64::NEG_INFINITY, f64::max);
    let lse = x.iter().map(|v| (beta * v - m).exp()).sum::<f64>().ln();
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = beta * x[i] - m - lse;
    }
    out
}

fn edge_from_combined(c: &[f64; N], actual: &[usize; 6], beta: f64) -> f64 {
    let lp = log_softmax(c, beta);
    actual.iter().map(|&a| lp[a]).sum::<f64>() - stats::uniform_ll()
}

/// 내림차순 상위 6개 (동점은 번호가 작은 쪽 우선 — 결정론적).
pub fn top6(x: &[f64]) -> [usize; 6] {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    [idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]]
}

fn hits(top: &[usize; 6], actual: &[usize; 6]) -> f64 {
    top.iter().filter(|t| actual.contains(t)).count() as f64
}

pub fn fold_edges(
    cache: &FoldCache,
    range: std::ops::Range<usize>,
    w: &[f64],
    beta: f64,
) -> Vec<f64> {
    range
        .map(|f| edge_from_combined(&cache.combined(f, w), &cache.actual[f], beta))
        .collect()
}

pub fn mean_edge(cache: &FoldCache, range: std::ops::Range<usize>, w: &[f64], beta: f64) -> f64 {
    if range.is_empty() {
        return 0.0;
    }
    mean(&fold_edges(cache, range, w, beta))
}

/// fold 범위에서 각 β 에 대한 평균 edge 를 한 번의 가중합으로 계산.
fn mean_edges_betas(
    cache: &FoldCache,
    range: std::ops::Range<usize>,
    w: &[f64],
    betas: &[f64],
) -> Vec<f64> {
    let n = range.len().max(1) as f64;
    let mut acc = vec![0.0; betas.len()];
    for f in range {
        let c = cache.combined(f, w);
        for (a, &b) in acc.iter_mut().zip(betas) {
            *a += edge_from_combined(&c, &cache.actual[f], b);
        }
    }
    acc.iter().map(|a| a / n).collect()
}

/// 앙상블 top-6 적중 수 (β>0 이면 순위가 β 와 무관하므로 가중합만으로 결정).
pub fn ensemble_hits(cache: &FoldCache, range: std::ops::Range<usize>, w: &[f64]) -> Vec<f64> {
    range
        .map(|f| hits(&top6(&cache.combined(f, w)), &cache.actual[f]))
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct StrategyRow {
    pub strategy: String,
    pub folds: usize,
    pub mean_hits: f64,
    pub hits_vs_random: f64,
    pub hit_ge_2_rate: f64,
    pub hit_ge_3_rate: f64,
    pub ll_edge: f64,
    pub z_score: f64,
    pub p_value: f64,
    pub p_two_sided: f64,
    pub p_bonferroni: f64,
}

pub fn strategy_report(cache: &FoldCache) -> Vec<StrategyRow> {
    let k = cache.k();
    let f = cache.folds();
    (0..k)
        .into_par_iter()
        .map(|i| {
            let mut w = vec![0.0; k];
            w[i] = 1.0;
            let h = ensemble_hits(cache, 0..f, &w);
            let best_edge = mean_edges_betas(cache, 0..f, &w, &REPORT_BETAS)
                .into_iter()
                .fold(f64::NEG_INFINITY, f64::max);
            let sig = hits_significance(&h);
            let rate = |t: f64| {
                if h.is_empty() {
                    0.0
                } else {
                    h.iter().filter(|&&x| x >= t).count() as f64 / h.len() as f64
                }
            };
            StrategyRow {
                strategy: cache.names[i].clone(),
                folds: h.len(),
                mean_hits: mean(&h),
                hits_vs_random: if h.is_empty() {
                    0.0
                } else {
                    mean(&h) - EXPECTED_HITS
                },
                hit_ge_2_rate: rate(2.0),
                hit_ge_3_rate: rate(3.0),
                ll_edge: best_edge,
                z_score: sig.z,
                p_value: sig.p_value,
                p_two_sided: sig.p_two_sided,
                p_bonferroni: (sig.p_value * k as f64).min(1.0),
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct HistoryStep {
    pub stage: String,
    pub tune_edge: f64,
    pub beta: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnsembleFit {
    pub weights: Vec<(String, f64)>,
    pub beta: f64,
    pub tune_edge: f64,
    pub holdout_edge: f64,
    pub holdout_hits: f64,
    pub shrunk: bool,
    pub history: Vec<HistoryStep>,
    pub tuned_beta: f64,
}

impl EnsembleFit {
    pub fn weight_vec(&self) -> Vec<f64> {
        self.weights.iter().map(|(_, w)| *w).collect()
    }
}

pub fn tune_cut(f: usize, tune_ratio: f64) -> usize {
    if f > 1 {
        ((f as f64 * tune_ratio) as usize).max(1)
    } else {
        f
    }
}

fn project_simplex(w: &mut [f64]) {
    for v in w.iter_mut() {
        *v = v.max(0.0);
    }
    let s: f64 = w.iter().sum();
    let k = w.len() as f64;
    for v in w.iter_mut() {
        *v = if s > 0.0 { *v / s } else { 1.0 / k };
    }
}

pub struct OptimizeOpts<'a> {
    pub tune_ratio: f64,
    pub n_random: usize,
    pub n_refine: usize,
    pub seed: u64,
    pub l2: f64,
    pub betas: &'a [f64],
}

pub fn optimize_ensemble(cache: &FoldCache, o: &OptimizeOpts) -> EnsembleFit {
    let mut rng = ChaCha8Rng::seed_from_u64(o.seed);
    let f = cache.folds();
    let k = cache.k();
    let cut = tune_cut(f, o.tune_ratio);
    let uni = vec![1.0 / k as f64; k];
    let penalty = |w: &[f64]| {
        o.l2 * w
            .iter()
            .zip(&uni)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
    };

    // 랜덤 탐색 후보: 균등, one-hot K개, Dirichlet(0.6) n_random 개 → 병렬 평가
    let mut cands: Vec<Vec<f64>> = vec![uni.clone()];
    for i in 0..k {
        let mut e = vec![0.0; k];
        e[i] = 1.0;
        cands.push(e);
    }
    let gamma = Gamma::new(0.6, 1.0).unwrap();
    for _ in 0..o.n_random {
        let mut g: Vec<f64> = (0..k).map(|_| gamma.sample(&mut rng)).collect();
        let s: f64 = g.iter().sum();
        g.iter_mut().for_each(|v| *v /= s);
        cands.push(g);
    }
    let evals: Vec<Vec<f64>> = cands
        .par_iter()
        .map(|w| {
            let p = penalty(w);
            mean_edges_betas(cache, 0..cut, w, o.betas)
                .into_iter()
                .map(|e| e - p)
                .collect()
        })
        .collect();
    let (mut best, mut best_w, mut best_b) = (0.0, uni.clone(), 0.0);
    for (w, vals) in cands.iter().zip(&evals) {
        for (&b, &v) in o.betas.iter().zip(vals) {
            if v > best {
                best = v;
                best_w = w.clone();
                best_b = b;
            }
        }
    }
    let mut history = vec![HistoryStep {
        stage: "random_search".into(),
        tune_edge: best,
        beta: best_b,
    }];

    let mut step = 0.15;
    let unit = Normal::new(0.0, 1.0).unwrap();
    for it in 0..o.n_refine {
        let mut w: Vec<f64> = best_w
            .iter()
            .map(|v| v + step * unit.sample(&mut rng))
            .collect();
        project_simplex(&mut w);
        let b = (best_b * (0.15 * unit.sample(&mut rng)).exp()).clamp(0.0, 1.0);
        let v = mean_edge(cache, 0..cut, &w, b) - penalty(&w);
        if v > best {
            best = v;
            best_w = w;
            best_b = b;
        }
        if it % 50 == 49 {
            step *= 0.6;
        }
    }
    history.push(HistoryStep {
        stage: "hill_climb".into(),
        tune_edge: best,
        beta: best_b,
    });

    let hold_edge = if cut < f {
        mean_edge(cache, cut..f, &best_w, best_b)
    } else {
        0.0
    };
    let hold_hits = if cut < f {
        mean(&ensemble_hits(cache, cut..f, &best_w))
    } else {
        0.0
    };
    let shrunk = hold_edge <= 0.0;
    EnsembleFit {
        weights: cache
            .names
            .iter()
            .cloned()
            .zip(best_w.iter().copied())
            .collect(),
        beta: if shrunk { best_b * 0.25 } else { best_b },
        tune_edge: mean_edge(cache, 0..cut, &best_w, best_b),
        holdout_edge: hold_edge,
        holdout_hits: hold_hits,
        shrunk,
        history,
        tuned_beta: best_b,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Baseline {
    pub edge_nats: f64,
    pub edge_ci95: (f64, f64),
    pub mean_hits: f64,
    pub hits_p_two_sided: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Holdout {
    pub holdout_folds: usize,
    pub holdout_rounds: (i64, i64),
    pub beta_evaluated: f64,
    pub edge_nats: f64,
    pub edge_ci95: (f64, f64),
    pub mean_hits: f64,
    pub mean_hits_ci95: (f64, f64),
    pub hits_z: f64,
    pub hits_p_one_sided: f64,
    pub hits_p_two_sided: f64,
    pub baseline_equal_weights: Baseline,
    pub ensemble_minus_equal_edge: f64,
    pub ensemble_minus_equal_edge_ci95: (f64, f64),
    pub ensemble_minus_equal_hits: f64,
    pub ensemble_minus_equal_hits_ci95: (f64, f64),
}

/// 튜닝에 쓰지 않은 holdout fold 만의 순수 표본외 평가 (+ 균등 가중치 기준선과 짝지은 비교).
pub fn holdout_evaluation(
    cache: &FoldCache,
    fit: &EnsembleFit,
    tune_ratio: f64,
    seed: u64,
) -> Option<Holdout> {
    let f = cache.folds();
    let cut = tune_cut(f, tune_ratio);
    if cut >= f {
        return None;
    }
    let k = cache.k();
    let beta = if fit.tuned_beta > 0.0 {
        fit.tuned_beta
    } else {
        fit.beta.max(1e-6)
    };
    let w = fit.weight_vec();
    let eq = vec![1.0 / k as f64; k];
    let e_ens = fold_edges(cache, cut..f, &w, beta);
    let e_eq = fold_edges(cache, cut..f, &eq, beta);
    let h_ens = ensemble_hits(cache, cut..f, &w);
    let h_eq = ensemble_hits(cache, cut..f, &eq);
    let sig: HitsSig = hits_significance(&h_ens);
    let d_e: Vec<f64> = e_ens.iter().zip(&e_eq).map(|(a, b)| a - b).collect();
    let d_h: Vec<f64> = h_ens.iter().zip(&h_eq).map(|(a, b)| a - b).collect();
    Some(Holdout {
        holdout_folds: f - cut,
        holdout_rounds: (cache.rounds[cut], cache.rounds[f - 1]),
        beta_evaluated: beta,
        edge_nats: mean(&e_ens),
        edge_ci95: bootstrap_ci(&e_ens, 2000, 0.95, seed),
        mean_hits: mean(&h_ens),
        mean_hits_ci95: bootstrap_ci(&h_ens, 2000, 0.95, seed + 1),
        hits_z: sig.z,
        hits_p_one_sided: sig.p_value,
        hits_p_two_sided: sig.p_two_sided,
        baseline_equal_weights: Baseline {
            edge_nats: mean(&e_eq),
            edge_ci95: bootstrap_ci(&e_eq, 2000, 0.95, seed + 2),
            mean_hits: mean(&h_eq),
            hits_p_two_sided: hits_significance(&h_eq).p_two_sided,
        },
        ensemble_minus_equal_edge: mean(&d_e),
        ensemble_minus_equal_edge_ci95: bootstrap_ci(&d_e, 2000, 0.95, seed + 3),
        ensemble_minus_equal_hits: mean(&d_h),
        ensemble_minus_equal_hits_ci95: bootstrap_ci(&d_h, 2000, 0.95, seed + 4),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_normalizes() {
        let mut x = [0.0; N];
        x[3] = 5.0;
        let lp = log_softmax(&x, 0.3);
        let s: f64 = lp.iter().map(|v| v.exp()).sum();
        assert!((s - 1.0).abs() < 1e-12);
        // beta=0 → 균등 → edge 0
        let e = edge_from_combined(&x, &[0, 1, 2, 3, 4, 5], 0.0);
        assert!(e.abs() < 1e-12);
    }

    #[test]
    fn simplex_projection() {
        let mut w = vec![-1.0, 1.0, 3.0];
        project_simplex(&mut w);
        assert_eq!(w, vec![0.0, 0.25, 0.75]);
    }
}
