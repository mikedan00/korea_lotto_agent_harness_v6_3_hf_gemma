//! 파이프라인: walk-forward 캐싱 → 앙상블 최적화 → 학습형 구조 필터 → Gumbel top-k 후보 → 커버리지 greedy 세트 선택.
//! (Python `src/engine.py` 포팅)

use crate::config::AppConfig;
use crate::data::Draw;
use crate::optimizer::{
    collect_fold_scores, ensemble_hits, holdout_evaluation, log_softmax, optimize_ensemble,
    strategy_report, top6, tune_cut, EnsembleFit, FoldCache, HistoryStep, Holdout, OptimizeOpts,
    StrategyRow, DEFAULT_BETAS,
};
use crate::stats::{
    self, hits_significance, mean, quantile_higher, quantile_lower, std, zscore_vec, EXPECTED_HITS,
    N,
};
use crate::strategies::{
    default_strategies, is_prime, omega, pair_matrix, squarefree, zone_of, Strategy,
};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gumbel};
use rayon::prelude::*;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};

pub const STRUCT_METRICS: [&str; 9] = [
    "sum",
    "odd",
    "high",
    "consecutive_pairs",
    "last_overlap",
    "ac",
    "zones_used",
    "max_same_last_digit",
    "prime_count",
];
pub type Combo = [u8; 6];
pub type Metrics = [f64; 9];

// ---------------------------------------------------------------------------
// 1. 구조 지표 / 학습형 필터
// ---------------------------------------------------------------------------

pub fn combo_metrics(c: &Combo, last: &Combo) -> Metrics {
    let mut s = *c;
    s.sort_unstable();
    let sum: u32 = s.iter().map(|&n| n as u32).sum();
    let odd = s.iter().filter(|&&n| n % 2 == 1).count();
    let high = s.iter().filter(|&&n| n >= 23).count();
    let consec = s.windows(2).filter(|w| w[1] == w[0] + 1).count();
    let overlap = s.iter().filter(|n| last.contains(n)).count();
    let ac = crate::strategies::ac_value(&s);
    let mut zones: Vec<usize> = s.iter().map(|&n| zone_of(n)).collect();
    zones.dedup(); // 정렬된 번호 → 구간도 정렬됨
    let mut ld = [0usize; 10];
    s.iter().for_each(|&n| ld[(n % 10) as usize] += 1);
    let primes = s.iter().filter(|&&n| is_prime(n)).count();
    [
        sum as f64,
        odd as f64,
        high as f64,
        consec as f64,
        overlap as f64,
        ac as f64,
        zones.len() as f64,
        *ld.iter().max().unwrap() as f64,
        primes as f64,
    ]
}

/// (prev, d) 연속쌍마다 d 의 구조 지표. 결과는 지표별 열 벡터.
pub fn history_metrics(draws: &[Draw]) -> Vec<Vec<f64>> {
    let mut cols = vec![Vec::with_capacity(draws.len()); 9];
    for w in draws.windows(2) {
        let m = combo_metrics(&w[1].numbers, &w[0].numbers);
        for (c, v) in cols.iter_mut().zip(m) {
            c.push(v);
        }
    }
    cols
}

#[derive(Debug, Clone, Serialize)]
pub struct FilterRange {
    pub low: f64,
    pub high: f64,
    pub mean: f64,
    pub std: f64,
    pub pass_rate: f64,
}

#[derive(Debug, Clone)]
pub struct Filters {
    pub ranges: Vec<FilterRange>, // STRUCT_METRICS 순서
    pub joint_pass_rate: f64,
}

impl Filters {
    pub fn pass(&self, m: &Metrics) -> bool {
        self.ranges
            .iter()
            .zip(m)
            .all(|(r, v)| *v >= r.low && *v <= r.high)
    }
}

impl Serialize for Filters {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(10))?;
        for (k, r) in STRUCT_METRICS.iter().zip(&self.ranges) {
            map.serialize_entry(k, r)?;
        }
        map.serialize_entry(
            "_joint_pass_rate",
            &serde_json::json!({ "value": self.joint_pass_rate }),
        )?;
        map.end()
    }
}

/// 과거 당첨조합의 coverage(기본 95%)를 포함하는 지표 범위 + 평균/표준편차.
pub fn learn_filters(draws: &[Draw], coverage: f64) -> Filters {
    let hm = history_metrics(draws);
    let a = (1.0 - coverage) / 2.0;
    let mut ranges: Vec<FilterRange> = hm
        .iter()
        .map(|v| {
            let sd = std(v);
            FilterRange {
                low: quantile_lower(v, a),
                high: quantile_higher(v, 1.0 - a),
                mean: mean(v),
                std: if sd == 0.0 { 1.0 } else { sd },
                pass_rate: 0.0,
            }
        })
        .collect();
    let n = hm[0].len();
    let mut joint = vec![true; n];
    for (r, v) in ranges.iter_mut().zip(&hm) {
        let ok: Vec<bool> = v.iter().map(|x| *x >= r.low && *x <= r.high).collect();
        r.pass_rate = ok.iter().filter(|&&b| b).count() as f64 / n.max(1) as f64;
        joint.iter_mut().zip(&ok).for_each(|(j, o)| *j &= *o);
    }
    Filters {
        ranges,
        joint_pass_rate: joint.iter().filter(|&&b| b).count() as f64 / n.max(1) as f64,
    }
}

fn legacy_pass(m: &Metrics, cfg: &AppConfig) -> bool {
    m[0] >= cfg.sum_min as f64
        && m[0] <= cfg.sum_max as f64
        && (2.0..=4.0).contains(&m[1])
        && (2.0..=4.0).contains(&m[2])
        && m[3] <= 2.0
        && m[4] <= 2.0
}

// ---------------------------------------------------------------------------
// 2. 후보 생성
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub numbers: Combo,
    pub score: f64,
    pub c_prob: f64,
    pub c_pair: f64,
    pub c_typical: f64,
    pub c_prime: f64,
    pub log_prob: f64,
    pub log_prob_vs_uniform: f64,
    pub pair_score: f64,
    pub typicality: f64,
    pub prime_struct_score: f64,
    #[serde(serialize_with = "ser_metrics")]
    pub metrics: Metrics,
}

fn ser_metrics<S: Serializer>(m: &Metrics, s: S) -> Result<S::Ok, S::Error> {
    let mut map = s.serialize_map(Some(9))?;
    for (k, v) in STRUCT_METRICS.iter().zip(m) {
        map.serialize_entry(k, &(*v as i64))?;
    }
    map.end()
}

impl Candidate {
    pub fn numbers_str(&self) -> String {
        self.numbers
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// 소인수 구조 전형성: omega_sum / squarefree / semiprime 의 과거 분포 대비 |z| 평균의 음수.
fn prime_struct_scorer(draws: &[Draw]) -> impl Fn(&Combo) -> f64 + Sync {
    let luts: [Vec<f64>; 3] = [
        (0..=45u8)
            .map(|n| if n == 0 { 0.0 } else { omega(n) as f64 })
            .collect(),
        (0..=45u8)
            .map(|n| if n == 0 { 0.0 } else { squarefree(n) as f64 })
            .collect(),
        (0..=45u8)
            .map(|n| {
                if n == 0 {
                    0.0
                } else {
                    f64::from(u8::from(omega(n) == 2))
                }
            })
            .collect(),
    ];
    let refs: Vec<(f64, f64)> = luts
        .iter()
        .map(|lut| {
            let h: Vec<f64> = draws
                .iter()
                .map(|d| d.numbers.iter().map(|&n| lut[n as usize]).sum())
                .collect();
            let sd = std(&h);
            (mean(&h), if sd == 0.0 { 1.0 } else { sd })
        })
        .collect();
    move |c: &Combo| {
        let mut s = 0.0;
        for (lut, (mu, sd)) in luts.iter().zip(&refs) {
            let v: f64 = c.iter().map(|&n| lut[n as usize]).sum();
            s -= ((v - mu) / sd).abs();
        }
        s / 3.0
    }
}

const GUMBEL_CHUNK: usize = 4096;

pub fn generate_candidates(
    draws: &[Draw],
    probs: &[f64; N],
    ens_z: &[f64; N],
    cfg: &AppConfig,
    filters: &Filters,
    prob_scale: f64,
) -> Vec<Candidate> {
    let last = draws.last().unwrap().numbers;
    let logp: Vec<f64> = ens_z.iter().map(|z| cfg.explore_temperature * z).collect();
    let m = cfg.candidate_samples * 4;

    // Gumbel top-k: 청크마다 (seed, 청크번호) 로 시드를 고정 → 스레드 수와 무관하게 결정론적
    let n_chunks = m.div_ceil(GUMBEL_CHUNK);
    let mut combos: Vec<Combo> = (0..n_chunks)
        .into_par_iter()
        .flat_map_iter(|ci| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                cfg.seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(ci as u64 + 1)),
            );
            let g = Gumbel::new(0.0, 1.0).unwrap();
            let len = GUMBEL_CHUNK.min(m - ci * GUMBEL_CHUNK);
            (0..len)
                .map(|_| {
                    let keys: Vec<f64> = logp.iter().map(|l| l + g.sample(&mut rng)).collect();
                    let t = top6(&keys);
                    let mut c = t.map(|i| (i + 1) as u8);
                    c.sort_unstable();
                    c
                })
                .collect::<Vec<_>>()
        })
        .collect();
    combos.par_sort_unstable();
    combos.dedup();

    let mut kept: Vec<(Combo, Metrics)> = combos
        .into_par_iter()
        .map(|c| (c, combo_metrics(&c, &last)))
        .filter(|(_, m)| {
            if cfg.use_learned_filters {
                filters.pass(m)
            } else {
                legacy_pass(m, cfg)
            }
        })
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    if kept.len() > cfg.candidate_samples {
        kept.partial_shuffle(&mut rng, cfg.candidate_samples);
        kept.truncate(cfg.candidate_samples);
    }

    let logq_lut: Vec<f64> = probs.iter().map(|q| (q + 1e-15).ln()).collect();
    let pm = pair_matrix(draws);
    let expected = (draws.len() as f64 * (6.0 / 45.0) * (5.0 / 44.0)).max(1e-9);
    let mut lift = vec![[0.0f64; 46]; 46];
    for a in 1..=45 {
        for b in 1..=45 {
            if a != b {
                lift[a][b] = ((pm[a][b] + 1.0) / (expected + 1.0)).ln();
            }
        }
    }
    let prime_score = prime_struct_scorer(draws);

    struct Raw {
        logq: f64,
        pair: f64,
        typical: f64,
        prime: f64,
    }
    let raws: Vec<Raw> = kept
        .par_iter()
        .map(|(c, m)| {
            let mut pair = 0.0;
            for i in 0..6 {
                for j in i + 1..6 {
                    pair += lift[c[i] as usize][c[j] as usize];
                }
            }
            let typical = -filters
                .ranges
                .iter()
                .zip(m)
                .map(|(r, v)| ((v - r.mean) / r.std).abs())
                .sum::<f64>()
                / STRUCT_METRICS.len() as f64;
            Raw {
                logq: c.iter().map(|&n| logq_lut[n as usize - 1]).sum(),
                pair,
                typical,
                prime: prime_score(c),
            }
        })
        .collect();
    let col = |f: fn(&Raw) -> f64| zscore_vec(&raws.iter().map(f).collect::<Vec<_>>());
    let (zq, zp, zt, zr) = (
        col(|r| r.logq),
        col(|r| r.pair),
        col(|r| r.typical),
        col(|r| r.prime),
    );
    let w = cfg.score_weights;
    let uni = stats::uniform_ll();
    let mut out: Vec<Candidate> = kept
        .iter()
        .zip(&raws)
        .enumerate()
        .map(|(i, ((c, m), r))| {
            let c_prob = prob_scale * w.prob * zq[i];
            let c_pair = w.pair * zp[i];
            let c_typical = w.typical * zt[i];
            let c_prime = w.prime * zr[i];
            Candidate {
                numbers: *c,
                score: c_prob + c_pair + c_typical + c_prime,
                c_prob,
                c_pair,
                c_typical,
                c_prime,
                log_prob: r.logq,
                log_prob_vs_uniform: r.logq - uni,
                pair_score: r.pair,
                typicality: r.typical,
                prime_struct_score: r.prime,
                metrics: *m,
            }
        })
        .collect();
    out.par_sort_by(|a, b| b.score.total_cmp(&a.score).then(a.numbers.cmp(&b.numbers)));
    out
}

// ---------------------------------------------------------------------------
// 3. 최종 세트 선택
// ---------------------------------------------------------------------------

/// 점수 + 신규 번호 커버리지 보너스 greedy (세트 간 overlap 제한).
pub fn select_final_sets(
    cands: &[Candidate],
    n_sets: usize,
    max_overlap: usize,
    coverage_weight: f64,
    pool: usize,
) -> Vec<Combo> {
    let top = &cands[..cands.len().min(pool)];
    let mut selected: Vec<Combo> = Vec::new();
    let mut covered = [false; 46];
    while selected.len() < n_sets {
        let mut best: Option<Combo> = None;
        let mut best_val = f64::NEG_INFINITY;
        for c in top {
            if selected.contains(&c.numbers)
                || selected
                    .iter()
                    .any(|p| p.iter().filter(|n| c.numbers.contains(n)).count() > max_overlap)
            {
                continue;
            }
            let new = c.numbers.iter().filter(|&&n| !covered[n as usize]).count();
            let val = c.score + coverage_weight * new as f64;
            if val > best_val {
                best_val = val;
                best = Some(c.numbers);
            }
        }
        let Some(b) = best else { break };
        b.iter().for_each(|&n| covered[n as usize] = true);
        selected.push(b);
    }
    selected
}

#[derive(Debug, Clone, Serialize)]
pub struct FinalSetDetail {
    pub set: usize,
    pub score_rank: usize,
    #[serde(flatten)]
    pub candidate: Candidate,
}

pub fn final_set_table(cands: &[Candidate], sets: &[Combo]) -> Vec<FinalSetDetail> {
    sets.iter()
        .enumerate()
        .filter_map(|(i, s)| {
            cands
                .iter()
                .position(|c| &c.numbers == s)
                .map(|r| FinalSetDetail {
                    set: i + 1,
                    score_rank: r + 1,
                    candidate: cands[r].clone(),
                })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 4. 파이프라인
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct BacktestDetail {
    pub round: i64,
    pub strategy: String,
    pub prediction: String,
    pub actual: String,
    pub hits: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct NumberScore {
    pub number: u8,
    pub strategy_scores: Vec<f64>,
    pub ensemble_z: f64,
    pub prob: f64,
    pub prob_vs_uniform: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Optimization {
    pub weights: serde_json::Map<String, serde_json::Value>,
    pub beta: f64,
    pub tune_folds: usize,
    pub holdout_folds: usize,
    pub tune_edge_nats: f64,
    pub holdout_edge_nats: f64,
    pub holdout_mean_hits: f64,
    pub random_expected_hits: f64,
    pub ensemble_mean_hits_all_folds: f64,
    pub ensemble_hits_z: f64,
    pub ensemble_hits_p_value: f64,
    pub holdout: Option<Holdout>,
    pub beta_tuned: f64,
    pub shrunk_to_uniform: bool,
    pub log_prob_basis: &'static str,
    pub history: Vec<HistoryStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineResult {
    pub target_round: i64,
    pub data_rounds: (i64, i64, usize),
    pub strategy_names: Vec<String>,
    pub backtest_summary: Vec<StrategyRow>,
    #[serde(skip)]
    pub backtest_detail: Vec<BacktestDetail>,
    pub number_scores: Vec<NumberScore>,
    #[serde(skip)]
    pub candidates: Vec<Candidate>,
    pub candidate_count: usize,
    pub final_sets: Vec<Combo>,
    pub final_set_details: Vec<FinalSetDetail>,
    pub filters: Filters,
    pub optimization: Optimization,
    pub probability: serde_json::Value,
    pub timings_ms: serde_json::Map<String, serde_json::Value>,
}

pub fn backtest_start_index(draws: &[Draw], cfg: &AppConfig) -> usize {
    cfg.min_train_rounds
        .max(draws.len().saturating_sub(cfg.backtest_window))
}

pub fn build_backtest_detail(cache: &FoldCache) -> Vec<BacktestDetail> {
    let join = |v: &mut Vec<usize>| {
        v.sort_unstable();
        v.iter()
            .map(|i| (i + 1).to_string())
            .collect::<Vec<_>>()
            .join("-")
    };
    let mut rows = Vec::with_capacity(cache.k() * cache.folds());
    for (k, name) in cache.names.iter().enumerate() {
        for f in 0..cache.folds() {
            let mut pred = top6(cache.strat(f, k)).to_vec();
            let mut act = cache.actual[f].to_vec();
            let hits = pred.iter().filter(|p| act.contains(p)).count();
            rows.push(BacktestDetail {
                round: cache.rounds[f],
                strategy: name.clone(),
                prediction: join(&mut pred),
                actual: join(&mut act),
                hits,
            });
        }
    }
    rows
}

/// 전체 이력 기준 앙상블 확률 q 와 앙상블 z.
pub fn ensemble_number_view(outputs: &[[f64; N]], w: &[f64], beta: f64) -> ([f64; N], [f64; N]) {
    let mut raw = [0.0; N];
    for (o, &wk) in outputs.iter().zip(w) {
        for i in 0..N {
            raw[i] += wk * o[i];
        }
    }
    let lp = log_softmax(&raw, beta);
    let probs = lp.map(f64::exp);
    let (m, sd) = (mean(&raw), std(&raw));
    let sd = if sd == 0.0 { 1.0 } else { sd };
    (probs, raw.map(|v| (v - m) / sd))
}

pub fn run_core_pipeline(
    draws: &[Draw],
    cfg: &AppConfig,
    progress: &dyn Fn(&str),
) -> PipelineResult {
    let strategies: Vec<Box<dyn Strategy>> = default_strategies();
    let mut timings = serde_json::Map::new();
    let mut t0 = std::time::Instant::now();
    let mut lap = |key: &str, t0: &mut std::time::Instant| {
        timings.insert(key.into(), (t0.elapsed().as_secs_f64() * 1000.0).into());
        *t0 = std::time::Instant::now();
    };

    progress("walk-forward 전략 점수 캐싱 (rayon 병렬)");
    let cache = collect_fold_scores(draws, &strategies, backtest_start_index(draws, cfg));
    let detail = build_backtest_detail(&cache);
    let mut summary = strategy_report(&cache);
    summary.sort_by(|a, b| b.ll_edge.total_cmp(&a.ll_edge));
    lap("fold_cache_and_report", &mut t0);

    progress("앙상블 가중치/온도 최적화");
    let k = cache.k();
    let fit: EnsembleFit = if cfg.optimize && cache.folds() >= 10 {
        optimize_ensemble(
            &cache,
            &OptimizeOpts {
                tune_ratio: cfg.tune_ratio,
                n_random: cfg.opt_random,
                n_refine: cfg.opt_refine,
                seed: cfg.seed,
                l2: 0.01,
                betas: &DEFAULT_BETAS,
            },
        )
    } else {
        let mut f = optimize_ensemble(
            &cache,
            &OptimizeOpts {
                tune_ratio: cfg.tune_ratio,
                n_random: 0,
                n_refine: 0,
                seed: cfg.seed,
                l2: 0.01,
                betas: &[0.1],
            },
        );
        f.weights.iter_mut().for_each(|(_, w)| *w = 1.0 / k as f64);
        f
    };
    lap("optimize", &mut t0);

    let w_vec = fit.weight_vec();
    let ens_hits = ensemble_hits(&cache, 0..cache.folds(), &w_vec);
    let ens_sig = hits_significance(&ens_hits);
    let cut = tune_cut(cache.folds(), cfg.tune_ratio);

    progress("전체 이력 기준 번호 확률 산출");
    let outputs: Vec<[f64; N]> = strategies.par_iter().map(|s| s.score(draws)).collect();
    let (probs, ens_z) = ensemble_number_view(&outputs, &w_vec, fit.beta);
    let mut number_scores: Vec<NumberScore> = (0..N)
        .map(|i| NumberScore {
            number: (i + 1) as u8,
            strategy_scores: outputs.iter().map(|o| o[i]).collect(),
            ensemble_z: ens_z[i],
            prob: probs[i],
            prob_vs_uniform: probs[i] * 45.0,
        })
        .collect();
    number_scores.sort_by(|a, b| b.ensemble_z.total_cmp(&a.ensemble_z));

    progress("구조 필터 학습 및 후보 생성");
    let filters = learn_filters(draws, cfg.filter_coverage);
    let candidates = generate_candidates(
        draws,
        &probs,
        &ens_z,
        cfg,
        &filters,
        if fit.shrunk { 0.5 } else { 1.0 },
    );
    let final_sets = select_final_sets(
        &candidates,
        cfg.n_sets,
        cfg.max_overlap,
        cfg.coverage_weight,
        400,
    );
    let final_set_details = final_set_table(&candidates, &final_sets);
    lap("candidates", &mut t0);
    let holdout = if cache.folds() >= 2 {
        holdout_evaluation(&cache, &fit, cfg.tune_ratio, cfg.seed)
    } else {
        None
    };
    lap("holdout_bootstrap", &mut t0);

    let optimization = Optimization {
        weights: fit
            .weights
            .iter()
            .map(|(n, w)| (n.clone(), (*w).into()))
            .collect(),
        beta: fit.beta,
        tune_folds: cut,
        holdout_folds: cache.folds() - cut,
        tune_edge_nats: fit.tune_edge,
        holdout_edge_nats: fit.holdout_edge,
        holdout_mean_hits: fit.holdout_hits,
        random_expected_hits: EXPECTED_HITS,
        ensemble_mean_hits_all_folds: mean(&ens_hits),
        ensemble_hits_z: ens_sig.z,
        ensemble_hits_p_value: ens_sig.p_value,
        holdout,
        beta_tuned: fit.tuned_beta,
        shrunk_to_uniform: fit.shrunk,
        log_prob_basis: "후보의 log_prob 는 최종(수축 후) beta 로 계산한 앙상블 확률 기준",
        history: fit.history.clone(),
    };
    let last_round = draws.last().unwrap().round;
    PipelineResult {
        target_round: if cfg.target_round > 0 {
            cfg.target_round
        } else {
            last_round + 1
        },
        data_rounds: (draws[0].round, last_round, draws.len()),
        strategy_names: cache.names.clone(),
        backtest_summary: summary,
        backtest_detail: detail,
        number_scores,
        candidate_count: candidates.len(),
        candidates,
        final_sets,
        final_set_details,
        filters,
        optimization,
        probability: stats::exact_probability_summary(),
        timings_ms: timings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_example() {
        let m = combo_metrics(&[1, 2, 3, 10, 20, 45], &[1, 5, 6, 7, 8, 9]);
        assert_eq!(m[0], 81.0); // sum
        assert_eq!(m[1], 3.0); // odd: 1,3,45
        assert_eq!(m[2], 1.0); // high: 45
        assert_eq!(m[3], 2.0); // 1-2, 2-3
        assert_eq!(m[4], 1.0); // overlap 1
        assert_eq!(m[6], 4.0); // zones 0,1,2,4
        assert_eq!(m[7], 2.0); // last digit 0: 10,20
        assert_eq!(m[8], 2.0); // primes 2,3
    }
}
