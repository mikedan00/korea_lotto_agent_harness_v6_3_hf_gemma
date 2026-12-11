//! 수치 유틸: numpy 와 같은 정의의 평균/표준편차(ddof=0)·분위수, 초기하분포, 정규 꼬리확률, 부트스트랩.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

pub const N: usize = 45;
pub const EXPECTED_HITS: f64 = 36.0 / 45.0;
/// 초기하분포 분산 n*K/N*(N-K)/N*(N-n)/(N-1)
pub const HITS_VAR: f64 = 6.0 * (6.0 / 45.0) * (39.0 / 45.0) * (39.0 / 44.0);

pub fn uniform_ll() -> f64 {
    6.0 * (1.0f64 / 45.0).ln()
}

pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// numpy `std()` (ddof=0).
pub fn std(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

/// Python `_z`: 표준편차가 0 이면 1 로 나눈다.
pub fn z45(v: &[f64; N]) -> [f64; N] {
    let m = mean(v);
    let mut sd = std(v);
    if sd == 0.0 {
        sd = 1.0;
    }
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = (v[i] - m) / sd;
    }
    out
}

/// engine `_zscore`: 표준편차가 매우 작으면 0 벡터.
pub fn zscore_vec(x: &[f64]) -> Vec<f64> {
    let m = mean(x);
    let sd = std(x);
    if sd > 1e-12 {
        x.iter().map(|v| (v - m) / sd).collect()
    } else {
        vec![0.0; x.len()]
    }
}

fn sorted(x: &[f64]) -> Vec<f64> {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// numpy quantile(method="linear").
pub fn quantile_linear(x: &[f64], q: f64) -> f64 {
    let s = sorted(x);
    let pos = q * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

/// numpy quantile(method="lower").
pub fn quantile_lower(x: &[f64], q: f64) -> f64 {
    let s = sorted(x);
    s[(q * (s.len() - 1) as f64 + 1e-12).floor() as usize]
}

/// numpy quantile(method="higher").
pub fn quantile_higher(x: &[f64], q: f64) -> f64 {
    let s = sorted(x);
    s[((q * (s.len() - 1) as f64) - 1e-12).ceil().max(0.0) as usize]
}

pub fn erfc(x: f64) -> f64 {
    libm::erfc(x)
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct HitsSig {
    pub z: f64,
    pub p_value: f64,
    pub p_two_sided: f64,
}

pub fn hits_significance(hits: &[f64]) -> HitsSig {
    if hits.is_empty() {
        return HitsSig {
            z: 0.0,
            p_value: 1.0,
            p_two_sided: 1.0,
        };
    }
    let z = (mean(hits) - EXPECTED_HITS) / (HITS_VAR / hits.len() as f64).sqrt();
    HitsSig {
        z,
        p_value: 0.5 * erfc(z / 2f64.sqrt()),
        p_two_sided: erfc(z.abs() / 2f64.sqrt()),
    }
}

/// fold 단위 재표본 평균의 백분위 신뢰구간.
pub fn bootstrap_ci(x: &[f64], n_boot: usize, level: f64, seed: u64) -> (f64, f64) {
    if x.len() < 2 {
        let m = mean(x);
        return (m, m);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = x.len();
    let means: Vec<f64> = (0..n_boot)
        .map(|_| (0..n).map(|_| x[rng.gen_range(0..n)]).sum::<f64>() / n as f64)
        .collect();
    let a = (1.0 - level) / 2.0;
    (quantile_linear(&means, a), quantile_linear(&means, 1.0 - a))
}

fn comb(n: u64, k: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

pub fn hypergeom_match_prob(k: u64) -> f64 {
    if k > 6 {
        return 0.0;
    }
    comb(6, k) * comb(39, 6 - k) / comb(45, 6)
}

pub fn exact_probability_summary() -> serde_json::Value {
    let mut m = serde_json::Map::new();
    m.insert("expected_hits".into(), EXPECTED_HITS.into());
    for k in 0..=6u64 {
        m.insert(format!("p_{k}"), hypergeom_match_prob(k).into());
    }
    m.insert(
        "p_ge_3".into(),
        (3..=6).map(hypergeom_match_prob).sum::<f64>().into(),
    );
    m.insert(
        "p_ge_4".into(),
        (4..=6).map(hypergeom_match_prob).sum::<f64>().into(),
    );
    m.insert("jackpot_odds".into(), comb(45, 6).into());
    serde_json::Value::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hypergeom_sums_to_one() {
        let s: f64 = (0..=6).map(hypergeom_match_prob).sum();
        assert!((s - 1.0).abs() < 1e-12);
        assert!((comb(45, 6) - 8_145_060.0).abs() < 1e-6);
    }

    #[test]
    fn quantiles_match_numpy() {
        let x = [1.0, 2.0, 3.0, 4.0, 10.0];
        assert_eq!(quantile_linear(&x, 0.5), 3.0);
        assert!((quantile_linear(&x, 0.9) - 7.6).abs() < 1e-12);
        assert_eq!(quantile_lower(&x, 0.025), 1.0);
        assert_eq!(quantile_higher(&x, 0.975), 10.0);
        assert_eq!(quantile_higher(&x, 0.5), 3.0);
    }

    #[test]
    fn sig_at_expected_is_half() {
        let s = hits_significance(&[0.8; 10]);
        assert!(s.z.abs() < 1e-12 && (s.p_value - 0.5).abs() < 1e-12);
    }
}
