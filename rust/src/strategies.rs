//! 14개 번호 점수 전략 (Python `src/strategies.py` 와 같은 수식).
//! 모든 전략은 넘겨받은 과거 draws 만 사용한다 → walk-forward 에서 미래 누수 없음.
//! 점수 배열 인덱스 i 는 번호 i+1 을 뜻한다.

use crate::data::Draw;
use crate::stats::{z45, N};

pub type Scores = [f64; N];

pub const PRIME_BASIS: [usize; 14] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
pub const ZONES: [(u8, u8); 5] = [(1, 9), (10, 19), (20, 29), (30, 39), (40, 45)];

pub fn is_prime(n: u8) -> bool {
    PRIME_BASIS.contains(&(n as usize))
}

pub fn zone_of(n: u8) -> usize {
    ZONES
        .iter()
        .position(|&(lo, hi)| lo <= n && n <= hi)
        .expect("1..=45")
}

/// 번호 n 의 PRIME_BASIS 지수 벡터.
pub fn factor_exponents(n: u8) -> [u32; 14] {
    let mut x = n as usize;
    let mut out = [0u32; 14];
    for (i, &p) in PRIME_BASIS.iter().enumerate() {
        while x > 1 && x % p == 0 {
            out[i] += 1;
            x /= p;
        }
    }
    out
}

pub fn omega(n: u8) -> u32 {
    factor_exponents(n).iter().sum()
}

pub fn squarefree(n: u8) -> u32 {
    u32::from(factor_exponents(n).iter().all(|&e| e <= 1))
}

pub fn ac_value(nums: &[u8]) -> i32 {
    let mut s = nums.to_vec();
    s.sort_unstable();
    let mut diffs: Vec<u8> = Vec::new();
    for i in 0..s.len() {
        for j in i + 1..s.len() {
            diffs.push(s[j] - s[i]);
        }
    }
    diffs.sort_unstable();
    diffs.dedup();
    diffs.len() as i32 - (s.len() as i32 - 1)
}

fn tail(draws: &[Draw], w: usize) -> &[Draw] {
    &draws[draws.len().saturating_sub(w)..]
}

fn counts(draws: &[Draw]) -> Scores {
    let mut c = [0.0; N];
    for d in draws {
        for &n in &d.numbers {
            c[n as usize - 1] += 1.0;
        }
    }
    c
}

/// 번호쌍 동시출현 행렬(46×46, 1-기반) + 기대값 쪽 수축.
pub fn pair_matrix(draws: &[Draw]) -> Vec<[f64; 46]> {
    let mut mat = vec![[0.0f64; 46]; 46];
    for d in draws {
        for i in 0..6 {
            for j in i + 1..6 {
                let (a, b) = (d.numbers[i] as usize, d.numbers[j] as usize);
                mat[a][b] += 1.0;
                mat[b][a] += 1.0;
            }
        }
    }
    let expected = draws.len() as f64 * (6.0 / 45.0) * (5.0 / 44.0);
    for i in 1..=45 {
        for j in 1..=45 {
            if i != j {
                mat[i][j] = (mat[i][j] + 0.25 * expected) / 1.25;
            }
        }
    }
    mat
}

pub trait Strategy: Send + Sync {
    fn name(&self) -> &'static str;
    fn explanation(&self) -> &'static str;
    fn score(&self, draws: &[Draw]) -> Scores;
}

macro_rules! strategy {
    ($ty:ident, $name:literal, $expl:literal, |$s:ident, $d:ident| $body:block) => {
        pub struct $ty;
        impl Strategy for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn explanation(&self) -> &'static str {
                $expl
            }
            #[allow(unused_variables)]
            fn score(&self, $d: &[Draw]) -> Scores {
                let $s = self;
                $body
            }
        }
    };
}

strategy!(
    LongFrequency,
    "long_frequency",
    "전체 이력의 장기 출현 빈도 z-score",
    |s, draws| { z45(&counts(draws)) }
);

strategy!(
    RecentDecay,
    "recent_decay",
    "최근 회차에 더 큰 가중치를 주는 지수 감쇠 빈도 (반감기 45회)",
    |s, draws| {
        let half_life = 45.0;
        let latest = draws.last().unwrap().round;
        let mut sc = [0.0; N];
        for d in draws {
            let age = (latest - d.round).max(0) as f64;
            let w = 0.5f64.powf(age / half_life);
            for &n in &d.numbers {
                sc[n as usize - 1] += w;
            }
        }
        z45(&sc)
    }
);

strategy!(
    Gap,
    "gap",
    "현재 미출현 간격 / 평균 출현 간격 기반 overdue 점수",
    |s, draws| {
        let latest = draws.last().unwrap().round;
        let mut by: Vec<Vec<i64>> = vec![Vec::new(); N];
        for d in draws {
            for &n in &d.numbers {
                by[n as usize - 1].push(d.round);
            }
        }
        let mut sc = [0.0; N];
        for (i, r) in by.iter().enumerate() {
            if r.len() <= 1 {
                continue;
            }
            let avg = (r[r.len() - 1] - r[0]) as f64 / (r.len() - 1) as f64;
            sc[i] = (latest - r[r.len() - 1]) as f64 / (avg + 1e-9);
        }
        z45(&sc)
    }
);

strategy!(
    HotCold,
    "hot_cold",
    "최근 30회 hot 신호와 장기 과소/과다 출현 균형",
    |s, draws| {
        let zr = z45(&counts(tail(draws, 30)));
        let zl = z45(&counts(draws));
        let mut sc = [0.0; N];
        for i in 0..N {
            sc[i] = 0.75 * zr[i] + 0.25 * zl[i];
        }
        z45(&sc)
    }
);

strategy!(
    Momentum,
    "momentum",
    "최근 30회 출현률 - 전체 출현률",
    |s, draws| {
        let recent = tail(draws, 30);
        let cr = counts(recent);
        let ca = counts(draws);
        let mut sc = [0.0; N];
        for i in 0..N {
            sc[i] = cr[i] / recent.len().max(1) as f64 - ca[i] / draws.len().max(1) as f64;
        }
        z45(&sc)
    }
);

strategy!(
    Bayes,
    "bayes",
    "Beta-Binomial 사후평균, 약한 균등 prior 포함",
    |s, draws| {
        let a0 = 30.0 * 6.0 / 45.0;
        let b0 = 30.0 * (1.0 - 6.0 / 45.0);
        let c = counts(draws);
        let mut sc = [0.0; N];
        for i in 0..N {
            sc[i] = (a0 + c[i]) / (a0 + b0 + draws.len() as f64);
        }
        z45(&sc)
    }
);

strategy!(
    PairAffinity,
    "pair_affinity",
    "번호별 평균 pair co-occurrence affinity",
    |s, draws| {
        let m = pair_matrix(draws);
        let mut sc = [0.0; N];
        for n in 1..=45 {
            sc[n - 1] = m[n][1..].iter().sum::<f64>() / 44.0;
        }
        z45(&sc)
    }
);

strategy!(
    AntiCrowd,
    "anti_crowd",
    "직전 회차 반복과 생일수 편향을 완화하는 contrarian 보정",
    |s, draws| {
        let last = draws.last().unwrap().numbers;
        let odd_set = [1u8, 7, 11, 13, 17, 23, 29, 31, 37, 41, 43];
        let mut sc = [0.0; N];
        for n in 1..=45u8 {
            let mut v = 0.0;
            if last.contains(&n) {
                v -= 0.8;
            }
            if n > 31 {
                v += 0.15;
            }
            if odd_set.contains(&n) {
                v += 0.05;
            }
            sc[n as usize - 1] = v;
        }
        z45(&sc)
    }
);

/// Python `_z({p: ...})` 는 1..45 전체(소수가 아닌 칸은 0)에 대해 표준화한다. 그 정의를 그대로 따른다.
fn z_over_primes(vals: &[f64; 14]) -> [f64; 14] {
    let mut full = [0.0; N];
    for (i, &p) in PRIME_BASIS.iter().enumerate() {
        full[p - 1] = vals[i];
    }
    let z = z45(&full);
    let mut out = [0.0; 14];
    for (i, &p) in PRIME_BASIS.iter().enumerate() {
        out[i] = z[p - 1];
    }
    out
}

strategy!(
    PrimeFactor,
    "prime_factor",
    "당첨번호를 소인수분해하여 소인수 성분의 장기/최근/갭 신호를 점수화",
    |s, draws| {
        let recent_window = 60;
        let latest = draws.last().unwrap().round;
        let fac: Vec<[u32; 14]> = (1..=45u8).map(factor_exponents).collect();
        let mut total = [0.0; 14];
        let mut recent = [0.0; 14];
        let mut present: Vec<Vec<i64>> = vec![Vec::new(); 14];
        for d in draws {
            let mut has = [false; 14];
            for &n in &d.numbers {
                for (i, &e) in fac[n as usize - 1].iter().enumerate() {
                    if e > 0 {
                        total[i] += e as f64;
                        has[i] = true;
                    }
                }
            }
            for i in 0..14 {
                if has[i] {
                    present[i].push(d.round);
                }
            }
        }
        for d in tail(draws, recent_window) {
            for &n in &d.numbers {
                for (i, &e) in fac[n as usize - 1].iter().enumerate() {
                    if e > 0 {
                        recent[i] += e as f64;
                    }
                }
            }
        }
        let mut gap = [0.0; 14];
        for i in 0..14 {
            let r = &present[i];
            if r.len() > 1 {
                let avg = (r[r.len() - 1] - r[0]) as f64 / (r.len() - 1) as f64;
                gap[i] = (latest - r[r.len() - 1]) as f64 / (avg + 1e-9);
            }
        }
        let (zt, zr, zg) = (
            z_over_primes(&total),
            z_over_primes(&recent),
            z_over_primes(&gap),
        );
        let mut fw = [0.0; 14];
        for i in 0..14 {
            fw[i] =
                0.30 * zt[i] + 0.35 * zr[i] + 0.25 * zg[i] + 0.10 / (PRIME_BASIS[i] as f64).sqrt();
        }
        let mut raw = [0.0; N];
        for n in 1..=45u8 {
            if n == 1 {
                raw[0] = -0.15;
                continue;
            }
            let e = &fac[n as usize - 1];
            let om = omega(n);
            let comp: f64 = (0..14)
                .filter(|&i| e[i] > 0)
                .map(|i| e[i].min(2) as f64 * fw[i])
                .sum::<f64>()
                / (om.max(1) as f64).sqrt();
            let structure = 0.06 * squarefree(n) as f64 + if om == 2 { 0.04 } else { 0.0 };
            let large_prime = if is_prime(n) && n > 31 { 0.04 } else { 0.0 };
            raw[n as usize - 1] = comp + structure + large_prime;
        }
        z45(&raw)
    }
);

strategy!(
    MarkovTransition,
    "markov_transition",
    "직전 회차 번호 m → 다음 회차 번호 n 전이확률 P(n|m) (Laplace 평활)",
    |s, draws| {
        let alpha = 1.0;
        let mut trans = vec![[0.0f64; 46]; 46];
        let mut occ = [0.0f64; 46];
        for w in draws.windows(2) {
            for &m in &w[0].numbers {
                occ[m as usize] += 1.0;
                for &n in &w[1].numbers {
                    trans[m as usize][n as usize] += 1.0;
                }
            }
        }
        let base = 6.0 / 45.0;
        let last = draws.last().unwrap().numbers;
        let mut sc = [0.0; N];
        for n in 1..=45usize {
            let lifts: f64 = last
                .iter()
                .map(|&m| {
                    ((trans[m as usize][n] + alpha * base) / (occ[m as usize] + alpha)) / base
                })
                .sum();
            sc[n - 1] = lifts / 6.0;
        }
        z45(&sc)
    }
);

strategy!(
    MultiScaleFrequency,
    "multi_scale_freq",
    "10/25/50/100회 다중 윈도우 Dirichlet 평활 빈도 평균",
    |s, draws| {
        let windows = [10usize, 25, 50, 100];
        let prior = 5.0;
        let mut acc = [0.0; N];
        for &w in &windows {
            let recent = tail(draws, w);
            let c = counts(recent);
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = (c[i] + prior * 6.0 / 45.0) / (recent.len() as f64 + prior);
            }
            let z = z45(&v);
            for i in 0..N {
                acc[i] += z[i] / windows.len() as f64;
            }
        }
        z45(&acc)
    }
);

strategy!(
    LastDigit,
    "last_digit",
    "끝수(0~9) 최근 50회 출현 비율 대비 기대치 lift를 같은 끝수 번호에 배분",
    |s, draws| {
        let recent = tail(draws, 50);
        let mut c = [0.0f64; 10];
        for d in recent {
            for &n in &d.numbers {
                c[(n % 10) as usize] += 1.0;
            }
        }
        let mut size = [0.0f64; 10];
        for n in 1..=45u8 {
            size[(n % 10) as usize] += 1.0;
        }
        let total = 6.0 * recent.len() as f64;
        let mut sc = [0.0; N];
        for n in 1..=45u8 {
            let k = (n % 10) as usize;
            sc[n as usize - 1] = (c[k] + 1.0) / (total * size[k] / 45.0 + 1.0);
        }
        z45(&sc)
    }
);

strategy!(
    ZoneBalance,
    "zone_balance",
    "번호대(1-9/10대/20대/30대/40대) 최근 30회 과소출현 구간 평균회귀 보정",
    |s, draws| {
        let recent = tail(draws, 30);
        let mut c = [0.0f64; 5];
        for d in recent {
            for &n in &d.numbers {
                c[zone_of(n)] += 1.0;
            }
        }
        let total = 6.0 * recent.len() as f64;
        let mut sc = [0.0; N];
        for n in 1..=45u8 {
            let zi = zone_of(n);
            let (lo, hi) = ZONES[zi];
            let expected = total * (hi - lo + 1) as f64 / 45.0;
            sc[n as usize - 1] = (expected - c[zi]) / (expected + 1.0).sqrt();
        }
        z45(&sc)
    }
);

strategy!(
    BonusCarry,
    "bonus_carry",
    "최근 보너스 번호의 본번호 전환 신호 (반감기 5회 감쇠)",
    |s, draws| {
        let mut sc = [0.0; N];
        for (age, d) in tail(draws, 20).iter().rev().enumerate() {
            sc[d.bonus as usize - 1] += 0.5f64.powf(age as f64 / 5.0);
        }
        z45(&sc)
    }
);

pub fn default_strategies() -> Vec<Box<dyn Strategy>> {
    vec![
        Box::new(LongFrequency),
        Box::new(RecentDecay),
        Box::new(Gap),
        Box::new(HotCold),
        Box::new(Momentum),
        Box::new(Bayes),
        Box::new(PairAffinity),
        Box::new(PrimeFactor),
        Box::new(AntiCrowd),
        Box::new(MarkovTransition),
        Box::new(MultiScaleFrequency),
        Box::new(LastDigit),
        Box::new(ZoneBalance),
        Box::new(BonusCarry),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factor_tables() {
        assert_eq!(omega(12), 3); // 2*2*3
        assert_eq!(squarefree(12), 0);
        assert_eq!(squarefree(30), 1);
        assert_eq!(omega(1), 0);
        assert_eq!(ac_value(&[1, 2, 3, 4, 5, 6]), 0);
        assert_eq!(ac_value(&[1, 2, 4, 8, 16, 32]), 10);
        assert_eq!(zone_of(45), 4);
    }
}
