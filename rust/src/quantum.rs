//! 양자 계산 방식으로 번호 조합 고르기 (고전 컴퓨터에서 정확히 시뮬레이션).
//!
//! 번호 선택을 45개 이진 변수 x_i (번호 i+1 선택 여부)의 QUBO 로 쓴다.
//!   S(x) = Σ_i h_i x_i + γ Σ_{i<j} J_ij x_i x_j,   제약 Σ x_i = 6,   에너지 E = −S
//!   h_i : 14개 전략 균등 가중 앙상블 점수의 z-score (과거 데이터만 사용)
//!   J_ij: 번호쌍 동시출현 lift ln((pair+1)/(기대+1)) 의 z-score,  γ = 0.25
//!
//! 풀이 방법 (모두 같은 QUBO 를 푼다)
//!   1. exact        : C(45,6)=8,145,060 조합 전수 계산 → 참 바닥상태(검증 기준)
//!   2. sqa          : 경로적분 몬테카를로 양자 어닐링 (Suzuki–Trotter, 횡자기장 Γ 감소)
//!   3. qaoa         : 상위 14개 번호 부분문제, Dicke 상태 |D(14,6)⟩ + 완전그래프 XY 믹서 (해밍 무게 보존), statevector 2^14,
//!                     INTERP 층별 초기화 + CVaR(α=0.5) 목적함수
//!   4. grover_min   : Dürr–Høyer 최소값 탐색 (BBHT 무작위 반복 Grover), 후보 2^13 개, statevector
//!
//! 중요: 양자 알고리즘은 "주어진 목적함수의 최적해를 찾는 방법"이다. 목적함수가 과거 통계에서 오므로
//! 미래 추첨에 대한 정보는 고전 방법과 똑같이 없다. `walk_forward_check` 가 이를 직접 측정한다.

use crate::data::Draw;
use crate::engine::Combo;
use crate::stats::{hits_significance, mean, z45, N};
use crate::strategies::{default_strategies, pair_matrix};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::PI;

pub const GAMMA_PAIR: f64 = 0.25;

#[derive(Clone)]
pub struct Qubo {
    pub h: [f64; N],
    /// 대칭, 대각 0, γ 포함
    pub j: Vec<[f64; N]>,
}

impl Qubo {
    pub fn score(&self, c: &[usize]) -> f64 {
        let mut s = 0.0;
        for (a, &i) in c.iter().enumerate() {
            s += self.h[i];
            for &k in &c[a + 1..] {
                s += self.j[i][k];
            }
        }
        s
    }
}

pub fn qubo_from_draws(draws: &[Draw]) -> Qubo {
    let outs: Vec<[f64; N]> = default_strategies()
        .iter()
        .map(|s| s.score(draws))
        .collect();
    let mut avg = [0.0; N];
    for o in &outs {
        for i in 0..N {
            avg[i] += o[i] / outs.len() as f64;
        }
    }
    let h = z45(&avg);
    let pm = pair_matrix(draws);
    let expected = (draws.len() as f64 * (6.0 / 45.0) * (5.0 / 44.0)).max(1e-9);
    let mut lifts = Vec::with_capacity(990);
    for a in 1..=45 {
        for b in a + 1..=45 {
            lifts.push(((pm[a][b] + 1.0) / (expected + 1.0)).ln());
        }
    }
    let (m, sd) = (mean(&lifts), crate::stats::std(&lifts).max(1e-12));
    let mut j = vec![[0.0; N]; N];
    let mut t = 0;
    for a in 0..N {
        for b in a + 1..N {
            let v = GAMMA_PAIR * (lifts[t] - m) / sd;
            j[a][b] = v;
            j[b][a] = v;
            t += 1;
        }
    }
    Qubo { h, j }
}

fn to_combo(c: &[usize]) -> Combo {
    let mut out = [0u8; 6];
    for (k, &i) in c.iter().enumerate() {
        out[k] = (i + 1) as u8;
    }
    out.sort_unstable();
    out
}

#[derive(Debug, Clone, Serialize)]
pub struct Scored {
    pub numbers: Combo,
    pub score: f64,
}

// ---------------------------------------------------------------------------
// 1. 전수 계산 (검증 기준)
// ---------------------------------------------------------------------------

/// 점수 상위 k 개 조합 (8,145,060 개 전수, rayon 병렬).
pub fn exact_top_k(q: &Qubo, k: usize) -> Vec<Scored> {
    let mut all: Vec<(f64, [usize; 6])> = (0..N - 5)
        .into_par_iter()
        .flat_map_iter(|a| {
            let mut best: Vec<(f64, [usize; 6])> = Vec::with_capacity(k + 1);
            let mut floor = f64::NEG_INFINITY;
            for b in a + 1..N {
                let s2 = q.h[a] + q.h[b] + q.j[a][b];
                for c in b + 1..N {
                    let s3 = s2 + q.h[c] + q.j[a][c] + q.j[b][c];
                    for d in c + 1..N {
                        let s4 = s3 + q.h[d] + q.j[a][d] + q.j[b][d] + q.j[c][d];
                        for e in d + 1..N {
                            let s5 = s4 + q.h[e] + q.j[a][e] + q.j[b][e] + q.j[c][e] + q.j[d][e];
                            for f in e + 1..N {
                                let s = s5
                                    + q.h[f]
                                    + q.j[a][f]
                                    + q.j[b][f]
                                    + q.j[c][f]
                                    + q.j[d][f]
                                    + q.j[e][f];
                                if s > floor || best.len() < k {
                                    best.push((s, [a, b, c, d, e, f]));
                                    if best.len() > 2 * k {
                                        best.sort_by(|x, y| y.0.total_cmp(&x.0));
                                        best.truncate(k);
                                        floor = best[k - 1].0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            best
        })
        .collect();
    all.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    all.truncate(k);
    all.into_iter()
        .map(|(s, c)| Scored {
            numbers: to_combo(&c),
            score: s,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 2. 시뮬레이티드 양자 어닐링 (Path-Integral Monte Carlo)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct SqaResult {
    pub reads: usize,
    pub trotter_slices: usize,
    pub sweeps: usize,
    pub temperature: f64,
    pub gamma_start: f64,
    pub gamma_end: f64,
    pub best: Scored,
    /// 읽기(read) 중 전수 계산 바닥상태를 찾은 비율
    pub ground_state_rate: f64,
    pub top_states: Vec<(Combo, usize)>,
}

/// 해밍 무게 6 을 벌점 λ(Σx−6)² 로 넣은 횡자기장 이징 모델을 P 개 Trotter 복제본으로 시뮬레이션.
fn sqa_read(
    q: &Qubo,
    p: usize,
    sweeps: usize,
    t: f64,
    g0: f64,
    g1: f64,
    lambda: f64,
    seed: u64,
) -> Option<Vec<usize>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    // x[k][i] ∈ {0,1}
    let mut x: Vec<[bool; N]> = (0..p)
        .map(|_| {
            let mut s = [false; N];
            for i in rand::seq::index::sample(&mut rng, N, 6) {
                s[i] = true;
            }
            s
        })
        .collect();
    // 국소장 f[k][i] = h_i + Σ_j J_ij x_j, 선택 수 n[k]
    let mut f: Vec<[f64; N]> = x
        .iter()
        .map(|s| {
            let mut v = q.h;
            for i in 0..N {
                for jx in 0..N {
                    if s[jx] {
                        v[i] += q.j[i][jx];
                    }
                }
            }
            v
        })
        .collect();
    let mut n: Vec<i32> = x
        .iter()
        .map(|s| s.iter().filter(|&&b| b).count() as i32)
        .collect();
    let pt = p as f64 * t;
    for sweep in 0..sweeps {
        let frac = sweep as f64 / (sweeps - 1).max(1) as f64;
        let gamma = g0 * (g1 / g0).powf(frac); // 지수 감소 스케줄
                                               // 복제본 간 강자성 결합 (σ = 1−2x): J⊥ = −(PT/2) ln tanh(Γ/(PT)) > 0
        let jperp = -0.5 * pt * (gamma / pt).tanh().ln();
        for k in 0..p {
            let (kp, kn) = ((k + p - 1) % p, (k + 1) % p);
            for _ in 0..N {
                let i = rng.gen_range(0..N);
                let on = x[k][i];
                let dn = if on { -1 } else { 1 };
                let d_cl = -(dn as f64) * f[k][i]; // E=−S
                let d_pen = lambda * (((n[k] + dn - 6).pow(2) - (n[k] - 6).pow(2)) as f64);
                let sig = if on { -1.0 } else { 1.0 }; // 현재 σ=1−2x
                let neigh =
                    (if x[kp][i] { -1.0 } else { 1.0 }) + (if x[kn][i] { -1.0 } else { 1.0 });
                // 슬라이스당 고전 에너지는 1/P, 복제본 결합 에너지 −J⊥ σ_k σ_{k±1}
                let delta = (d_cl + d_pen) / p as f64 + 2.0 * jperp * sig * neigh / pt * t;
                if delta <= 0.0 || rng.gen::<f64>() < (-delta / t).exp() {
                    x[k][i] = !on;
                    n[k] += dn;
                    for jx in 0..N {
                        f[k][jx] += dn as f64 * q.j[jx][i];
                    }
                }
            }
            // 제약을 지키는 교환 이동(고전 에너지 부분만, 낮은 온도 탐색 보조)
            if n[k] == 6 {
                let ones: Vec<usize> = (0..N).filter(|&i| x[k][i]).collect();
                let zeros: Vec<usize> = (0..N).filter(|&i| !x[k][i]).collect();
                let (a, b) = (
                    ones[rng.gen_range(0..6)],
                    zeros[rng.gen_range(0..zeros.len())],
                );
                let d_cl = f[k][a] - (f[k][b] - q.j[b][a]);
                let sa = |v: bool| if v { -1.0 } else { 1.0 };
                let qa = 2.0 * jperp * (-1.0) * (sa(x[kp][a]) + sa(x[kn][a])) / p as f64;
                let qb = 2.0 * jperp * (1.0) * (sa(x[kp][b]) + sa(x[kn][b])) / p as f64;
                let delta = d_cl / p as f64 + qa + qb;
                if delta <= 0.0 || rng.gen::<f64>() < (-delta / t).exp() {
                    x[k][a] = false;
                    x[k][b] = true;
                    for jx in 0..N {
                        f[k][jx] += q.j[jx][b] - q.j[jx][a];
                    }
                }
            }
        }
    }
    // 실현 가능한(6개) 슬라이스 중 점수 최고
    x.iter()
        .filter(|s| s.iter().filter(|&&b| b).count() == 6)
        .map(|s| (0..N).filter(|&i| s[i]).collect::<Vec<_>>())
        .max_by(|a, b| q.score(a).total_cmp(&q.score(b)))
}

pub fn sqa(q: &Qubo, reads: usize, ground: &Combo, seed: u64) -> SqaResult {
    let (p, sweeps, t, g0, g1, lambda) = (24, 600, 0.04, 3.0, 1e-3, 3.0);
    let res: Vec<Vec<usize>> = (0..reads)
        .into_par_iter()
        .filter_map(|r| {
            sqa_read(
                q,
                p,
                sweeps,
                t,
                g0,
                g1,
                lambda,
                seed.wrapping_add(r as u64 * 7919),
            )
        })
        .collect();
    let mut counts: std::collections::BTreeMap<Combo, usize> = Default::default();
    for c in &res {
        *counts.entry(to_combo(c)).or_default() += 1;
    }
    let mut top: Vec<(Combo, usize)> = counts.into_iter().collect();
    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let best = res
        .iter()
        .max_by(|a, b| q.score(a).total_cmp(&q.score(b)))
        .expect("최소 1개 read");
    SqaResult {
        reads,
        trotter_slices: p,
        sweeps,
        temperature: t,
        gamma_start: g0,
        gamma_end: g1,
        best: Scored {
            numbers: to_combo(best),
            score: q.score(best),
        },
        ground_state_rate: res.iter().filter(|c| &to_combo(c) == ground).count() as f64
            / reads as f64,
        top_states: top.into_iter().take(5).collect(),
    }
}

// ---------------------------------------------------------------------------
// statevector 도우미
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    fn mul(self, o: C) -> C {
        C {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    fn phase(t: f64) -> C {
        C {
            re: t.cos(),
            im: t.sin(),
        }
    }
}

fn sample_index(probs: &[f64], rng: &mut ChaCha8Rng) -> usize {
    let mut u = rng.gen::<f64>() * probs.iter().sum::<f64>();
    for (i, p) in probs.iter().enumerate() {
        if u < *p {
            return i;
        }
        u -= p;
    }
    probs.len() - 1
}

// ---------------------------------------------------------------------------
// 3. QAOA (해밍 무게 보존: Dicke 초기상태 + 완전그래프 XY 믹서)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct QaoaResult {
    pub qubits: usize,
    pub layers: usize,
    pub subset: Vec<u8>,
    pub feasible_states: usize,
    pub gammas: Vec<f64>,
    pub betas: Vec<f64>,
    pub expected_score: f64,
    pub subset_optimum: f64,
    pub subset_worst: f64,
    /// (⟨S⟩ − S_min) / (S_max − S_min)
    pub approximation_ratio: f64,
    pub p_ground: f64,
    pub p_ground_random: f64,
    pub most_probable: Scored,
    pub shots: usize,
    pub shot_top: Vec<(Combo, usize)>,
}

struct QaoaProblem {
    m: usize,
    feasible: Vec<usize>, // 해밍 무게 6 인 기저상태 인덱스
    /// 간선 (a,b) 마다 해밍 무게 6 상태 중 비트 a=1,b=0 인 상태 s 와 a,b 를 교환한 상태 t 의 쌍
    swaps: Vec<Vec<(usize, usize)>>,
    cost: Vec<f64>, // 기저상태별 정규화 점수 (S−min)/(max−min), 가능한 상태만 의미 있음
}

impl QaoaProblem {
    fn run(&self, gammas: &[f64], betas: &[f64]) -> Vec<C> {
        let dim = 1usize << self.m;
        let amp = 1.0 / (self.feasible.len() as f64).sqrt();
        let mut psi = vec![C::default(); dim];
        for &s in &self.feasible {
            psi[s] = C { re: amp, im: 0.0 };
        }
        for (g, b) in gammas.iter().zip(betas) {
            for &s in &self.feasible {
                psi[s] = psi[s].mul(C::phase(*g * self.cost[s])); // e^{iγS} = e^{−iγE}
            }
            // 완전그래프 XY 믹서 (Dicke 상태가 고유상태): 모든 쌍 (a,b) 에 exp(−iβ(XX+YY)/2) 를 차례로 적용
            let (cb, sb) = (b.cos(), b.sin());
            for edge in &self.swaps {
                for &(s, t) in edge {
                    let (x, y) = (psi[s], psi[t]);
                    psi[s] = C {
                        re: cb * x.re + sb * y.im,
                        im: cb * x.im - sb * y.re,
                    };
                    psi[t] = C {
                        re: cb * y.re + sb * x.im,
                        im: cb * y.im - sb * x.re,
                    };
                }
            }
        }
        psi
    }
}

/// Nelder–Mead 최대화.
fn nelder_mead_max(
    f: &dyn Fn(&[f64]) -> f64,
    x0: &[f64],
    step: f64,
    iters: usize,
) -> (Vec<f64>, f64) {
    let n = x0.len();
    let mut pts: Vec<Vec<f64>> = vec![x0.to_vec()];
    for i in 0..n {
        let mut p = x0.to_vec();
        p[i] += step;
        pts.push(p);
    }
    let mut vals: Vec<f64> = pts.iter().map(|p| -f(p)).collect();
    for _ in 0..iters {
        let mut idx: Vec<usize> = (0..=n).collect();
        idx.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
        pts = idx.iter().map(|&i| pts[i].clone()).collect();
        vals = idx.iter().map(|&i| vals[i]).collect();
        let cen: Vec<f64> = (0..n)
            .map(|d| pts[..n].iter().map(|p| p[d]).sum::<f64>() / n as f64)
            .collect();
        let lerp =
            |t: f64| -> Vec<f64> { (0..n).map(|d| cen[d] + t * (pts[n][d] - cen[d])).collect() };
        let xr = lerp(-1.0);
        let fr = -f(&xr);
        if fr < vals[0] {
            let xe = lerp(-2.0);
            let fe = -f(&xe);
            if fe < fr {
                pts[n] = xe;
                vals[n] = fe;
            } else {
                pts[n] = xr;
                vals[n] = fr;
            }
        } else if fr < vals[n - 1] {
            pts[n] = xr;
            vals[n] = fr;
        } else {
            let xc = lerp(0.5);
            let fc = -f(&xc);
            if fc < vals[n] {
                pts[n] = xc;
                vals[n] = fc;
            } else {
                for i in 1..=n {
                    pts[i] = (0..n)
                        .map(|d| pts[0][d] + 0.5 * (pts[i][d] - pts[0][d]))
                        .collect();
                    vals[i] = -f(&pts[i]);
                }
            }
        }
    }
    let b = (0..=n)
        .min_by(|&a, &b| vals[a].total_cmp(&vals[b]))
        .unwrap();
    (pts[b].clone(), -vals[b])
}

/// INTERP 초기화 (Zhou et al. 2020): p 층 최적 각도로 p+1 층 초기값을 선형 보간.
fn interp(v: &[f64]) -> Vec<f64> {
    let p = v.len();
    (0..=p)
        .map(|i| {
            let a = if i == 0 { 0.0 } else { v[i - 1] };
            let b = if i == p { 0.0 } else { v[i] };
            (i as f64 / p as f64) * a + ((p - i) as f64 / p as f64) * b
        })
        .collect()
}

pub const CVAR_ALPHA: f64 = 0.5;

pub fn qaoa(
    q: &Qubo,
    subset: &[usize],
    layers: usize,
    restarts: usize,
    shots: usize,
    seed: u64,
) -> QaoaResult {
    let m = subset.len();
    let dim = 1usize << m;
    let feasible: Vec<usize> = (0..dim).filter(|s| s.count_ones() == 6).collect();
    let mut raw = vec![0.0; dim];
    for &s in &feasible {
        let c: Vec<usize> = (0..m)
            .filter(|b| s >> b & 1 == 1)
            .map(|b| subset[b])
            .collect();
        raw[s] = q.score(&c);
    }
    let smax = feasible
        .iter()
        .map(|&s| raw[s])
        .fold(f64::NEG_INFINITY, f64::max);
    let smin = feasible
        .iter()
        .map(|&s| raw[s])
        .fold(f64::INFINITY, f64::min);
    let range = (smax - smin).max(1e-12);
    // 비용을 [0,1] 로 정규화 → γ 의 의미 있는 범위가 문제와 무관해짐
    let cost: Vec<f64> = raw.iter().map(|v| (v - smin) / range).collect();
    let mut order = feasible.clone();
    order.sort_by(|&a, &b| cost[b].total_cmp(&cost[a]));
    let mut swaps = Vec::new();
    for a in 0..m {
        for b in a + 1..m {
            let (ma, mb) = (1usize << a, 1usize << b);
            swaps.push(
                feasible
                    .iter()
                    .filter(|&&s| s & ma != 0 && s & mb == 0)
                    .map(|&s| (s, s ^ ma ^ mb))
                    .collect(),
            );
        }
    }
    let prob = QaoaProblem {
        m,
        feasible,
        swaps,
        cost,
    };
    // CVaR_α: 측정 분포의 상위 α 꼬리 평균 (Barkoutsos et al. 2020) → 최적해 근처로 확률 집중
    let cvar = |p: &[f64]| -> f64 {
        let l = p.len() / 2;
        let psi = prob.run(&p[..l], &p[l..]);
        let (mut acc, mut tot) = (0.0, 0.0);
        for &s in &order {
            let w = psi[s].norm2().min(CVAR_ALPHA - acc);
            tot += w * prob.cost[s];
            acc += w;
            if acc >= CVAR_ALPHA - 1e-15 {
                break;
            }
        }
        tot / CVAR_ALPHA
    };
    // p=1: 격자 탐색 → Nelder–Mead
    let grid: Vec<Vec<f64>> = (1..=32)
        .flat_map(|i| (1..=16).map(move |k| vec![i as f64 * 4.0 * PI / 32.0, k as f64 * PI / 16.0]))
        .collect();
    let g0 = grid
        .par_iter()
        .map(|x| (x.clone(), cvar(x)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let mut best = nelder_mead_max(&cvar, &g0.0, 0.2, 200);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for l in 2..=layers {
        let base: Vec<f64> = [interp(&best.0[..l - 1]), interp(&best.0[l - 1..])].concat();
        let starts: Vec<Vec<f64>> = (0..restarts)
            .map(|r| {
                base.iter()
                    .map(|v| {
                        if r == 0 {
                            *v
                        } else {
                            v + 0.15 * (rng.gen::<f64>() - 0.5)
                        }
                    })
                    .collect()
            })
            .collect();
        best = starts
            .par_iter()
            .map(|x0| nelder_mead_max(&cvar, x0, 0.1, 150 * l))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
    }
    let psi = prob.run(&best.0[..layers], &best.0[layers..]);
    let probs: Vec<f64> = (0..dim).map(|s| psi[s].norm2()).collect();
    let exp_norm: f64 = prob.feasible.iter().map(|&s| probs[s] * prob.cost[s]).sum();
    let ground = order[0];
    let mp = prob
        .feasible
        .iter()
        .copied()
        .max_by(|&a, &b| probs[a].total_cmp(&probs[b]))
        .unwrap();
    let decode = |s: usize| -> Vec<usize> {
        (0..m)
            .filter(|b| s >> b & 1 == 1)
            .map(|b| subset[b])
            .collect()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xABCD);
    let mut counts: std::collections::BTreeMap<Combo, usize> = Default::default();
    for _ in 0..shots {
        *counts
            .entry(to_combo(&decode(sample_index(&probs, &mut rng))))
            .or_default() += 1;
    }
    let mut shot_top: Vec<(Combo, usize)> = counts.into_iter().collect();
    shot_top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    shot_top.truncate(5);
    let mut sub: Vec<u8> = subset.iter().map(|&i| (i + 1) as u8).collect();
    sub.sort_unstable();
    QaoaResult {
        qubits: m,
        layers,
        subset: sub,
        feasible_states: prob.feasible.len(),
        gammas: best.0[..layers].to_vec(),
        betas: best.0[layers..].to_vec(),
        expected_score: smin + range * exp_norm,
        subset_optimum: smax,
        subset_worst: smin,
        approximation_ratio: exp_norm,
        p_ground: probs[ground],
        p_ground_random: 1.0 / prob.feasible.len() as f64,
        most_probable: Scored {
            numbers: to_combo(&decode(mp)),
            score: raw[mp],
        },
        shots,
        shot_top,
    }
}

// ---------------------------------------------------------------------------
// 4. Grover 기반 최소값 탐색 (Dürr–Høyer)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct GroverResult {
    pub qubits: usize,
    pub database_size: usize,
    pub found: Scored,
    pub found_rank_in_database: usize,
    pub oracle_queries: usize,
    pub classical_queries_needed: usize,
    pub threshold_updates: usize,
    /// 반복마다 (임계 점수, 표시된 항목 수, Grover 반복 수, 측정 성공 확률)
    pub trace: Vec<(f64, usize, usize, f64)>,
}

/// database: 탐색 대상 조합들(길이 2^n). 점수 최대 항목을 찾는다.
pub fn grover_maximum(q: &Qubo, database: &[Combo], seed: u64) -> GroverResult {
    let nq = (database.len() as f64).log2().floor() as usize;
    let dim = 1usize << nq;
    let db = &database[..dim];
    let scores: Vec<f64> = db
        .iter()
        .map(|c| q.score(&c.iter().map(|&n| n as usize - 1).collect::<Vec<_>>()))
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut y = rng.gen_range(0..dim);
    let mut queries = 0usize;
    let mut updates = 0usize;
    let mut trace = Vec::new();
    let budget = (22.5 * (dim as f64).sqrt() + 1.4 * (dim as f64).log2().powi(2)) as usize; // Dürr–Høyer 상수
    while queries < budget {
        let thr = scores[y];
        let marked: Vec<bool> = scores.iter().map(|&s| s > thr).collect();
        let n_marked = marked.iter().filter(|&&b| b).count();
        // BBHT: 표시 항목 수를 모른다고 가정, λ=6/5 로 반복 수 상한을 늘려가며 무작위 선택
        let mut mcap = 1.0f64;
        let mut improved = false;
        while queries < budget {
            let k = rng.gen_range(0..(mcap.ceil() as usize).max(1));
            // statevector: 균등 중첩 → (오라클 · 확산)^k
            let mut psi = vec![1.0 / (dim as f64).sqrt(); dim];
            for _ in 0..k {
                for (a, &mk) in psi.iter_mut().zip(&marked) {
                    if mk {
                        *a = -*a;
                    }
                }
                let avg = psi.iter().sum::<f64>() / dim as f64;
                for a in psi.iter_mut() {
                    *a = 2.0 * avg - *a;
                }
            }
            queries += k + 1; // Grover 반복 k 회 + 측정 결과 확인 1회
            let probs: Vec<f64> = psi.iter().map(|a| a * a).collect();
            let p_succ: f64 = probs
                .iter()
                .zip(&marked)
                .filter(|(_, &m)| m)
                .map(|(p, _)| p)
                .sum();
            let meas = sample_index(&probs, &mut rng);
            trace.push((thr, n_marked, k, p_succ));
            if scores[meas] > thr {
                y = meas;
                updates += 1;
                improved = true;
                break;
            }
            mcap = (mcap * 1.2).min((dim as f64).sqrt());
        }
        if !improved {
            break;
        }
    }
    let rank = scores.iter().filter(|&&s| s > scores[y]).count() + 1;
    GroverResult {
        qubits: nq,
        database_size: dim,
        found: Scored {
            numbers: db[y],
            score: scores[y],
        },
        found_rank_in_database: rank,
        oracle_queries: queries,
        classical_queries_needed: dim,
        threshold_updates: updates,
        trace,
    }
}

// ---------------------------------------------------------------------------
// 5. 정직한 검증: walk-forward 로 "양자 최적해" 의 실제 적중 수
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct WalkForward {
    pub folds: usize,
    pub rounds: (i64, i64),
    pub qubo_ground_mean_hits: f64,
    pub qubo_ground_p_one_sided: f64,
    pub qubo_ground_p_two_sided: f64,
    pub field_only_mean_hits: f64,
    pub random_expected_hits: f64,
    pub hit_distribution: [usize; 7],
    pub per_round: Vec<(i64, Combo, Combo, usize)>,
}

pub fn walk_forward_check(draws: &[Draw], folds: usize) -> WalkForward {
    let start = draws.len() - folds;
    let rows: Vec<(i64, Combo, Combo, usize, usize)> = (start..draws.len())
        .into_par_iter()
        .map(|t| {
            let q = qubo_from_draws(&draws[..t]);
            let ground = exact_top_k(&q, 1)[0].numbers;
            let actual = draws[t].numbers;
            let hits = ground.iter().filter(|n| actual.contains(n)).count();
            let top_h = crate::optimizer::top6(&q.h);
            let hf = top_h
                .iter()
                .filter(|&&i| actual.contains(&((i + 1) as u8)))
                .count();
            (draws[t].round, ground, actual, hits, hf)
        })
        .collect();
    let hits: Vec<f64> = rows.iter().map(|r| r.3 as f64).collect();
    let sig = hits_significance(&hits);
    let mut dist = [0usize; 7];
    rows.iter().for_each(|r| dist[r.3] += 1);
    WalkForward {
        folds,
        rounds: (rows[0].0, rows[rows.len() - 1].0),
        qubo_ground_mean_hits: mean(&hits),
        qubo_ground_p_one_sided: sig.p_value,
        qubo_ground_p_two_sided: sig.p_two_sided,
        field_only_mean_hits: mean(&rows.iter().map(|r| r.4 as f64).collect::<Vec<_>>()),
        random_expected_hits: crate::stats::EXPECTED_HITS,
        hit_distribution: dist,
        per_round: rows.into_iter().map(|r| (r.0, r.1, r.2, r.3)).collect(),
    }
}

// ---------------------------------------------------------------------------
// 전체 실행
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct QuantumReport {
    pub target_round: i64,
    pub data_rounds: (i64, i64),
    pub qubo: serde_json::Value,
    pub exact_top: Vec<Scored>,
    pub sqa: SqaResult,
    pub qaoa: QaoaResult,
    pub grover: GroverResult,
    pub final_sets: Vec<Scored>,
    pub agreement: serde_json::Value,
    pub walk_forward: Option<WalkForward>,
    pub timings_ms: serde_json::Map<String, serde_json::Value>,
    pub disclaimer: &'static str,
}

pub struct QuantumOpts {
    pub seed: u64,
    pub sqa_reads: usize,
    pub qaoa_qubits: usize,
    pub qaoa_layers: usize,
    pub grover_qubits: usize,
    pub n_sets: usize,
    pub max_overlap: usize,
    pub walk_forward_folds: usize,
}

pub fn run_quantum(
    draws: &[Draw],
    target: i64,
    o: &QuantumOpts,
    progress: &dyn Fn(&str),
) -> QuantumReport {
    let mut tm = serde_json::Map::new();
    let mut t0 = std::time::Instant::now();
    let mut lap = |k: &str, t0: &mut std::time::Instant| {
        tm.insert(k.into(), (t0.elapsed().as_secs_f64() * 1000.0).into());
        *t0 = std::time::Instant::now();
    };
    progress("QUBO 구성 (h: 14전략 균등 앙상블, J: 번호쌍 lift)");
    let q = qubo_from_draws(draws);
    progress("전수 계산 8,145,060 조합 (검증 기준)");
    let exact = exact_top_k(&q, 2000);
    let ground = exact[0].numbers;
    lap("exact", &mut t0);

    progress(&format!(
        "양자 어닐링 시뮬레이션 (PIMC, {} reads)",
        o.sqa_reads
    ));
    let sqa_r = sqa(&q, o.sqa_reads, &ground, o.seed);
    lap("sqa", &mut t0);

    // QAOA 부분문제: 상위 바닥상태들에 자주 나오는 번호 + field 상위로 m 개
    progress(&format!(
        "QAOA statevector ({} 큐비트, p={})",
        o.qaoa_qubits, o.qaoa_layers
    ));
    let mut freq = [0.0f64; N];
    for s in exact.iter().take(200) {
        for &n in &s.numbers {
            freq[n as usize - 1] += 1.0;
        }
    }
    let mut order: Vec<usize> = (0..N).collect();
    order.sort_by(|&a, &b| freq[b].total_cmp(&freq[a]).then(q.h[b].total_cmp(&q.h[a])));
    let subset: Vec<usize> = order[..o.qaoa_qubits].to_vec();
    let qaoa_r = qaoa(&q, &subset, o.qaoa_layers, 8, 4096, o.seed);
    lap("qaoa", &mut t0);

    // Grover 데이터베이스: 무작위로 뽑은 조합 2^n 개 (정답 위치를 모르는 비정렬 탐색)
    progress(&format!("Grover 최소값 탐색 ({} 큐비트)", o.grover_qubits));
    let mut rng = ChaCha8Rng::seed_from_u64(o.seed ^ 0x5EED);
    let mut db: Vec<Combo> = (0..(1usize << o.grover_qubits))
        .map(|_| {
            let v: Vec<usize> = rand::seq::index::sample(&mut rng, N, 6).into_vec();
            to_combo(&v)
        })
        .collect();
    // 전역 최적해를 데이터베이스의 무작위 위치에 넣어, 찾을 수 있는지 시험
    let pos = rng.gen_range(0..db.len());
    db[pos] = ground;
    let grover_r = grover_maximum(&q, &db, o.seed);
    lap("grover", &mut t0);

    // 최종 세트: 바닥상태 + 커버리지(겹침 ≤ max_overlap) 조건의 다음 최적 상태들
    let mut finals: Vec<Scored> = Vec::new();
    for s in &exact {
        if finals.len() >= o.n_sets {
            break;
        }
        if finals
            .iter()
            .all(|f| f.numbers.iter().filter(|n| s.numbers.contains(n)).count() <= o.max_overlap)
        {
            finals.push(s.clone());
        }
    }
    let agreement = serde_json::json!({
        "exact_ground_state": ground,
        "sqa_best_equals_ground": sqa_r.best.numbers == ground,
        "sqa_ground_state_rate": sqa_r.ground_state_rate,
        "qaoa_most_probable_equals_ground": qaoa_r.most_probable.numbers == ground,
        "qaoa_subset_contains_ground": ground.iter().all(|n| qaoa_r.subset.contains(n)),
        "grover_found_equals_ground": grover_r.found.numbers == ground,
    });

    let wf = if o.walk_forward_folds > 0 {
        progress(&format!(
            "walk-forward 검증 {}회 (회차마다 전수 계산)",
            o.walk_forward_folds
        ));
        let w = walk_forward_check(draws, o.walk_forward_folds);
        lap("walk_forward", &mut t0);
        Some(w)
    } else {
        None
    };
    let mut idx: Vec<usize> = (0..N).collect();
    idx.sort_by(|&a, &b| q.h[b].total_cmp(&q.h[a]));
    let h_top10: Vec<serde_json::Value> = idx[..10]
        .iter()
        .map(|&i| serde_json::json!([i + 1, (q.h[i] * 1e4).round() / 1e4]))
        .collect();
    QuantumReport {
        target_round: target,
        data_rounds: (draws[0].round, draws.last().unwrap().round),
        qubo: serde_json::json!({"variables": N, "constraint": "Σx=6", "gamma_pair": GAMMA_PAIR,
            "search_space": 8_145_060u64, "h_top10": h_top10}),
        exact_top: exact.into_iter().take(10).collect(),
        sqa: sqa_r,
        qaoa: qaoa_r,
        grover: grover_r,
        final_sets: finals,
        agreement,
        walk_forward: wf,
        timings_ms: tm,
        disclaimer: "양자 알고리즘은 같은 목적함수(과거 통계)의 최적해를 찾는 방법일 뿐이며, 공정추첨의 1등 확률(1/8,145,060)을 바꾸지 않는다.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_qubo() -> Qubo {
        let mut h = [0.0; N];
        for (i, v) in h.iter_mut().enumerate() {
            *v = ((i * 37 % 45) as f64 / 45.0) - 0.5;
        }
        for i in [3, 9, 17, 22, 30, 41] {
            h[i] = 2.0;
        }
        let mut j = vec![[0.0; N]; N];
        for a in 0..N {
            for b in 0..N {
                if a != b {
                    j[a][b] = 0.05 * (((a * 7 + b * 7) % 11) as f64 / 11.0 - 0.5);
                }
            }
        }
        Qubo { h, j }
    }

    #[test]
    fn exact_finds_planted_ground_state() {
        let q = toy_qubo();
        let top = exact_top_k(&q, 5);
        assert_eq!(top[0].numbers, [4, 10, 18, 23, 31, 42]);
        assert!(top[0].score >= top[1].score);
    }

    #[test]
    fn sqa_and_grover_find_ground_state() {
        let q = toy_qubo();
        let g = exact_top_k(&q, 1)[0].numbers;
        let s = sqa(&q, 8, &g, 1);
        assert_eq!(s.best.numbers, g);
        let mut db: Vec<Combo> = (0..1024)
            .map(|i| {
                to_combo(&[
                    i % 45,
                    (i + 1) % 45,
                    (i + 2) % 45,
                    (i + 3) % 45,
                    (i + 5) % 45,
                    (i + 8) % 45,
                ])
            })
            .collect();
        db[777] = g;
        let r = grover_maximum(&q, &db, 3);
        assert_eq!(r.found.numbers, g);
        assert!(r.oracle_queries < 1024);
    }

    #[test]
    fn qaoa_preserves_hamming_weight_and_beats_random() {
        let q = toy_qubo();
        let subset: Vec<usize> = vec![3, 9, 17, 22, 30, 41, 0, 1, 2, 5];
        let r = qaoa(&q, &subset, 2, 2, 256, 1);
        assert_eq!(r.feasible_states, 210); // C(10,6)
        assert!(r.p_ground > r.p_ground_random);
        assert!(r.approximation_ratio > 0.5);
    }
}

#[cfg(test)]
mod exact_check {
    use super::*;

    /// 다른 방식(사전식 조합 생성기)으로 전체 조합을 세고 최댓값을 구해 비교.
    #[test]
    fn exact_matches_independent_enumeration() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let mut h = [0.0; N];
        h.iter_mut().for_each(|v| *v = rng.gen::<f64>());
        let mut j = vec![[0.0; N]; N];
        for a in 0..N {
            for b in a + 1..N {
                let v = rng.gen::<f64>() - 0.5;
                j[a][b] = v;
                j[b][a] = v;
            }
        }
        let q = Qubo { h, j };
        let mut c = [0usize, 1, 2, 3, 4, 5];
        let (mut count, mut best, mut arg) = (0u64, f64::NEG_INFINITY, c);
        loop {
            count += 1;
            let s = q.score(&c);
            if s > best {
                best = s;
                arg = c;
            }
            let mut i = 5;
            while c[i] == N - 6 + i {
                if i == 0 {
                    break;
                }
                i -= 1;
            }
            if c[i] == N - 6 + i {
                break;
            }
            c[i] += 1;
            for k in i + 1..6 {
                c[k] = c[k - 1] + 1;
            }
        }
        assert_eq!(count, 8_145_060);
        let top = exact_top_k(&q, 3);
        assert_eq!(top[0].numbers, to_combo(&arg));
        assert!((top[0].score - best).abs() < 1e-9);
    }
}
