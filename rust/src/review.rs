//! 검토 계층: 결정론적 통계 감사 + LLM 리뷰 보드(분석가 → 비평가 → 최적화 자문).

use crate::config::AppConfig;
use crate::engine::PipelineResult;
use crate::llm::{extract_json, LlmClient, SYSTEM_GUARD};
use serde::Serialize;
use serde_json::{json, Value};

/// LLM 이 제안할 수 있는 파라미터와 허용 범위 (그 외 키는 무시). (이름, 정수형?, 하한, 상한)
pub const TUNABLE: [(&str, bool, f64, f64); 6] = [
    ("backtest_window", true, 60.0, 600.0),
    ("tune_ratio", false, 0.5, 0.85),
    ("filter_coverage", false, 0.80, 0.99),
    ("explore_temperature", false, 0.0, 1.0),
    ("coverage_weight", false, 0.0, 1.0),
    ("max_overlap", true, 0.0, 4.0),
];
pub const SCORE_WEIGHT_KEYS: [&str; 4] = ["prob", "pair", "typical", "prime"];

#[derive(Debug, Clone, Serialize)]
pub struct Audit {
    pub verdict: String,
    pub risk_flags: Vec<String>,
    pub significant_strategies: Vec<String>,
    pub holdout_edge_nats: f64,
    pub holdout_edge_ci95: (f64, f64),
    pub tune_edge_nats: f64,
    pub holdout_hits_p_one_sided: f64,
    pub holdout_hits_p_two_sided: f64,
    pub ensemble_minus_equal_edge_ci95: Option<(f64, f64)>,
    pub null_calibration: Option<Value>,
    pub leakage_check: String,
}

/// LLM 없이 항상 실행되는 감사. 과적합/유의성/필터/가중치 집중도를 점검.
pub fn statistical_audit(r: &PipelineResult, cfg: &AppConfig) -> Audit {
    let opt = &r.optimization;
    let ho = opt.holdout.as_ref();
    let mut flags = Vec::new();
    let hold = ho.map(|h| h.edge_nats).unwrap_or(opt.holdout_edge_nats);
    let ci = ho.map(|h| h.edge_ci95).unwrap_or((hold, hold));
    let tune = opt.tune_edge_nats;
    let p_ens = ho
        .map(|h| h.hits_p_one_sided)
        .unwrap_or(opt.ensemble_hits_p_value);
    let p_two = ho.map(|h| h.hits_p_two_sided).unwrap_or(1.0);
    if hold <= 0.0 {
        flags.push(format!("holdout 로그우도 edge {hold:+.4} (95% CI {:+.4}~{:+.4}) ≤ 0: 균등 무작위 대비 우위 증거 없음 → 신호 수축 적용", ci.0, ci.1));
    } else if ci.0 <= 0.0 {
        flags.push(format!("holdout edge {hold:+.4} > 0 이지만 95% CI 하한 {:+.4} ≤ 0: 우위가 통계적으로 확인되지 않음", ci.0));
    }
    if tune - hold > 0.01 {
        flags.push(format!(
            "tune/holdout edge 격차 {:.4} nats: 과적합 의심",
            tune - hold
        ));
    }
    if p_ens > 0.05 {
        flags.push(format!("holdout 적중 p(단측)={p_ens:.3}, p(양측)={p_two:.3}: 무작위(기대 0.8개)보다 낫다는 근거 없음"));
    }
    let diff_ci = ho.map(|h| h.ensemble_minus_equal_edge_ci95);
    if let Some(d) = diff_ci {
        if d.1 < 0.0 {
            flags.push(format!("최적화 앙상블이 균등 가중치 기준선보다 holdout edge 가 유의하게 낮음 (차이 95% CI {:+.4}~{:+.4}): 가중치 최적화가 오히려 손해", d.0, d.1));
        } else if d.0 <= 0.0 {
            flags.push(format!("최적화 앙상블과 균등 가중치 기준선의 holdout edge 차이가 유의하지 않음 (95% CI {:+.4}~{:+.4})", d.0, d.1));
        }
    }
    let sig: Vec<String> = r
        .backtest_summary
        .iter()
        .filter(|s| s.p_bonferroni < 0.05)
        .map(|s| s.strategy.clone())
        .collect();
    if sig.is_empty() {
        flags.push("Bonferroni 보정 후 유의한 단일 전략 없음 (다중비교 보정)".into());
    }
    if let Some((name, w)) = opt
        .weights
        .iter()
        .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        if w > 0.5 {
            flags.push(format!(
                "가중치 집중: {name}={w:.2} (> 0.5) — 단일 전략 의존 위험"
            ));
        }
    }
    if r.filters.joint_pass_rate < 0.8 {
        flags.push(format!(
            "구조 필터 결합 통과율 {:.2}: 과거 당첨조합 다수를 제외할 수 있음",
            r.filters.joint_pass_rate
        ));
    }
    if r.final_sets.len() != cfg.n_sets {
        flags.push("최종 세트 수 불일치".into());
    }
    let verdict = if ci.0 > 0.0 && p_ens <= 0.05 && !sig.is_empty() {
        "signal"
    } else if hold > 0.0 {
        "weak_signal"
    } else {
        "no_evidence_of_edge"
    };
    Audit {
        verdict: verdict.into(),
        risk_flags: flags,
        significant_strategies: sig,
        holdout_edge_nats: hold,
        holdout_edge_ci95: ci,
        tune_edge_nats: tune,
        holdout_hits_p_one_sided: p_ens,
        holdout_hits_p_two_sided: p_two,
        ensemble_minus_equal_edge_ci95: diff_ci,
        null_calibration: None,
        leakage_check: "pass (fold t 는 draws[..t] 만 사용하도록 구현)".into(),
    }
}

fn r4(v: f64) -> f64 {
    (v * 1e4).round() / 1e4
}

pub fn current_params(cfg: &AppConfig) -> Value {
    json!({
        "backtest_window": cfg.backtest_window,
        "tune_ratio": cfg.tune_ratio,
        "filter_coverage": cfg.filter_coverage,
        "explore_temperature": cfg.explore_temperature,
        "coverage_weight": cfg.coverage_weight,
        "max_overlap": cfg.max_overlap,
        "score_weights": cfg.score_weights,
    })
}

pub fn compact_summary(r: &PipelineResult, cfg: &AppConfig, audit: &Audit) -> Value {
    let mut opt = serde_json::to_value(&r.optimization).unwrap();
    opt.as_object_mut().unwrap().remove("history");
    let fsd: Vec<Value> = r
        .final_set_details
        .iter()
        .map(|d| {
            let c = &d.candidate;
            json!({"set": d.set, "score_rank": d.score_rank, "numbers": c.numbers_str(), "score": r4(c.score),
                   "c_prob": r4(c.c_prob), "c_pair": r4(c.c_pair), "c_typical": r4(c.c_typical), "c_prime": r4(c.c_prime),
                   "log_prob_vs_uniform": r4(c.log_prob_vs_uniform), "sum": c.metrics[0], "odd": c.metrics[1],
                   "high": c.metrics[2], "ac": c.metrics[5], "zones_used": c.metrics[6]})
        })
        .collect();
    let top: Vec<Value> = r
        .candidates
        .iter()
        .take(10)
        .map(|c| json!({"numbers": c.numbers_str(), "score": r4(c.score), "c_prob": r4(c.c_prob), "c_pair": r4(c.c_pair),
                        "c_typical": r4(c.c_typical), "c_prime": r4(c.c_prime), "log_prob_vs_uniform": r4(c.log_prob_vs_uniform),
                        "sum": c.metrics[0], "odd": c.metrics[1], "high": c.metrics[2], "ac": c.metrics[5]}))
        .collect();
    let bs: Vec<Value> = r
        .backtest_summary
        .iter()
        .map(|s| json!({"strategy": s.strategy, "folds": s.folds, "mean_hits": r4(s.mean_hits), "ll_edge": r4(s.ll_edge),
                        "z_score": r4(s.z_score), "p_value": r4(s.p_value), "p_two_sided": r4(s.p_two_sided), "p_bonferroni": r4(s.p_bonferroni)}))
        .collect();
    let filters: serde_json::Map<String, Value> = crate::engine::STRUCT_METRICS
        .iter()
        .zip(&r.filters.ranges)
        .map(|(k, f)| (k.to_string(), json!({"low": f.low, "high": f.high})))
        .collect();
    json!({
        "target_round": r.target_round,
        "final_sets": r.final_sets,
        "final_set_details": fsd,
        "notes": {
            "score": "score = c_prob + c_pair + c_typical + c_prime. 각 c_* 는 (점수 가중치 × 후보 집합 안에서 표준화한 z-score)",
            "final_set_selection": "점수 상위 400개 중 score + coverage_weight × (이전 세트에 없던 번호 수) 가 최대인 조합을 차례로 선택. score_rank 는 전체 후보 중 점수 순위",
            "p_values": "backtest_summary 의 p_value 는 단측(무작위보다 큰가), p_two_sided 는 양측, p_bonferroni 는 단측 × 전략 수",
            "holdout": "optimization.holdout 블록은 튜닝에 쓰지 않은 fold 만 사용한 순수 표본외 결과. ensemble_*_all_folds 와 ensemble_hits_p_value 는 튜닝 fold 가 섞인 참고값",
            "identical_strategies": "long_frequency, bayes, pair_affinity 는 모두 번호별 출현 횟수의 단조 함수라 순위가 같아 지표가 동일함 (버그 아님)",
            "null_calibration": "statistical_audit.null_calibration 이 있으면, 공정 무작위로 합성한 이력에 같은 파이프라인을 돌린 holdout edge 분포 대비 실제 값의 경험적 p-value",
        },
        "optimization": opt,
        "statistical_audit": audit,
        "backtest_summary": bs,
        "top_candidates": top,
        "filters": filters,
        "current_params": current_params(cfg),
        "probability": r.probability,
    })
}

const ANALYST_PROMPT: &str = "[역할: 분석가 에이전트]
아래 JSON(통계 엔진 결과 + 결정론적 감사)을 근거로 한국어 마크다운 리포트를 작성하세요.
1) 최종 세트별 구조 해석(합계/홀짝/고저/AC/커버리지)  2) 전략별 백테스트 해석(무작위 기대 0.8개 대비)
3) 앙상블 최적화 결과 해석: optimization.holdout 블록(순수 표본외 edge·적중·95% CI·균등 가중치 기준선 비교)을 우선 근거로 사용
4) 한계와 주의. notes 항목의 정의를 따르세요.
번호를 새로 만들거나 바꾸지 마세요. 과장 금지.

```json
{payload}
```";

const CRITIC_PROMPT: &str = "[역할: 비평가/리스크 검토 에이전트]
분석가 리포트와 원자료를 교차 검증하세요. 과장, 근거 없는 주장, 과적합, 데이터 누수, 다중비교 문제를 찾으세요.
반드시 아래 형식의 JSON 객체 하나만 출력하세요(설명 문장 금지).
{\"verdict\": \"accept|revise|reject\", \"confidence\": 0.0~1.0, \"risk_flags\": [\"...\"], \"analyst_errors\": [\"...\"], \"summary\": \"한 문단 한국어 요약\"}

[원자료]
```json
{payload}
```

[분석가 리포트]
{analyst}";

const ADVISOR_PROMPT: &str = "[역할: 최적화 자문 에이전트]
감사 결과와 비평을 바탕으로 다음 실행의 파라미터 조정을 제안하세요. 허용 키와 범위만 사용:
{tunable}
score_weights 는 prob/pair/typical/prime 키(0~2)만 허용.
반드시 아래 형식의 JSON 객체 하나만 출력하세요.
{\"param_suggestions\": {\"키\": 값}, \"score_weights\": {\"prob\": 1.0}, \"rationale\": [\"...\"], \"next_experiments\": [\"...\"]}

[원자료]
```json
{payload}
```

[비평가 결과]
{critic}";

fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

pub fn run_review_board(
    client: &dyn LlmClient,
    r: &PipelineResult,
    cfg: &AppConfig,
    audit: &Audit,
    progress: &dyn Fn(&str),
) -> Value {
    let payload = truncate_chars(
        &serde_json::to_string_pretty(&compact_summary(r, cfg, audit)).unwrap(),
        14000,
    );
    let mut steps = serde_json::Map::new();
    let mut step = |name: &str, prompt: String| {
        progress(&format!("AI 리뷰: {name}"));
        let res = client.chat(SYSTEM_GUARD, &prompt);
        steps.insert(name.into(), serde_json::to_value(&res).unwrap());
        res
    };
    let a = step("analyst", ANALYST_PROMPT.replace("{payload}", &payload));
    if !a.ok {
        return json!({"provider": client.provider(), "model": client.model_label(), "ok": false, "error": a.error, "steps": steps});
    }
    let c = step(
        "critic",
        CRITIC_PROMPT
            .replace("{payload}", &payload)
            .replace("{analyst}", &truncate_chars(&a.content, 6000)),
    );
    let critic = if c.ok { extract_json(&c.content) } else { None };
    let tunable: serde_json::Map<String, Value> = TUNABLE
        .iter()
        .map(|(k, _, lo, hi)| (k.to_string(), json!([lo, hi])))
        .collect();
    let critic_txt = critic
        .as_ref()
        .map(|v| v.to_string())
        .unwrap_or_else(|| truncate_chars(&c.content, 3000));
    let d = step(
        "advisor",
        ADVISOR_PROMPT
            .replace("{payload}", &payload)
            .replace("{tunable}", &Value::Object(tunable).to_string())
            .replace("{critic}", &critic_txt),
    );
    let advisor = if d.ok { extract_json(&d.content) } else { None };
    let suggestions = sanitize_suggestions(advisor.as_ref().unwrap_or(&json!({})));
    let cost: f64 = steps
        .values()
        .filter_map(|s| s.get("cost_usd").and_then(Value::as_f64))
        .sum();
    json!({
        "provider": client.provider(), "model": client.model_label(), "ok": true, "steps": steps,
        "critic": critic, "advisor": advisor, "suggestions": suggestions, "total_cost_usd": cost,
    })
}

/// LLM 제안을 허용 키/범위로 클램프. 적용 가능한 객체만 반환.
pub fn sanitize_suggestions(advisor: &Value) -> Value {
    let mut out = serde_json::Map::new();
    if let Some(ps) = advisor.get("param_suggestions").and_then(Value::as_object) {
        for (k, v) in ps {
            let Some((_, is_int, lo, hi)) = TUNABLE.iter().find(|t| t.0 == k) else {
                continue;
            };
            let Some(x) = v
                .as_f64()
                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            else {
                continue;
            };
            let x = x.clamp(*lo, *hi);
            out.insert(
                k.clone(),
                if *is_int {
                    json!(x.trunc() as i64)
                } else {
                    json!(x)
                },
            );
        }
    }
    if let Some(sw) = advisor.get("score_weights").and_then(Value::as_object) {
        let m: serde_json::Map<String, Value> = sw
            .iter()
            .filter(|(k, _)| SCORE_WEIGHT_KEYS.contains(&k.as_str()))
            .filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), json!(x.clamp(0.0, 2.0)))))
            .collect();
        if !m.is_empty() {
            out.insert("score_weights".into(), Value::Object(m));
        }
    }
    Value::Object(out)
}

pub fn apply_suggestions(cfg: &mut AppConfig, s: &Value) {
    let Some(obj) = s.as_object() else { return };
    for (k, v) in obj {
        let f = v.as_f64();
        match (k.as_str(), f) {
            ("backtest_window", Some(x)) => cfg.backtest_window = x as usize,
            ("tune_ratio", Some(x)) => cfg.tune_ratio = x,
            ("filter_coverage", Some(x)) => cfg.filter_coverage = x,
            ("explore_temperature", Some(x)) => cfg.explore_temperature = x,
            ("coverage_weight", Some(x)) => cfg.coverage_weight = x,
            ("max_overlap", Some(x)) => cfg.max_overlap = x as usize,
            ("score_weights", _) => {
                let w = &mut cfg.score_weights;
                for (kk, vv) in v.as_object().into_iter().flatten() {
                    let Some(x) = vv.as_f64() else { continue };
                    match kk.as_str() {
                        "prob" => w.prob = x,
                        "pair" => w.pair = x,
                        "typical" => w.typical = x,
                        "prime" => w.prime = x,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_clamps_and_filters() {
        let adv = json!({"param_suggestions": {"backtest_window": 9999, "tune_ratio": 0.1, "evil": 1, "max_overlap": "3"},
                         "score_weights": {"prob": 5, "pair": -1, "x": 1}});
        let s = sanitize_suggestions(&adv);
        assert_eq!(s["backtest_window"], json!(600));
        assert_eq!(s["tune_ratio"], json!(0.5));
        assert_eq!(s["max_overlap"], json!(3));
        assert!(s.get("evil").is_none());
        assert_eq!(s["score_weights"], json!({"prob": 2.0, "pair": 0.0}));
        let mut cfg = AppConfig::default();
        apply_suggestions(&mut cfg, &s);
        assert_eq!(cfg.backtest_window, 600);
        assert_eq!(cfg.score_weights.prob, 2.0);
        assert_eq!(cfg.score_weights.typical, 0.35);
    }
}
