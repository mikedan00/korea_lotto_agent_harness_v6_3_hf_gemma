//! 산출물 저장: Python 판과 같은 파일 이름의 CSV(UTF-8 BOM) + JSON.

use crate::engine::STRUCT_METRICS;
use crate::harness::HarnessRun;
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::Path;

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn write_csv(
    path: &Path,
    header: &[String],
    rows: impl Iterator<Item = Vec<String>>,
) -> Result<()> {
    let mut out = String::from("\u{feff}");
    out += &header
        .iter()
        .map(|h| csv_field(h))
        .collect::<Vec<_>>()
        .join(",");
    out.push('\n');
    for r in rows {
        out += &r.iter().map(|f| csv_field(f)).collect::<Vec<_>>().join(",");
        out.push('\n');
    }
    std::fs::write(path, out).with_context(|| format!("쓰기 실패: {}", path.display()))
}

fn h(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

pub fn save_all(run: &HarnessRun) -> Result<Value> {
    let p = run.pipeline.as_ref().context("pipeline 결과 없음")?;
    let dir = Path::new(&run.cfg.output_dir);
    std::fs::create_dir_all(dir)?;
    let mut paths = serde_json::Map::new();
    let mut put = |k: &str, f: &str| {
        let path = dir.join(f);
        paths.insert(k.into(), json!(path.display().to_string()));
        path
    };

    write_csv(
        &put("history", "history.csv"),
        &h(&[
            "round", "date", "n1", "n2", "n3", "n4", "n5", "n6", "bonus", "source",
        ]),
        run.draws.iter().map(|d| {
            let mut r = vec![d.round.to_string(), d.date.clone()];
            r.extend(d.numbers.iter().map(|n| n.to_string()));
            r.push(d.bonus.to_string());
            r.push(d.source.clone());
            r
        }),
    )?;
    write_csv(
        &put("backtest_detail", "backtest_detail.csv"),
        &h(&["round", "strategy", "prediction", "actual", "hits"]),
        p.backtest_detail.iter().map(|d| {
            vec![
                d.round.to_string(),
                d.strategy.clone(),
                d.prediction.clone(),
                d.actual.clone(),
                d.hits.to_string(),
            ]
        }),
    )?;
    write_csv(
        &put("backtest_summary", "backtest_summary.csv"),
        &h(&[
            "strategy",
            "folds",
            "mean_hits",
            "hits_vs_random",
            "hit_ge_2_rate",
            "hit_ge_3_rate",
            "ll_edge",
            "z_score",
            "p_value",
            "p_two_sided",
            "p_bonferroni",
        ]),
        p.backtest_summary.iter().map(|s| {
            vec![
                s.strategy.clone(),
                s.folds.to_string(),
                s.mean_hits.to_string(),
                s.hits_vs_random.to_string(),
                s.hit_ge_2_rate.to_string(),
                s.hit_ge_3_rate.to_string(),
                s.ll_edge.to_string(),
                s.z_score.to_string(),
                s.p_value.to_string(),
                s.p_two_sided.to_string(),
                s.p_bonferroni.to_string(),
            ]
        }),
    )?;
    let mut weights: Vec<(&String, f64)> = p
        .optimization
        .weights
        .iter()
        .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
        .collect();
    weights.sort_by(|a, b| b.1.total_cmp(&a.1));
    write_csv(
        &put("weights", "weights.csv"),
        &h(&["strategy", "weight"]),
        weights
            .iter()
            .map(|(k, w)| vec![k.to_string(), w.to_string()]),
    )?;

    let mut ns_header = vec!["number".to_string()];
    ns_header.extend(p.strategy_names.iter().cloned());
    ns_header.extend(h(&["ensemble_z", "prob", "prob_vs_uniform"]));
    write_csv(
        &put("number_scores", "number_scores.csv"),
        &ns_header,
        p.number_scores.iter().map(|n| {
            let mut r = vec![n.number.to_string()];
            r.extend(n.strategy_scores.iter().map(|v| v.to_string()));
            r.extend([
                n.ensemble_z.to_string(),
                n.prob.to_string(),
                n.prob_vs_uniform.to_string(),
            ]);
            r
        }),
    )?;

    let mut c_header = h(&[
        "numbers",
        "score",
        "c_prob",
        "c_pair",
        "c_typical",
        "c_prime",
        "log_prob",
        "log_prob_vs_uniform",
        "pair_score",
        "typicality",
        "prime_struct_score",
    ]);
    c_header.extend(STRUCT_METRICS.iter().map(|s| s.to_string()));
    write_csv(
        &put("candidates", "candidates.csv"),
        &c_header,
        p.candidates.iter().map(|c| {
            let mut r = vec![
                c.numbers_str(),
                c.score.to_string(),
                c.c_prob.to_string(),
                c.c_pair.to_string(),
                c.c_typical.to_string(),
                c.c_prime.to_string(),
                c.log_prob.to_string(),
                c.log_prob_vs_uniform.to_string(),
                c.pair_score.to_string(),
                c.typicality.to_string(),
                c.prime_struct_score.to_string(),
            ];
            r.extend(c.metrics.iter().map(|m| (*m as i64).to_string()));
            r
        }),
    )?;

    let pred = json!({
        "engine": "rust",
        "target_round": p.target_round,
        "final_sets": p.final_sets,
        "final_set_details": p.final_set_details,
        "optimization": p.optimization,
        "filters": p.filters,
        "probability": p.probability,
        "top_candidates": p.candidates.iter().take(20).collect::<Vec<_>>(),
        "timings_ms": p.timings_ms,
    });
    let path = put("prediction_result", "prediction_result.json");
    std::fs::write(&path, serde_json::to_string_pretty(&pred)?)?;
    if let Some(n) = &run.null {
        let path = put("null_calibration", "null_calibration.json");
        std::fs::write(&path, serde_json::to_string_pretty(n)?)?;
    }
    put("harness_report", "harness_report.json");
    Ok(Value::Object(paths))
}

pub fn write_report(run: &HarnessRun) -> Result<()> {
    let path = Path::new(&run.cfg.output_dir).join("harness_report.json");
    std::fs::write(path, serde_json::to_string_pretty(&run.report())?)?;
    Ok(())
}

/// 터미널용 요약 텍스트.
pub fn console_summary(run: &HarnessRun) -> String {
    let mut s = String::new();
    let Some(p) = &run.pipeline else {
        for a in &run.agent_results {
            let _ = writeln!(s, "[{}] {}: {}", a.status, a.name, a.message);
        }
        return s;
    };
    let _ = writeln!(
        s,
        "\n[{}회 후보 {}세트]  (데이터 {}~{}회, {}개 회차)",
        p.target_round,
        p.final_sets.len(),
        p.data_rounds.0,
        p.data_rounds.1,
        p.data_rounds.2
    );
    for (i, f) in p.final_sets.iter().enumerate() {
        let _ = writeln!(
            s,
            "Set {}: {}",
            i + 1,
            f.iter()
                .map(|n| format!("{n:>2}"))
                .collect::<Vec<_>>()
                .join(" · ")
        );
    }
    let o = &p.optimization;
    if let Some(ho) = &o.holdout {
        let b = &ho.baseline_equal_weights;
        let _ = writeln!(
            s,
            "\n[holdout 검증] {}회차 ({}~{}회), 튜닝 미사용",
            ho.holdout_folds, ho.holdout_rounds.0, ho.holdout_rounds.1
        );
        let _ = writeln!(
            s,
            "  앙상블   edge={:+.4} (95% CI {:+.4}~{:+.4}) | 평균적중={:.3} (95% CI {:.2}~{:.2}, 무작위 0.800) | p 단측={:.3} 양측={:.3}",
            ho.edge_nats, ho.edge_ci95.0, ho.edge_ci95.1, ho.mean_hits, ho.mean_hits_ci95.0, ho.mean_hits_ci95.1, ho.hits_p_one_sided, ho.hits_p_two_sided
        );
        let _ = writeln!(
            s,
            "  균등가중 edge={:+.4} (95% CI {:+.4}~{:+.4}) | 평균적중={:.3}",
            b.edge_nats, b.edge_ci95.0, b.edge_ci95.1, b.mean_hits
        );
        let d = ho.ensemble_minus_equal_edge_ci95;
        let _ = writeln!(
            s,
            "  앙상블−균등 edge 차이={:+.4} (95% CI {:+.4}~{:+.4}) | 수축={}",
            ho.ensemble_minus_equal_edge, d.0, d.1, o.shrunk_to_uniform
        );
    }
    let _ = writeln!(
        s,
        "\n[최종 세트 상세] score = c_prob + c_pair + c_typical + c_prime"
    );
    let _ = writeln!(s, "  set rank  numbers              score  c_prob  c_pair c_typ  c_prime  sum odd high ac zones");
    for d in &p.final_set_details {
        let c = &d.candidate;
        let _ = writeln!(
            s,
            "  {:>3} {:>4}  {:<19} {:>6.3} {:>7.3} {:>6.3} {:>6.3} {:>7.3} {:>4} {:>3} {:>4} {:>2} {:>5}",
            d.set, d.score_rank, c.numbers_str(), c.score, c.c_prob, c.c_pair, c.c_typical, c.c_prime,
            c.metrics[0], c.metrics[1], c.metrics[2], c.metrics[5], c.metrics[6]
        );
    }
    let _ = writeln!(s, "\n[전략 백테스트 상위 5 (ll_edge 순)]");
    for r in p.backtest_summary.iter().take(5) {
        let _ = writeln!(
            s,
            "  {:<18} 적중 {:.3}  edge {:+.4}  p(단측) {:.3}  p(Bonf) {:.3}",
            r.strategy, r.mean_hits, r.ll_edge, r.p_value, r.p_bonferroni
        );
    }
    if let Some(a) = &run.audit {
        let _ = writeln!(s, "\n[통계 감사] verdict={}", a.verdict);
        for f in &a.risk_flags {
            let _ = writeln!(s, "  - {f}");
        }
    }
    if let Some(n) = &run.null {
        let _ = writeln!(
            s,
            "\n[영가설 보정] {} (시뮬레이션 {}개, {:.1}s)",
            n.interpretation,
            n.sims,
            n.elapsed_ms / 1000.0
        );
        let e = &n.holdout_edge;
        let _ = writeln!(s, "  holdout edge 실제 {:+.4} | null 중앙 {:+.4}, 90% 구간 {:+.4}~{:+.4} | 경험적 p={:.3}", e.real, e.null_p50, e.null_p05, e.null_p95, e.empirical_p);
        let m = &n.min_strategy_p;
        let _ = writeln!(
            s,
            "  최소 전략 p 실제 {:.4} | null 중앙 {:.4} | 경험적 p={:.3} (다중비교 보정)",
            m.real, m.null_p50, m.empirical_p
        );
    }
    if let Some(l) = &run.llm {
        if l["ok"].as_bool() == Some(true) {
            let _ = writeln!(
                s,
                "\n[AI 리뷰: {} / {}] 비용 ${:.4}",
                l["provider"].as_str().unwrap_or(""),
                l["model"].as_str().unwrap_or(""),
                l["total_cost_usd"].as_f64().unwrap_or(0.0)
            );
            let a: String = l["steps"]["analyst"]["content"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(3000)
                .collect();
            let _ = writeln!(s, "{a}");
            if !l["critic"].is_null() {
                let _ = writeln!(
                    s,
                    "\n[비평가] {}",
                    serde_json::to_string_pretty(&l["critic"]).unwrap_or_default()
                );
            }
            if l["suggestions"].as_object().is_some_and(|o| !o.is_empty()) {
                let _ = writeln!(s, "\n[자문 제안(클램프 후)] {}", l["suggestions"]);
            }
        } else {
            let _ = writeln!(s, "\n[AI 리뷰] {}", l["error"]);
        }
    }
    let _ = writeln!(s, "\n[에이전트]");
    for a in &run.agent_results {
        let _ = writeln!(
            s,
            "  {:<18} {:<8} {:>8.1}ms  {}",
            a.name, a.status, a.elapsed_ms, a.message
        );
    }
    s
}
