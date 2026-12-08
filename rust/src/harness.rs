//! 에이전트 하네스: planner → data_ingestion → feature_backtest → verification → statistical_audit
//! → [null_calibration] → [ai_review_board] → reporter. 에이전트는 순서대로 실행되고, error 면 중단한다.

use crate::config::AppConfig;
use crate::data::{self, Draw};
use crate::engine::{run_core_pipeline, PipelineResult};
use crate::llm::get_llm_client;
use crate::nulltest::{null_calibration, NullCalibration};
use crate::output;
use crate::review::{run_review_board, statistical_audit, Audit};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct AgentResult {
    pub name: String,
    pub role: String,
    pub status: String,
    pub message: String,
    pub elapsed_ms: f64,
    pub artifacts: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentSpec {
    pub name: &'static str,
    pub role: &'static str,
    pub responsibilities: &'static [&'static str],
    pub quality_gates: &'static [&'static str],
}

pub fn agent_team_spec() -> Vec<AgentSpec> {
    vec![
        AgentSpec {
            name: "planner",
            role: "기획",
            responsibilities: &["실험 목적 정의", "품질 게이트 설정"],
            quality_gates: &["target_round 확인"],
        },
        AgentSpec {
            name: "data_ingestion",
            role: "데이터",
            responsibilities: &["CSV/XLS 파싱(UTF-8/CP949)", "회차 병합", "유효성 검사"],
            quality_gates: &["번호 범위/중복/연속성 검사"],
        },
        AgentSpec {
            name: "feature_backtest",
            role: "구현/백테스트/최적화",
            responsibilities: &[
                "14개 전략 점수",
                "walk-forward 병렬 캐싱",
                "앙상블 가중치·온도 최적화(tune/holdout)",
                "학습형 구조 필터",
                "커버리지 기반 세트 선택",
            ],
            quality_gates: &["미래누수 금지", "holdout 검증"],
        },
        AgentSpec {
            name: "verification",
            role: "검증",
            responsibilities: &["세트 유효성 검사", "overlap 검사"],
            quality_gates: &["품질 게이트 통과"],
        },
        AgentSpec {
            name: "statistical_audit",
            role: "통계 감사",
            responsibilities: &[
                "무작위 대비 유의성(z, Bonferroni)",
                "과적합 격차",
                "가중치 집중도",
                "필터 통과율",
            ],
            quality_gates: &["과장 없는 판정"],
        },
        AgentSpec {
            name: "null_calibration",
            role: "영가설 보정 (Rust 신규)",
            responsibilities: &[
                "공정 무작위 이력 S개 합성",
                "같은 파이프라인 재실행",
                "경험적 p-value",
            ],
            quality_gates: &["최적화 낙관 편향 보정"],
        },
        AgentSpec {
            name: "ai_review_board",
            role: "AI 리뷰 보드",
            responsibilities: &[
                "분석가 리포트",
                "비평가 JSON 판정",
                "최적화 자문 JSON 제안(허용 범위 클램프)",
            ],
            quality_gates: &["당첨 보장 표현 금지"],
        },
        AgentSpec {
            name: "reporter",
            role: "리포트",
            responsibilities: &["CSV/JSON 저장", "harness report 생성"],
            quality_gates: &["파일 생성 확인"],
        },
    ]
}

#[derive(Debug, Clone, Default)]
pub struct HarnessOptions {
    pub data_paths: Vec<PathBuf>,
    pub include_llm: bool,
    pub null_sims: usize,
    pub save: bool,
}

pub struct HarnessRun {
    pub cfg: AppConfig,
    pub draws: Vec<Draw>,
    pub pipeline: Option<PipelineResult>,
    pub audit: Option<Audit>,
    pub null: Option<NullCalibration>,
    pub llm: Option<Value>,
    pub verification: Value,
    pub agent_results: Vec<AgentResult>,
    pub logs: Vec<String>,
    pub paths: Value,
}

fn now() -> String {
    let s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{s}")
}

impl HarnessRun {
    pub fn report(&self) -> Value {
        json!({
            "engine": "rust",
            "version": env!("CARGO_PKG_VERSION"),
            "config": self.cfg,
            "final_sets": self.pipeline.as_ref().map(|p| &p.final_sets),
            "probability": self.pipeline.as_ref().map(|p| &p.probability),
            "verification": self.verification,
            "optimization": self.pipeline.as_ref().map(|p| &p.optimization),
            "audit": self.audit,
            "null_calibration": self.null.as_ref().map(|n| json!({
                "sims": n.sims, "holdout_edge": n.holdout_edge, "holdout_hits": n.holdout_hits,
                "min_strategy_p": n.min_strategy_p, "elapsed_ms": n.elapsed_ms, "interpretation": n.interpretation})),
            "agent_results": self.agent_results,
            "llm": self.llm,
            "logs": self.logs,
        })
    }
}

pub fn run_harness(
    cfg: AppConfig,
    opts: &HarnessOptions,
    progress: &(dyn Fn(&str) + Sync),
) -> HarnessRun {
    let mut run = HarnessRun {
        cfg,
        draws: vec![],
        pipeline: None,
        audit: None,
        null: None,
        llm: None,
        verification: json!(null),
        agent_results: vec![],
        logs: vec![],
        paths: json!({}),
    };
    let specs = agent_team_spec();
    let role = |n: &str| {
        specs
            .iter()
            .find(|s| s.name == n)
            .map(|s| s.role)
            .unwrap_or("")
    };
    let record = |run: &mut HarnessRun,
                  name: &str,
                  t: Instant,
                  status: &str,
                  msg: String,
                  artifacts: Value| {
        run.logs.push(format!("{} | {name}: {msg}", now()));
        run.agent_results.push(AgentResult {
            name: name.into(),
            role: role(name).into(),
            status: status.into(),
            message: msg,
            elapsed_ms: t.elapsed().as_secs_f64() * 1000.0,
            artifacts,
        });
        status != "error"
    };

    // planner
    progress("▶ planner");
    let t = Instant::now();
    let plan = json!({
        "target_round": run.cfg.target_round, "n_sets": run.cfg.n_sets, "backtest_window": run.cfg.backtest_window,
        "candidate_samples": run.cfg.candidate_samples, "optimize": run.cfg.optimize, "llm": opts.include_llm,
        "llm_provider": run.cfg.llm_provider, "null_sims": opts.null_sims,
        "quality_gates": ["데이터 유효성 오류 0건", "holdout 구간으로 앙상블 과적합 검증", "미래 데이터 누수 금지",
                          "최종 세트 개수 일치", "세트 간 overlap 제한 충족", "당첨 보장 표현 금지"],
    });
    record(
        &mut run,
        "planner",
        t,
        "ok",
        "실험 계획 수립 완료".into(),
        plan,
    );

    // data_ingestion
    progress("▶ data_ingestion");
    let t = Instant::now();
    let paths: Vec<&std::path::Path> = opts.data_paths.iter().map(|p| p.as_path()).collect();
    match data::load_history(&paths) {
        Ok(d) => {
            let miss = data::missing_rounds(&d);
            let msg = format!(
                "{}~{}회, 총 {}개 회차 로드 (누락 회차 {}개)",
                d[0].round,
                d.last().unwrap().round,
                d.len(),
                miss.len()
            );
            let art = json!({"round_min": d[0].round, "round_max": d.last().unwrap().round, "rows": d.len(), "missing_rounds": miss});
            run.draws = d;
            record(&mut run, "data_ingestion", t, "ok", msg, art);
        }
        Err(e) => {
            record(
                &mut run,
                "data_ingestion",
                t,
                "error",
                format!("{e:#}"),
                json!({}),
            );
            return run;
        }
    }
    if run.cfg.target_round <= 0 {
        run.cfg.target_round = run.draws.last().unwrap().round + 1;
    }

    // feature_backtest
    progress("▶ feature_backtest");
    let t = Instant::now();
    let p = run_core_pipeline(&run.draws, &run.cfg, progress);
    let ho_edge = p
        .optimization
        .holdout
        .as_ref()
        .map(|h| h.edge_nats)
        .unwrap_or(p.optimization.holdout_edge_nats);
    let msg =
        format!(
        "전략 {}개 walk-forward 백테스트 + 앙상블 최적화 완료 (holdout edge {:+.4} nats, 수축={})",
        p.backtest_summary.len(), ho_edge, p.optimization.shrunk_to_uniform
    );
    let art = json!({"strategy_count": p.backtest_summary.len(), "candidate_count": p.candidate_count, "timings_ms": p.timings_ms});
    run.pipeline = Some(p);
    record(&mut run, "feature_backtest", t, "ok", msg, art);

    // verification
    progress("▶ verification");
    let t = Instant::now();
    let fs = &run.pipeline.as_ref().unwrap().final_sets;
    let mut errors: Vec<String> = Vec::new();
    if fs.len() != run.cfg.n_sets {
        errors.push(format!("최종 세트 개수 불일치: {}", fs.len()));
    }
    for s in fs {
        let mut u = s.to_vec();
        u.sort_unstable();
        u.dedup();
        if u.len() != 6 || !s.iter().all(|n| (1..=45).contains(n)) {
            errors.push(format!("번호 유효성 오류: {s:?}"));
        }
    }
    for i in 0..fs.len() {
        for j in i + 1..fs.len() {
            if fs[i].iter().filter(|n| fs[j].contains(n)).count() > run.cfg.max_overlap {
                errors.push(format!("overlap 초과: {:?} vs {:?}", fs[i], fs[j]));
            }
        }
    }
    let status = if errors.is_empty() { "ok" } else { "error" };
    run.verification = json!({"status": status, "errors": errors});
    let msg = if errors.is_empty() {
        "품질 게이트 통과".into()
    } else {
        errors.join("; ")
    };
    if !record(
        &mut run,
        "verification",
        t,
        status,
        msg,
        json!({"errors": errors}),
    ) {
        return run;
    }

    // statistical_audit (+ null calibration)
    progress("▶ statistical_audit");
    let t = Instant::now();
    let mut audit = statistical_audit(run.pipeline.as_ref().unwrap(), &run.cfg);
    let msg = format!(
        "판정={}, 리스크 {}건",
        audit.verdict,
        audit.risk_flags.len()
    );
    record(
        &mut run,
        "statistical_audit",
        t,
        "ok",
        msg,
        json!({"verdict": audit.verdict}),
    );

    if opts.null_sims > 0 {
        progress("▶ null_calibration");
        let t = Instant::now();
        let n = null_calibration(&run.draws, &run.cfg, opts.null_sims, progress);
        audit.null_calibration = Some(json!({
            "sims": n.sims, "holdout_edge_empirical_p": n.holdout_edge.empirical_p,
            "holdout_hits_empirical_p": n.holdout_hits.empirical_p, "min_strategy_p_empirical_p": n.min_strategy_p.empirical_p,
            "interpretation": n.interpretation,
        }));
        if n.holdout_edge.empirical_p > 0.05 {
            audit.risk_flags.push(format!(
                "영가설 보정: 공정 무작위 이력 {}개 대비 holdout edge 경험적 p={:.3} — 신호 증거 없음",
                n.sims, n.holdout_edge.empirical_p
            ));
            if audit.verdict == "signal" {
                audit.verdict = "weak_signal".into();
            }
        }
        let msg = format!(
            "{}회 시뮬레이션: edge p={:.3}, 적중 p={:.3}, 최소전략p p={:.3}",
            n.sims,
            n.holdout_edge.empirical_p,
            n.holdout_hits.empirical_p,
            n.min_strategy_p.empirical_p
        );
        run.null = Some(n);
        record(&mut run, "null_calibration", t, "ok", msg, json!({}));
    }
    run.audit = Some(audit);

    // ai_review_board
    if opts.include_llm {
        progress("▶ ai_review_board");
        let t = Instant::now();
        match get_llm_client(&run.cfg) {
            None => {
                run.llm = Some(json!({"ok": false, "error": "LLM 공급자 none"}));
                record(
                    &mut run,
                    "ai_review_board",
                    t,
                    "skipped",
                    "LLM 공급자 none: AI 리뷰 생략".into(),
                    json!({}),
                );
            }
            Some(c) if !c.available() => {
                let msg = format!("{}: AI 리뷰 생략", c.unavailable_reason());
                run.llm = Some(json!({"ok": false, "error": msg}));
                record(&mut run, "ai_review_board", t, "skipped", msg, json!({}));
            }
            Some(c) => {
                let board = run_review_board(
                    c.as_ref(),
                    run.pipeline.as_ref().unwrap(),
                    &run.cfg,
                    run.audit.as_ref().unwrap(),
                    progress,
                );
                let (status, msg) = if board["ok"].as_bool().unwrap_or(false) {
                    let v = board["critic"]["verdict"].as_str().unwrap_or("n/a");
                    let n = board["suggestions"]
                        .as_object()
                        .map(|o| o.len())
                        .unwrap_or(0);
                    (
                        "ok",
                        format!(
                            "{}:{} 리뷰 완료 (비평 verdict={v}, 제안 {n}건)",
                            c.provider(),
                            c.model_label()
                        ),
                    )
                } else {
                    ("warning", board["error"].to_string())
                };
                run.llm = Some(board);
                record(&mut run, "ai_review_board", t, status, msg, json!({}));
            }
        }
    }

    // reporter
    if opts.save {
        progress("▶ reporter");
        let t = Instant::now();
        match output::save_all(&run) {
            Ok(paths) => {
                run.paths = paths.clone();
                record(
                    &mut run,
                    "reporter",
                    t,
                    "ok",
                    "리포트 및 CSV/JSON 산출물 저장 완료".into(),
                    paths,
                );
                if let Err(e) = output::write_report(&run) {
                    run.logs.push(format!("harness_report 저장 실패: {e:#}"));
                }
            }
            Err(e) => {
                record(
                    &mut run,
                    "reporter",
                    t,
                    "error",
                    format!("{e:#}"),
                    json!({}),
                );
            }
        }
    }
    run
}
