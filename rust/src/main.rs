use anyhow::Result;
use clap::{Args, Parser, Subcommand};
use lotto_harness::config::{load_dotenv, AppConfig};
use lotto_harness::harness::{run_harness, HarnessOptions};
use lotto_harness::llm::{
    detect_claude_cli, get_llm_client, CLAUDE_MODEL_PRESETS, HF_MODEL_PRESETS, PROVIDERS,
};
use lotto_harness::review::apply_suggestions;
use lotto_harness::{data, engine, nulltest, optimizer, output, quantum, server, strategies};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "lotto",
    version,
    about = "Korea Lotto 6/45 Agent Harness v7 — Rust 엔진 (정직한 통계 검증 + AI 리뷰)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    run: RunArgs,
}

#[derive(Subcommand)]
enum Cmd {
    /// 전체 하네스 실행 (기본 명령)
    Run(RunArgs),
    /// 전략별 walk-forward 백테스트 표만 출력
    Backtest(RunArgs),
    /// 공정 무작위 이력으로 영가설 분포를 만들어 경험적 p-value 계산
    NullTest {
        #[command(flatten)]
        run: RunArgs,
        #[arg(long, default_value_t = 200)]
        sims: usize,
    },
    /// 웹 대시보드 + JSON API 서버
    Serve {
        #[command(flatten)]
        run: RunArgs,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8787)]
        port: u16,
    },
    /// 데이터 파일 점검 (회차 범위, 누락, 최근 회차)
    CheckData(RunArgs),
    /// 공급자/모델 프리셋과 Claude CLI 감지 결과
    Models,
    /// 단계별 실행 시간 측정
    Bench(RunArgs),
    /// 양자 계산 방식(QUBO: 전수 검증 · 양자 어닐링 · QAOA · Grover 최소값 탐색)으로 조합 선택
    Quantum {
        #[command(flatten)]
        run: RunArgs,
        #[arg(long, default_value_t = 64, help = "양자 어닐링 read 수")]
        sqa_reads: usize,
        #[arg(long, default_value_t = 14, help = "QAOA 큐비트 수 (8~20)")]
        qaoa_qubits: usize,
        #[arg(long, default_value_t = 3, help = "QAOA 층 수 p")]
        qaoa_layers: usize,
        #[arg(
            long,
            default_value_t = 13,
            help = "Grover 큐비트 수 (데이터베이스 2^n)"
        )]
        grover_qubits: usize,
        #[arg(
            long,
            default_value_t = 55,
            help = "walk-forward 검증 회차 수 (0=끄기)"
        )]
        walk_forward: usize,
    },
}

#[derive(Args, Clone)]
struct RunArgs {
    /// 데이터 파일(CSV/XLS). 여러 번 지정하면 회차 기준 병합 (뒤 파일 우선)
    #[arg(long = "data", global = true)]
    data: Vec<PathBuf>,
    #[arg(long, global = true, help = "목표 회차 (기본: 마지막 회차+1)")]
    target: Option<i64>,
    #[arg(long, global = true)]
    sets: Option<usize>,
    #[arg(long, global = true)]
    samples: Option<usize>,
    #[arg(long, global = true)]
    backtest: Option<usize>,
    #[arg(long, global = true)]
    max_overlap: Option<usize>,
    #[arg(long, global = true)]
    seed: Option<u64>,
    #[arg(long, global = true, help = "산출물 폴더 (기본 outputs_rust)")]
    outdir: Option<String>,
    #[arg(long, global = true, help = "JSON 설정 파일 (AppConfig 필드)")]
    config: Option<PathBuf>,
    #[arg(long, global = true, help = "앙상블 최적화 끄기(균등 가중치)")]
    no_optimize: bool,
    #[arg(long, global = true, help = "AI 리뷰 보드 실행")]
    llm: bool,
    #[arg(long, global = true, value_parser = ["hf_api", "claude_cli", "none"])]
    provider: Option<String>,
    #[arg(long, global = true)]
    hf_model: Option<String>,
    #[arg(long, global = true)]
    claude_model: Option<String>,
    #[arg(
        long,
        global = true,
        default_value_t = 0,
        help = "영가설 보정 시뮬레이션 수 (0=끄기)"
    )]
    null_sims: usize,
    #[arg(long, global = true, help = "AI 자문 제안을 적용해 한 번 더 실행")]
    apply_ai: bool,
    #[arg(long, global = true, help = "콘솔 요약 대신 harness report JSON 출력")]
    json: bool,
    #[arg(long, global = true, help = "rayon 스레드 수")]
    threads: Option<usize>,
}

impl RunArgs {
    fn data_paths(&self) -> Vec<PathBuf> {
        if !self.data.is_empty() {
            return self.data.clone();
        }
        // 저장소 루트 또는 rust/ 에서 실행해도 기본 CSV 를 찾는다
        [
            "data/korealotto_1224V_CSV2.csv",
            "../data/korealotto_1224V_CSV2.csv",
        ]
        .iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .take(1)
        .collect()
    }

    fn config(&self) -> Result<AppConfig> {
        let mut c = match &self.config {
            Some(p) => {
                let mut base = serde_json::to_value(AppConfig::from_env())?;
                let over: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p)?)?;
                for (k, v) in over.as_object().into_iter().flatten() {
                    base[k] = v.clone();
                }
                let mut c: AppConfig = serde_json::from_value(base)?;
                c.hf_token = AppConfig::from_env().hf_token;
                c
            }
            None => AppConfig::from_env(),
        };
        macro_rules! set {
            ($f:ident, $v:expr) => {
                if let Some(v) = $v.clone() {
                    c.$f = v;
                }
            };
        }
        set!(target_round, self.target);
        set!(n_sets, self.sets);
        set!(candidate_samples, self.samples);
        set!(backtest_window, self.backtest);
        set!(max_overlap, self.max_overlap);
        set!(seed, self.seed);
        set!(output_dir, self.outdir);
        set!(llm_provider, self.provider);
        set!(hf_router_model, self.hf_model);
        set!(claude_model, self.claude_model);
        if self.no_optimize {
            c.optimize = false;
        }
        Ok(c)
    }

    fn options(&self, save: bool) -> HarnessOptions {
        HarnessOptions {
            data_paths: self.data_paths(),
            include_llm: self.llm,
            null_sims: self.null_sims,
            save,
        }
    }
}

fn progress(m: &str) {
    eprintln!("  · {m}");
}

fn main() -> Result<()> {
    load_dotenv(std::path::Path::new(".env"));
    load_dotenv(std::path::Path::new("../.env"));
    let cli = Cli::parse();
    let cmd = cli.cmd.unwrap_or(Cmd::Run(cli.run.clone()));
    let threads = match &cmd {
        Cmd::Run(a) | Cmd::Backtest(a) | Cmd::CheckData(a) | Cmd::Bench(a) => a.threads,
        Cmd::NullTest { run, .. } | Cmd::Serve { run, .. } | Cmd::Quantum { run, .. } => {
            run.threads
        }
        Cmd::Models => None,
    };
    if let Some(t) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .ok();
    }

    match cmd {
        Cmd::Run(a) => {
            let cfg = a.config()?;
            let mut run = run_harness(cfg.clone(), &a.options(true), &progress);
            if a.apply_ai {
                let sugg = run
                    .llm
                    .as_ref()
                    .map(|l| l["suggestions"].clone())
                    .unwrap_or_default();
                if sugg.as_object().is_some_and(|o| !o.is_empty()) {
                    eprintln!("\n=== AI 자문 제안 적용 후 재실행: {sugg} ===");
                    if !a.json {
                        print!("{}", output::console_summary(&run));
                    }
                    let mut cfg2 = run.cfg.clone();
                    apply_suggestions(&mut cfg2, &sugg);
                    cfg2.output_dir = format!("{}/ai_applied", cfg.output_dir);
                    run = run_harness(cfg2, &a.options(true), &progress);
                } else {
                    eprintln!("(적용할 AI 자문 제안 없음: --llm 과 사용 가능한 공급자가 필요)");
                }
            }
            if a.json {
                println!("{}", serde_json::to_string_pretty(&run.report())?);
            } else {
                print!("{}", output::console_summary(&run));
                if let Some(p) = run.paths.as_object() {
                    if let Some(dir) = p.get("prediction_result").and_then(|v| v.as_str()) {
                        println!(
                            "\n산출물: {}",
                            std::path::Path::new(dir).parent().unwrap().display()
                        );
                    }
                }
            }
        }
        Cmd::Backtest(a) => {
            let cfg = a.config()?;
            let owned = a.data_paths();
            let refs: Vec<&std::path::Path> = owned.iter().map(|p| p.as_path()).collect();
            let draws = data::load_history(&refs)?;
            let cache = optimizer::collect_fold_scores(
                &draws,
                &strategies::default_strategies(),
                engine::backtest_start_index(&draws, &cfg),
            );
            let mut rep = optimizer::strategy_report(&cache);
            rep.sort_by(|x, y| y.ll_edge.total_cmp(&x.ll_edge));
            if a.json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                println!(
                    "walk-forward {}개 fold ({}~{}회), 무작위 기대 적중 0.800",
                    cache.folds(),
                    cache.rounds[0],
                    cache.rounds.last().unwrap()
                );
                println!(
                    "{:<18} {:>6} {:>8} {:>7} {:>7} {:>9} {:>7} {:>8} {:>8}",
                    "strategy", "folds", "hits", "≥2", "≥3", "ll_edge", "z", "p", "p_bonf"
                );
                for r in rep {
                    println!(
                        "{:<18} {:>6} {:>8.3} {:>7.3} {:>7.3} {:>+9.4} {:>+7.2} {:>8.3} {:>8.3}",
                        r.strategy,
                        r.folds,
                        r.mean_hits,
                        r.hit_ge_2_rate,
                        r.hit_ge_3_rate,
                        r.ll_edge,
                        r.z_score,
                        r.p_value,
                        r.p_bonferroni
                    );
                }
            }
        }
        Cmd::NullTest { run: a, sims } => {
            let cfg = a.config()?;
            let owned = a.data_paths();
            let refs: Vec<&std::path::Path> = owned.iter().map(|p| p.as_path()).collect();
            let draws = data::load_history(&refs)?;
            let n = nulltest::null_calibration(&draws, &cfg, sims, &progress);
            if a.json {
                println!("{}", serde_json::to_string_pretty(&n)?);
            } else {
                println!("\n[영가설 보정] {}", n.interpretation);
                println!("시뮬레이션 {}개, {:.1}s", n.sims, n.elapsed_ms / 1000.0);
                for (name, d) in [
                    ("holdout edge", &n.holdout_edge),
                    ("holdout 적중", &n.holdout_hits),
                    ("최소 전략 p", &n.min_strategy_p),
                ] {
                    println!(
                        "  {:<12} 실제 {:>+9.4} | null 평균 {:>+9.4} sd {:.4} | 5%~95% {:+.4}~{:+.4} | 경험적 p={:.3}",
                        name, d.real, d.null_mean, d.null_sd, d.null_p05, d.null_p95, d.empirical_p
                    );
                }
            }
        }
        Cmd::Serve { run: a, host, port } => {
            let cfg = a.config()?;
            server::serve(&host, port, cfg, a.data_paths())?;
        }
        Cmd::CheckData(a) => {
            let owned = a.data_paths();
            let refs: Vec<&std::path::Path> = owned.iter().map(|p| p.as_path()).collect();
            let d = data::load_history(&refs)?;
            let miss = data::missing_rounds(&d);
            println!(
                "회차 {}~{} / {}개 / 누락 {}개 {:?}",
                d[0].round,
                d.last().unwrap().round,
                d.len(),
                miss.len(),
                &miss[..miss.len().min(20)]
            );
            for x in d.iter().rev().take(5) {
                println!("  {}회 {}  {:?} + {}", x.round, x.date, x.numbers, x.bonus);
            }
        }
        Cmd::Models => {
            println!("[Providers]");
            for (k, v) in PROVIDERS {
                println!("  {k:<11} {v}");
            }
            println!("[HF presets]\n  {}", HF_MODEL_PRESETS.join("\n  "));
            println!(
                "[Claude CLI presets]\n  {}",
                CLAUDE_MODEL_PRESETS.join("\n  ")
            );
            let cfg = AppConfig::from_env();
            println!(
                "[Claude CLI detect] {}",
                detect_claude_cli(&cfg.claude_cli_path)
            );
            println!(
                "[HF token] {}",
                if cfg.hf_token.is_empty() {
                    "미설정"
                } else {
                    "설정됨"
                }
            );
            if let Some(c) = get_llm_client(&cfg) {
                println!(
                    "[현재 공급자] {} / {} (사용 가능: {})",
                    c.provider(),
                    c.model_label(),
                    c.available()
                );
            }
        }
        Cmd::Quantum {
            run: a,
            sqa_reads,
            qaoa_qubits,
            qaoa_layers,
            grover_qubits,
            walk_forward,
        } => {
            let cfg = a.config()?;
            let owned = a.data_paths();
            let refs: Vec<&std::path::Path> = owned.iter().map(|p| p.as_path()).collect();
            let draws = data::load_history(&refs)?;
            let target = if cfg.target_round > 0 {
                cfg.target_round
            } else {
                draws.last().unwrap().round + 1
            };
            let o = quantum::QuantumOpts {
                seed: cfg.seed,
                sqa_reads,
                qaoa_qubits: qaoa_qubits.clamp(8, 20),
                qaoa_layers: qaoa_layers.clamp(1, 8),
                grover_qubits: grover_qubits.clamp(6, 20),
                n_sets: cfg.n_sets,
                max_overlap: cfg.max_overlap,
                walk_forward_folds: walk_forward
                    .min(draws.len().saturating_sub(cfg.min_train_rounds)),
            };
            let r = quantum::run_quantum(&draws, target, &o, &progress);
            std::fs::create_dir_all(&cfg.output_dir)?;
            let path = std::path::Path::new(&cfg.output_dir).join("quantum_result.json");
            std::fs::write(&path, serde_json::to_string_pretty(&r)?)?;
            if a.json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                print!("{}", output::quantum_summary(&r));
                println!("\n산출물: {}", path.display());
            }
        }
        Cmd::Bench(a) => {
            let cfg = a.config()?;
            let t = std::time::Instant::now();
            let run = run_harness(cfg, &a.options(false), &|_| {});
            println!(
                "총 {:.1} ms (스레드 {})",
                t.elapsed().as_secs_f64() * 1000.0,
                rayon::current_num_threads()
            );
            for r in &run.agent_results {
                println!("  {:<18} {:>9.1} ms", r.name, r.elapsed_ms);
            }
            if let Some(p) = &run.pipeline {
                println!(
                    "  파이프라인 세부: {}",
                    serde_json::Value::Object(p.timings_ms.clone())
                );
            }
        }
    }
    Ok(())
}
