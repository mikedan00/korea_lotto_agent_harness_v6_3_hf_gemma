//! 단일 바이너리 웹 대시보드 + JSON API (tiny_http). 브라우저에서 설정·모델 선택·실행·AI 자문 적용·데이터 업로드.
//!
//! GET  /               대시보드 (assets/dashboard.html 내장)
//! GET  /api/meta       기본 설정, 공급자/모델 프리셋, Claude CLI 감지, 데이터 요약
//! POST /api/run        {config 필드..., "llm": bool, "null_sims": n} → 실행 결과 JSON
//! POST /api/upload     ?name=파일명 (본문=파일 바이트) → 데이터에 병합
//! POST /api/test-llm   {llm_provider, hf_router_model, claude_model} → 연결 테스트

use crate::config::AppConfig;
use crate::data;
use crate::harness::{run_harness, HarnessOptions, HarnessRun};
use crate::llm::{
    detect_claude_cli, get_llm_client, CLAUDE_MODEL_PRESETS, HF_MODEL_PRESETS, PROVIDERS,
};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tiny_http::{Header, Method, Request, Response, Server};

const DASHBOARD: &str = include_str!("../assets/dashboard.html");

struct State {
    cfg: AppConfig,
    data_paths: Vec<PathBuf>,
}

fn json_resp(v: &Value, code: u16) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(serde_json::to_vec(v).unwrap())
        .with_status_code(code)
        .with_header(Header::from_bytes("Content-Type", "application/json; charset=utf-8").unwrap())
}

fn data_summary(paths: &[PathBuf]) -> Value {
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();
    match data::load_history(&refs) {
        Ok(d) => json!({
            "ok": true, "files": paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "round_min": d[0].round, "round_max": d.last().unwrap().round, "rows": d.len(),
            "missing": data::missing_rounds(&d).len(),
            "recent": d.iter().rev().take(5).map(|x| json!({"round": x.round, "date": x.date, "numbers": x.numbers, "bonus": x.bonus})).collect::<Vec<_>>(),
        }),
        Err(e) => json!({"ok": false, "error": format!("{e:#}")}),
    }
}

/// UI 용 결과: 후보는 상위 100개, 백테스트 상세는 제외.
pub fn ui_payload(run: &HarnessRun) -> Value {
    let mut v = run.report();
    if let Some(p) = &run.pipeline {
        v["target_round"] = json!(p.target_round);
        v["data_rounds"] = json!(p.data_rounds);
        v["final_set_details"] = json!(p.final_set_details);
        v["backtest_summary"] = json!(p.backtest_summary);
        v["number_scores"] = json!(p.number_scores);
        v["strategy_names"] = json!(p.strategy_names);
        v["filters"] = json!(p.filters);
        v["candidate_count"] = json!(p.candidate_count);
        v["top_candidates"] = json!(p.candidates.iter().take(100).collect::<Vec<_>>());
        v["timings_ms"] = json!(p.timings_ms);
    }
    if let Some(n) = &run.null {
        v["null_samples"] = json!(n.samples);
    }
    v["paths"] = run.paths.clone();
    v
}

fn merged_config(base: &AppConfig, body: &Value) -> Result<AppConfig> {
    let mut b = serde_json::to_value(base)?;
    for (k, val) in body.as_object().into_iter().flatten() {
        if b.get(k).is_some() && k != "output_dir" && k != "claude_cli_path" {
            b[k] = val.clone();
        }
    }
    let mut c: AppConfig = serde_json::from_value(b)?;
    c.hf_token = base.hf_token.clone();
    c.output_dir = base.output_dir.clone();
    c.claude_cli_path = base.claude_cli_path.clone();
    Ok(c)
}

fn read_body(req: &mut Request, limit: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    req.as_reader()
        .take(limit as u64 + 1)
        .read_to_end(&mut buf)?;
    if buf.len() > limit {
        return Err(anyhow!("본문이 너무 큽니다 (> {limit} bytes)"));
    }
    Ok(buf)
}

fn handle(req: &mut Request, st: &Arc<Mutex<State>>) -> Result<Value> {
    let url = req.url().to_string();
    let (path, query) = url.split_once('?').unwrap_or((&url, ""));
    match (req.method().clone(), path) {
        (Method::Get, "/api/meta") => {
            let s = st.lock().unwrap();
            Ok(json!({
                "version": env!("CARGO_PKG_VERSION"),
                "config": s.cfg,
                "providers": PROVIDERS.iter().map(|(k, v)| json!({"id": k, "label": v})).collect::<Vec<_>>(),
                "hf_presets": HF_MODEL_PRESETS, "claude_presets": CLAUDE_MODEL_PRESETS,
                "claude_cli": detect_claude_cli(&s.cfg.claude_cli_path),
                "hf_token_set": !s.cfg.hf_token.is_empty(),
                "threads": rayon::current_num_threads(),
                "data": data_summary(&s.data_paths),
            }))
        }
        (Method::Post, "/api/run") => {
            let body: Value =
                serde_json::from_slice(&read_body(req, 1 << 20)?).unwrap_or(json!({}));
            let (cfg, paths) = {
                let s = st.lock().unwrap();
                (merged_config(&s.cfg, &body)?, s.data_paths.clone())
            };
            let opts = HarnessOptions {
                data_paths: paths,
                include_llm: body["llm"].as_bool().unwrap_or(false),
                null_sims: body["null_sims"].as_u64().unwrap_or(0).min(2000) as usize,
                save: true,
            };
            let t = std::time::Instant::now();
            let run = run_harness(cfg, &opts, &|m| eprintln!("  · {m}"));
            let mut v = ui_payload(&run);
            v["elapsed_ms"] = json!(t.elapsed().as_secs_f64() * 1000.0);
            Ok(v)
        }
        (Method::Post, "/api/upload") => {
            let name = query
                .split('&')
                .find_map(|kv| kv.strip_prefix("name="))
                .unwrap_or("upload.csv")
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("upload.csv")
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || "._-".contains(*c))
                .collect::<String>();
            let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
            if !["csv", "xls", "html", "htm"].contains(&ext.as_str()) {
                return Err(anyhow!("CSV 또는 XLS(HTML 표) 파일만 업로드할 수 있습니다"));
            }
            let bytes = read_body(req, 20 << 20)?;
            let mut s = st.lock().unwrap();
            let dir = PathBuf::from(&s.cfg.output_dir).join("uploads");
            std::fs::create_dir_all(&dir)?;
            let path = dir.join(&name);
            std::fs::write(&path, &bytes)?;
            let parsed = data::load_any(&path)?;
            if parsed.is_empty() {
                return Err(anyhow!("유효한 회차를 찾지 못했습니다"));
            }
            if ext == "csv" {
                // CSV 는 기본 이력을 대체, XLS 는 병합 (Colab 판과 같은 규칙)
                s.data_paths
                    .retain(|p| p.extension().map(|e| e != "csv").unwrap_or(true));
            }
            s.data_paths.retain(|p| p != &path);
            s.data_paths.push(path);
            Ok(
                json!({"ok": true, "parsed_rows": parsed.len(), "data": data_summary(&s.data_paths)}),
            )
        }
        (Method::Post, "/api/test-llm") => {
            let body: Value =
                serde_json::from_slice(&read_body(req, 1 << 16)?).unwrap_or(json!({}));
            let cfg = merged_config(&st.lock().unwrap().cfg, &body)?;
            let Some(c) = get_llm_client(&cfg) else {
                return Ok(json!({"ok": false, "error": "공급자 none"}));
            };
            if !c.available() {
                return Ok(json!({"ok": false, "error": c.unavailable_reason()}));
            }
            Ok(serde_json::to_value(c.test_connection())?)
        }
        _ => Err(anyhow!("not found: {path}")),
    }
}

pub fn serve(host: &str, port: u16, cfg: AppConfig, data_paths: Vec<PathBuf>) -> Result<()> {
    let server = Server::http((host, port)).map_err(|e| anyhow!("서버 시작 실패: {e}"))?;
    eprintln!("Lotto Harness 대시보드: http://{host}:{port}  (Ctrl+C 로 종료)");
    let st = Arc::new(Mutex::new(State { cfg, data_paths }));
    let server = Arc::new(server);
    let workers: Vec<_> = (0..4)
        .map(|_| {
            let (server, st) = (server.clone(), st.clone());
            std::thread::spawn(move || {
                for mut req in server.incoming_requests() {
                    let resp = if req.url() == "/" || req.url().starts_with("/?") {
                        Response::from_string(DASHBOARD).with_header(
                            Header::from_bytes("Content-Type", "text/html; charset=utf-8").unwrap(),
                        )
                    } else {
                        match handle(&mut req, &st) {
                            Ok(v) => json_resp(&v, 200),
                            Err(e) => json_resp(
                                &json!({"ok": false, "error": format!("{e:#}")}),
                                if e.to_string().starts_with("not found") {
                                    404
                                } else {
                                    400
                                },
                            ),
                        }
                    };
                    let _ = req.respond(resp);
                }
            })
        })
        .collect();
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}
