//! 실행 설정. 기본값은 Python `AppConfig` 와 같고, `.env` / 환경변수에서 LLM 설정을 읽는다.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ScoreWeights {
    pub prob: f64,
    pub pair: f64,
    pub typical: f64,
    pub prime: f64,
}

impl Default for ScoreWeights {
    fn default() -> Self {
        Self {
            prob: 1.0,
            pair: 0.25,
            typical: 0.35,
            prime: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub target_round: i64,
    pub n_sets: usize,
    pub candidate_samples: usize,
    pub backtest_window: usize,
    pub min_train_rounds: usize,
    pub seed: u64,
    pub max_overlap: usize,
    pub sum_min: i64,
    pub sum_max: i64,
    pub output_dir: String,

    pub optimize: bool,
    pub tune_ratio: f64,
    pub opt_random: usize,
    pub opt_refine: usize,
    pub use_learned_filters: bool,
    pub filter_coverage: f64,
    pub explore_temperature: f64,
    pub coverage_weight: f64,
    pub score_weights: ScoreWeights,

    pub llm_provider: String,
    pub claude_model: String,
    pub claude_cli_path: String,
    pub claude_timeout: u64,
    #[serde(skip_serializing)]
    pub hf_token: String,
    pub hf_router_model: String,
    pub hf_model_candidates: String,
    pub hf_max_tokens: u32,
    pub hf_temperature: f64,
    pub hf_timeout_read: u64,
    pub hf_max_retries: u32,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            target_round: 0,
            n_sets: 2,
            candidate_samples: 12000,
            backtest_window: 180,
            min_train_rounds: 200,
            seed: 20260530,
            max_overlap: 2,
            sum_min: 98,
            sum_max: 177,
            output_dir: "outputs_rust".into(),
            optimize: true,
            tune_ratio: 0.7,
            opt_random: 300,
            opt_refine: 200,
            use_learned_filters: true,
            filter_coverage: 0.95,
            explore_temperature: 0.35,
            coverage_weight: 0.3,
            score_weights: ScoreWeights::default(),
            llm_provider: "hf_api".into(),
            claude_model: "sonnet".into(),
            claude_cli_path: "claude".into(),
            claude_timeout: 240,
            hf_token: String::new(),
            hf_router_model: "google/gemma-4-26B-A4B-it:deepinfra".into(),
            hf_model_candidates: "google/gemma-4-26B-A4B-it:deepinfra,google/gemma-4-26B-A4B-it:novita,google/gemma-4-31B-it:deepinfra,google/gemma-4-31B-it:together,Qwen/Qwen3.5-9B:together,Qwen/Qwen2.5-7B-Instruct:together".into(),
            hf_max_tokens: 1400,
            hf_temperature: 0.2,
            hf_timeout_read: 120,
            hf_max_retries: 3,
        }
    }
}

/// 아주 단순한 `.env` 로더: KEY=VALUE 줄만, 이미 설정된 환경변수는 덮어쓰지 않는다.
pub fn load_dotenv(path: &Path) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let k = k.trim();
            let v = v.split(" #").next().unwrap_or("").trim().trim_matches('"');
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
    }
}

fn env(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

impl AppConfig {
    pub fn from_env() -> Self {
        let mut c = Self::default();
        if let Some(v) = env("LLM_PROVIDER").or_else(|| env("LLM_ENGINE")) {
            c.llm_provider = v;
        }
        if let Some(v) = env("CLAUDE_MODEL") {
            c.claude_model = v;
        }
        if let Some(v) = env("CLAUDE_CLI_PATH") {
            c.claude_cli_path = v;
        }
        if let Some(v) = env("CLAUDE_TIMEOUT").and_then(|v| v.parse::<f64>().ok()) {
            c.claude_timeout = v as u64;
        }
        if let Some(v) = env("HF_TOKEN") {
            c.hf_token = v;
        }
        if let Some(v) = env("HF_ROUTER_MODEL").or_else(|| env("HF_MODEL_ID")) {
            c.hf_router_model = v;
        }
        if let Some(v) = env("HF_MODEL_CANDIDATES") {
            c.hf_model_candidates = v;
        }
        if let Some(v) = env("HF_MAX_TOKENS").and_then(|v| v.parse::<f64>().ok()) {
            c.hf_max_tokens = v as u32;
        }
        if let Some(v) = env("HF_TEMPERATURE").and_then(|v| v.parse().ok()) {
            c.hf_temperature = v;
        }
        if let Some(v) = env("HF_TIMEOUT_READ").and_then(|v| v.parse::<f64>().ok()) {
            c.hf_timeout_read = v as u64;
        }
        if let Some(v) = env("HF_MAX_RETRIES").and_then(|v| v.parse::<f64>().ok()) {
            c.hf_max_retries = v as u32;
        }
        c
    }

    /// 주 모델 + fallback 후보 (중복 제거, 순서 유지).
    pub fn model_candidates(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for m in std::iter::once(self.hf_router_model.as_str())
            .chain(self.hf_model_candidates.split(','))
        {
            let m = m.trim();
            if !m.is_empty() && !out.iter().any(|x| x == m) {
                out.push(m.to_string());
            }
        }
        out
    }
}
