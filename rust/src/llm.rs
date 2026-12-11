//! LLM 공급자 계층.
//! - hf_api     : Hugging Face Router (OpenAI 호환 Chat Completions)
//! - claude_cli : 로컬 Claude Code CLI(`claude -p`)를 하위 프로세스로 호출 (도구 비활성화)
//! - none       : LLM 미사용

use crate::config::AppConfig;
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const PROVIDERS: [(&str, &str); 3] = [
    ("hf_api", "Hugging Face Router"),
    ("claude_cli", "Claude Code CLI (로컬)"),
    ("none", "LLM 사용 안 함"),
];

pub const HF_MODEL_PRESETS: [&str; 8] = [
    "google/gemma-4-26B-A4B-it:deepinfra",
    "google/gemma-4-26B-A4B-it:novita",
    "google/gemma-4-31B-it:deepinfra",
    "google/gemma-4-31B-it:together",
    "Qwen/Qwen3.5-9B:together",
    "Qwen/Qwen2.5-7B-Instruct:together",
    "meta-llama/Llama-3.3-70B-Instruct:together",
    "deepseek-ai/DeepSeek-V3:together",
];

pub const CLAUDE_MODEL_PRESETS: [&str; 8] = [
    "sonnet",
    "opus",
    "haiku",
    "fable",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
];

pub const SYSTEM_GUARD: &str =
    "You are a rigorous statistical research assistant for Korean Lotto 6/45. \
Never claim guaranteed wins or inflated probabilities. Every 6-number combination has the same \
1-in-8,145,060 jackpot probability in a fair draw. Answer in Korean.";

#[derive(Debug, Clone, Default, Serialize)]
pub struct ChatResult {
    pub ok: bool,
    pub model: String,
    pub content: String,
    pub error: Option<String>,
    pub cost_usd: Option<f64>,
}

impl ChatResult {
    fn err(e: impl Into<String>) -> Self {
        Self {
            ok: false,
            error: Some(e.into()),
            ..Default::default()
        }
    }
}

pub trait LlmClient: Send + Sync {
    fn provider(&self) -> &'static str;
    fn model_label(&self) -> String;
    fn available(&self) -> bool;
    fn unavailable_reason(&self) -> String;
    fn chat(&self, system: &str, user: &str) -> ChatResult;
    fn test_connection(&self) -> ChatResult {
        self.chat(
            "You are a concise assistant.",
            "연결 테스트입니다. 한국어로 '연결 성공'이라고만 답하세요.",
        )
    }
}

// ---------------------------------------------------------------------------
// Hugging Face Router
// ---------------------------------------------------------------------------

pub struct HfRouterClient {
    cfg: AppConfig,
    url: String,
}

impl HfRouterClient {
    pub fn new(cfg: &AppConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            url: "https://router.huggingface.co/v1/chat/completions".into(),
        }
    }

    fn agent(&self) -> ureq::Agent {
        let mut b = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(Duration::from_secs(self.cfg.hf_timeout_read));
        if let Some(p) = std::env::var("HTTPS_PROXY")
            .ok()
            .or_else(|| std::env::var("https_proxy").ok())
        {
            if let Ok(proxy) = ureq::Proxy::new(p) {
                b = b.proxy(proxy);
            }
        }
        b.build()
    }

    fn post(&self, model: &str, system: &str, user: &str) -> Result<ChatResult, String> {
        let body = json!({
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.cfg.hf_temperature,
            "max_tokens": self.cfg.hf_max_tokens,
            "stream": false,
        });
        let resp = self
            .agent()
            .post(&self.url)
            .set("Authorization", &format!("Bearer {}", self.cfg.hf_token))
            .send_json(body);
        match resp {
            Ok(r) => {
                let v: Value = r.into_json().map_err(|e| e.to_string())?;
                let content = v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                Ok(ChatResult {
                    ok: true,
                    model: model.into(),
                    content,
                    ..Default::default()
                })
            }
            Err(ureq::Error::Status(code, r)) => {
                let t: String = r
                    .into_string()
                    .unwrap_or_default()
                    .chars()
                    .take(1000)
                    .collect();
                Err(format!("HTTP {code}: {t}"))
            }
            Err(e) => Err(e.to_string()),
        }
    }
}

impl LlmClient for HfRouterClient {
    fn provider(&self) -> &'static str {
        "hf_api"
    }
    fn model_label(&self) -> String {
        self.cfg.hf_router_model.clone()
    }
    fn available(&self) -> bool {
        !self.cfg.hf_token.is_empty()
    }
    fn unavailable_reason(&self) -> String {
        "HF_TOKEN 미설정".into()
    }
    fn chat(&self, system: &str, user: &str) -> ChatResult {
        if !self.available() {
            return ChatResult::err("HF_TOKEN 이 설정되지 않았습니다.");
        }
        let mut last = String::new();
        for model in self.cfg.model_candidates() {
            for attempt in 0..self.cfg.hf_max_retries.max(1) {
                match self.post(&model, system, user) {
                    Ok(r) => return r,
                    Err(e) => {
                        last = format!("{model}: {e}");
                        std::thread::sleep(Duration::from_millis(800 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        ChatResult::err(if last.is_empty() {
            "LLM 호출 실패".into()
        } else {
            last
        })
    }
}

// ---------------------------------------------------------------------------
// Claude Code CLI
// ---------------------------------------------------------------------------

/// PATH 에서 실행 파일을 찾는다 (Windows 의 .cmd/.exe 포함).
pub fn which(name: &str) -> Option<std::path::PathBuf> {
    let p = std::path::Path::new(name);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or(".EXE;.CMD;.BAT".into())
            .split(';')
            .map(|s| s.to_lowercase())
            .collect()
    } else {
        vec![String::new()]
    };
    std::env::split_paths(&std::env::var_os("PATH")?).find_map(|dir| {
        exts.iter()
            .map(|e| dir.join(format!("{name}{e}")))
            .find(|c| c.is_file())
    })
}

pub fn detect_claude_cli(path: &str) -> Value {
    let Some(exe) = which(path) else {
        return json!({"found": false, "path": null, "version": null});
    };
    let version = Command::new(&exe).arg("--version").output().ok().map(|o| {
        String::from_utf8_lossy(if o.stdout.is_empty() {
            &o.stderr
        } else {
            &o.stdout
        })
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string()
    });
    json!({"found": true, "path": exe.display().to_string(), "version": version})
}

pub struct ClaudeCliClient {
    cfg: AppConfig,
    exe: Option<std::path::PathBuf>,
}

impl ClaudeCliClient {
    pub fn new(cfg: &AppConfig) -> Self {
        Self {
            cfg: cfg.clone(),
            exe: which(&cfg.claude_cli_path),
        }
    }

    pub fn command_args(&self, system: &str, minimal: bool) -> Vec<String> {
        let mut a: Vec<String> = [
            "-p",
            "--model",
            &self.cfg.claude_model,
            "--output-format",
            "json",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        if !minimal {
            a.extend([
                "--tools".into(),
                String::new(),
                "--no-session-persistence".into(),
                "--system-prompt".into(),
                system.into(),
            ]);
        }
        a
    }

    /// stdin 으로 프롬프트 전달, 타임아웃 시 프로세스 종료.
    fn run(&self, args: &[String], stdin: &str) -> Result<(String, String, i32), String> {
        let exe = self.exe.as_ref().ok_or("claude 실행 파일 없음")?;
        let mut child = Command::new(exe)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Claude CLI 실행 오류: {e}"))?;
        let mut sin = child.stdin.take().unwrap();
        let input = stdin.to_string();
        let writer = std::thread::spawn(move || {
            let _ = sin.write_all(input.as_bytes());
        });
        let mut out = child.stdout.take().unwrap();
        let mut err = child.stderr.take().unwrap();
        let ro = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = out.read_to_string(&mut s);
            s
        });
        let re = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = err.read_to_string(&mut s);
            s
        });
        let deadline = Instant::now() + Duration::from_secs(self.cfg.claude_timeout);
        let status = loop {
            if let Some(st) = child.try_wait().map_err(|e| e.to_string())? {
                break st;
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                return Err(format!("Claude CLI 타임아웃({}s)", self.cfg.claude_timeout));
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let _ = writer.join();
        Ok((
            ro.join().unwrap_or_default(),
            re.join().unwrap_or_default(),
            status.code().unwrap_or(-1),
        ))
    }
}

pub fn parse_claude_json(stdout: &str, stderr: &str, code: i32, model: &str) -> ChatResult {
    let Ok(data) = serde_json::from_str::<Value>(stdout) else {
        if code == 0 && !stdout.trim().is_empty() {
            return ChatResult {
                ok: true,
                model: model.into(),
                content: stdout.trim().into(),
                ..Default::default()
            };
        }
        let msg: String = (if stderr.is_empty() { stdout } else { stderr })
            .chars()
            .take(1000)
            .collect();
        return ChatResult::err(format!("Claude CLI 오류(code={code}): {msg}"));
    };
    if data["is_error"].as_bool().unwrap_or(false) || code != 0 {
        let msg = data["result"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| stderr.to_string());
        return ChatResult::err(format!(
            "Claude CLI 오류: {}",
            msg.chars().take(1000).collect::<String>()
        ));
    }
    ChatResult {
        ok: true,
        model: model.into(),
        content: data["result"].as_str().unwrap_or("").into(),
        error: None,
        cost_usd: data["total_cost_usd"].as_f64(),
    }
}

impl LlmClient for ClaudeCliClient {
    fn provider(&self) -> &'static str {
        "claude_cli"
    }
    fn model_label(&self) -> String {
        self.cfg.claude_model.clone()
    }
    fn available(&self) -> bool {
        self.exe.is_some()
    }
    fn unavailable_reason(&self) -> String {
        format!(
            "Claude Code CLI({}) 미설치/PATH 없음",
            self.cfg.claude_cli_path
        )
    }
    fn chat(&self, system: &str, user: &str) -> ChatResult {
        if !self.available() {
            return ChatResult::err(format!(
                "Claude Code CLI({})를 찾을 수 없습니다. `npm i -g @anthropic-ai/claude-code` 후 `claude` 로그인 필요.",
                self.cfg.claude_cli_path
            ));
        }
        let mut r = self.run(&self.command_args(system, false), user);
        if let Ok((_, ref e, c)) = r {
            if c != 0 && e.to_lowercase().contains("unknown option") {
                // 구버전 CLI 호환: 최소 옵션 + system 지시를 본문 앞에 포함
                r = self.run(
                    &self.command_args(system, true),
                    &format!("{system}\n\n{user}"),
                );
            }
        }
        match r {
            Ok((o, e, c)) => parse_claude_json(&o, &e, c, &self.cfg.claude_model),
            Err(e) => ChatResult::err(e),
        }
    }
}

pub fn get_llm_client(cfg: &AppConfig) -> Option<Box<dyn LlmClient>> {
    match cfg.llm_provider.as_str() {
        "claude_cli" => Some(Box::new(ClaudeCliClient::new(cfg))),
        "hf_api" => Some(Box::new(HfRouterClient::new(cfg))),
        _ => None,
    }
}

/// LLM 응답에서 첫 JSON 객체를 추출 (```json 코드블록 포함).
pub fn extract_json(text: &str) -> Option<Value> {
    for (i, ch) in text.char_indices() {
        if ch != '{' {
            continue;
        }
        let mut it = serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>();
        if let Some(Ok(v)) = it.next() {
            if v.is_object() {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_json_from_fenced() {
        let t = "설명\n```json\n{\"verdict\": \"revise\", \"x\": {\"y\": 1}}\n```\n끝";
        assert_eq!(extract_json(t).unwrap()["verdict"], "revise");
        assert!(extract_json("no json {here").is_none());
    }

    #[test]
    fn claude_args_and_parse() {
        let mut cfg = AppConfig::default();
        cfg.claude_model = "opus".into();
        let c = ClaudeCliClient::new(&cfg);
        let a = c.command_args("SYS", false);
        assert_eq!(
            &a[..5],
            &["-p", "--model", "opus", "--output-format", "json"]
        );
        assert_eq!(a[5], "--tools");
        assert_eq!(a[6], "");
        assert_eq!(a.last().unwrap(), "SYS");
        let r = parse_claude_json(
            r#"{"result":"안녕","total_cost_usd":0.01,"is_error":false}"#,
            "",
            0,
            "opus",
        );
        assert!(r.ok && r.content == "안녕" && r.cost_usd == Some(0.01));
        assert!(!parse_claude_json(r#"{"is_error":true,"result":"bad"}"#, "", 1, "x").ok);
    }
}
