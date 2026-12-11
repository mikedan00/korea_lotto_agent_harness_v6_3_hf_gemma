# Lotto Harness — Rust 엔진 (v7.1)

Python v7.0 엔진 전체(14개 전략, walk-forward 앙상블 최적화, holdout 검증, 학습형 구조 필터, 후보 생성,
통계 감사, AI 리뷰 보드)를 Rust로 옮긴 **단일 실행 파일**입니다. 웹 대시보드가 바이너리 안에 들어 있습니다.
Rust 판에서 새로 추가한 기능은 **영가설 보정(null calibration)** 입니다.

> 공정추첨에서 모든 6개 조합의 1등 확률은 1/8,145,060 으로 같습니다. 이 엔진도 "예측률을 높였다"고 주장하지 않고,
> 각 전략이 무작위보다 나은지 측정합니다. 1~1224회 데이터 기준 판정은 `no_evidence_of_edge` 입니다.

## 빠른 시작

```bash
# Rust 설치: https://rustup.rs (Windows 는 rustup-init.exe)
cd rust
cargo build --release              # target/release/lotto(.exe)
cd ..
rust/target/release/lotto          # 저장소 루트에서 실행하면 data/ 의 기본 CSV 를 자동 사용
rust/target/release/lotto serve    # 브라우저에서 http://127.0.0.1:8787
```

Windows PowerShell 에서는 `rust\target\release\lotto.exe` 로 실행합니다.
VS Code 에서는 `터미널 → 작업 실행` 의 **Rust: …** 작업을 쓰면 됩니다(rust-analyzer 확장 권장).

## 명령

| 명령 | 하는 일 |
|---|---|
| `lotto` 또는 `lotto run` | 전체 하네스 실행 → 콘솔 요약 + `outputs_rust/` 저장 |
| `lotto run --llm --provider claude_cli --claude-model sonnet` | Claude Code CLI 로 AI 리뷰 보드(분석가 → 비평가 → 자문) |
| `lotto run --llm --provider hf_api --hf-model "Qwen/Qwen3.5-9B:together"` | Hugging Face Router 로 AI 리뷰 |
| `lotto run --llm --apply-ai` | AI 자문 제안(허용 범위로 클램프)을 적용해 한 번 더 실행 → `outputs_rust/ai_applied/` |
| `lotto run --null-sims 300` | 영가설 보정을 감사에 포함 |
| `lotto null-test --sims 500` | 영가설 보정만 실행 |
| `lotto backtest` | 전략별 walk-forward 백테스트 표 |
| `lotto serve --port 8787` | 웹 대시보드 + JSON API |
| `lotto quantum` | 양자 계산 방식(QUBO 전수 검증 · 양자 어닐링 · QAOA · Grover 최소값 탐색) + walk-forward 검증 → `quantum_result.json` |
| `lotto check-data --data 새파일.xls` | 데이터 점검 (회차 범위, 누락 회차, 최근 회차) |
| `lotto models` | 공급자/모델 프리셋, Claude CLI 감지, HF 토큰 설정 여부 |
| `lotto bench` | 단계별 실행 시간 |

공통 옵션: `--data 파일` (여러 번 지정 시 회차 기준 병합, 뒤 파일 우선 · CSV 는 UTF-8/CP949 자동 판별 · `.xls` 는 LottoSpecial HTML 표),
`--target`, `--sets`, `--samples`, `--backtest`, `--max-overlap`, `--seed`, `--outdir`, `--no-optimize`, `--config 설정.json`,
`--json`(콘솔 요약 대신 report JSON), `--threads N`.

LLM 설정은 저장소 루트의 `.env`(Python 판과 같은 키: `LLM_PROVIDER`, `HF_TOKEN`, `HF_ROUTER_MODEL`, `CLAUDE_MODEL`, …)를 읽습니다.

## 웹 대시보드 (`lotto serve`)

설정 폼, 공급자·모델 선택(프리셋 + 직접 입력), Claude CLI 감지, 연결 테스트, 최신 회차 파일 업로드(CSV=대체, XLS=병합),
"AI 자문 제안 적용 후 재실행" 버튼이 있습니다. 결과 탭: 최종 결과 · 최적화·감사 · 영가설 보정(히스토그램) · AI 리뷰 ·
전략 백테스트 · 번호 확률(45칸 히트맵) · 후보 · 에이전트. 기본 주소는 `127.0.0.1` 이라 같은 PC 에서만 열립니다.

JSON API: `GET /api/meta`, `POST /api/run` (본문은 설정 필드 + `"llm"`, `"null_sims"`), `POST /api/upload?name=파일명`, `POST /api/test-llm`.

## 영가설 보정 (Rust 신규)

holdout edge 의 부트스트랩 CI 는 "가중치를 고른 과정" 자체의 낙관 편향을 반영하지 못합니다. 그래서
**공정 무작위로 합성한 이력**(실제와 같은 회차 수, 45개 중 6개 + 보너스 균등 추출)을 S 개 만들고, 각각에
같은 파이프라인(fold 캐싱 → 앙상블 최적화 → holdout 평가)을 돌려 "신호가 전혀 없을 때"의 분포를 얻습니다.

- holdout edge, holdout 평균 적중: 경험적 p = (1 + #{null ≥ 실제}) / (1 + S)
- 최소 전략 p (14개 전략 중 가장 작은 단측 p): 경험적 p = (1 + #{null ≤ 실제}) / (1 + S) → 다중비교 보정

1~1224회, S=200 결과 (4코어 7.6초):

| 지표 | 실제 | null 평균 | null 5%~95% | 경험적 p |
|---|---|---|---|---|
| holdout edge (nats) | −0.0463 | −0.0134 | −0.0573 ~ +0.0159 | 0.896 |
| holdout 평균 적중 | 0.655 | 0.800 | 0.636 ~ 0.964 | 0.940 |
| 최소 전략 p | 0.352 | 0.083 | 0.005 ~ 0.284 | 0.980 |

해석: 실제 결과는 공정 무작위 이력에서 나오는 값의 범위 안에 있습니다. 또 null 평균 edge 가 0 보다 작다는 것은
**신호가 없을 때 최적화기가 holdout 에서 평균적으로 손해를 본다**는 뜻이라, 실제 holdout edge 가 음수인 것만으로는
"데이터가 이상하다"고 볼 수 없습니다.

반대로 번호 1~9 가 두 배 잘 나오는 불공정 이력(통합 테스트 `audit_and_null_calibration_detect_biased_draws`)에서는
판정이 `signal`, 영가설 보정 p 가 최소값(1/(S+1))으로 나옵니다. 즉 신호가 있으면 잡아냅니다.

## 양자 계산 방식 (`lotto quantum`)

번호 선택을 45큐비트 QUBO 로 쓰고, 같은 문제를 양자 알고리즘 3가지로 풀어 **전수 계산한 참 최적해**와 맞춰 봅니다.
양자 하드웨어가 아니라 고전 컴퓨터에서 정확히 시뮬레이션합니다.

- 목적함수: S(x) = Σ h_i x_i + 0.25 Σ J_ij x_i x_j, 제약 Σx = 6
  (h = 14개 전략 균등 앙상블 z-score, J = 번호쌍 동시출현 lift z-score, 모두 과거 데이터만 사용)
- **전수 계산**: C(45,6) = 8,145,060 조합 전부 (약 25ms). 다른 열거 방식과 비교하는 테스트로 검증
- **양자 어닐링(SQA)**: 경로적분 몬테카를로, Trotter 24 슬라이스, 횡자기장 Γ 3 → 0.001, 64 reads
- **QAOA**: 상위 14개 번호 부분문제(14큐비트, 가능 상태 3003개), Dicke 초기상태 + 완전그래프 XY 믹서(해밍 무게 보존),
  INTERP 층별 초기화, CVaR(α=0.5) 목적함수, p=3
- **Grover 최소값 탐색(Dürr–Høyer)**: 13큐비트(8192개 데이터베이스, 최적해를 무작위 위치에 숨김), BBHT 무작위 반복
- **walk-forward 검증**: 최근 55회 각각에 대해 그 이전 데이터만으로 QUBO 를 만들고 최적해(=이상적인 양자 장치의 답)의 적중을 셉니다

1~1253회 → 1254회 결과 (4코어 2.3초):

| 방법 | 결과 | 최적해와 일치 |
|---|---|---|
| 전수 계산 | 13·18·27·31·34·38 (점수 14.542) | 기준 |
| 양자 어닐링 | 같은 조합, 64 reads 중 75% 가 최적해 도달 | ✔ |
| QAOA p=3 | 최빈 측정이 같은 조합, 최적해 확률 33.3% (균등 중첩 0.033% 의 1000배) | ✔ |
| Grover 최소값 탐색 | 오라클 2330회(고전 8192회)로 같은 조합 | ✔ |
| walk-forward 55회 | 평균 적중 0.691개 (무작위 0.800, p 단측 0.85) | 우위 없음 |

양자 알고리즘은 **주어진 목적함수의 최적해를 빨리 찾는 방법**일 뿐, 목적함수에 없는 미래 정보를 만들어내지 않습니다.
walk-forward 결과가 그것을 직접 보여줍니다(1244회에 같은 조합이 4개 적중했지만, 55회 중 한 번이라도 4개 이상이 나올 확률은 7.4%).

QAOA 설계에서 확인한 점: 링 XY 믹서 + 평균값 목적함수는 최적해 확률이 무작위 수준이었고, Dicke 상태가 고유상태인
완전그래프 XY 믹서로 바꾸자 최적해 확률이 10% 이상으로, CVaR(α=0.5) 를 더하자 33% 로 올라갔습니다.

## Python 엔진과의 관계

| 항목 | 일치 여부 |
|---|---|
| 14개 전략 점수, 학습형 필터, 전략별 로그우도 edge | Python 과 1e-9 이내 일치 (`tests/test_rust_parity.py`) |
| 앙상블 최적화 탐색, 후보 샘플링 | 같은 알고리즘이지만 난수 생성기가 달라(numpy PCG64 ↔ ChaCha8) 결과 세트는 다름 |
| top-6 적중 수 | 점수 동점이 있는 전략(끝수·구간·anti_crowd 등)은 다를 수 있음. Rust 는 "작은 번호 우선"으로 동점을 고정해 결정론적이고, numpy 정렬은 동점 순서가 정해져 있지 않음 |
| 산출물 | 같은 파일 이름(`prediction_result.json`, `harness_report.json`, `candidates.csv` …), 기본 폴더만 `outputs_rust/` |

같은 seed 이면 스레드 수와 관계없이 같은 결과가 나옵니다(Gumbel 샘플링은 청크별 시드 고정).

## 성능 (1~1224회, 기본 설정, 4코어 컨테이너)

| | Python v7.0 (`cli.py`) | Rust (4스레드) | Rust (1스레드) |
|---|---|---|---|
| 전체 실행 | 3.7 s | 0.09 s | 0.25 s |
| 영가설 보정 200회 | 미구현 (1회에 약 3초 → 10분 이상) | 7.6 s | – |

## 구조

```
rust/
├─ Cargo.toml
├─ assets/dashboard.html     # include_str! 로 바이너리에 내장
├─ src/
│  ├─ main.rs        # clap CLI (run/backtest/null-test/serve/check-data/models/bench)
│  ├─ data.rs        # CSV(UTF-8/CP949)·HTML-XLS 파서, 병합, 유효성 검사
│  ├─ stats.rs       # numpy 정의와 같은 std/분위수, 초기하분포, erfc, 부트스트랩
│  ├─ strategies.rs  # 14개 전략
│  ├─ optimizer.rs   # fold 캐시(rayon 병렬), 앙상블 최적화, holdout 평가
│  ├─ engine.rs      # 구조 지표·학습형 필터, Gumbel top-k 후보, 세트 선택, 파이프라인
│  ├─ review.rs      # 통계 감사, AI 리뷰 보드 프롬프트, 제안 클램프/적용
│  ├─ llm.rs         # HF Router(ureq) / Claude Code CLI(하위 프로세스, 타임아웃)
│  ├─ nulltest.rs    # 영가설 보정
│  ├─ quantum.rs     # QUBO, 전수 계산, 양자 어닐링, QAOA, Grover 최소값 탐색, walk-forward
│  ├─ harness.rs     # 에이전트 순차 실행 + 리포트
│  ├─ output.rs      # CSV/JSON 저장, 콘솔 요약
│  └─ server.rs      # tiny_http 대시보드 + JSON API
└─ tests/integration.rs
```

## 테스트

```bash
cd rust && cargo test --release     # 단위 17 + 통합 5
cd .. && python -m pytest -q        # Python 테스트 + Rust 일치 테스트 (Rust 바이너리가 있을 때)
```

통합 테스트는 실제 데이터 스모크(산출물·결정론), 미래 누수 없음, 신호 주입 캐시에서 신호 전략 탐지,
불공정 추첨 이력에서 감사·영가설 보정의 `signal` 판정, **가짜 Claude CLI 스크립트**로 리뷰 보드 3단계와
제안 클램프·적용을 확인합니다. 실제 Claude CLI / HF Router 호출은 테스트하지 않았습니다.
