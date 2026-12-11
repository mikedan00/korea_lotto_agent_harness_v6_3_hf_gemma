//! Korea Lotto 6/45 Agent Harness — Rust 엔진.
//!
//! 공정추첨에서 모든 6개 조합의 1등 확률은 1/8,145,060 으로 같다. 이 크레이트는 "예측률 향상"을
//! 주장하지 않고, 각 전략이 무작위 대비 우위가 있는지 정직하게 측정한다.

pub mod config;
pub mod data;
pub mod engine;
pub mod harness;
pub mod llm;
pub mod nulltest;
pub mod optimizer;
pub mod output;
pub mod quantum;
pub mod review;
pub mod server;
pub mod stats;
pub mod strategies;
