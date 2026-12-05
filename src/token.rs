//! Token 计量模块。
//!
//! 客户端可见的输入用量优先由 Kiro `contextUsagePercentage` 与模型窗口
//! 直接换算。百分比缺失、为零或无效时，才回退到请求内容计数：
//! 优先使用配置的 `count_tokens` API，失败时用 `cl100k_base` 本地估算。
//! 按 Kiro-Go 的公开 usage 口径扣除 Kiro 后端固定系统上下文，但不再
//! 乘旧的 1.843 系数，以保持各输入档位与当前测试基准的线性一致。
//! 固定系统上下文按模型标定（`converter::get_context_overhead_tokens`）；
//! 模型未标定、或扣减结果低于下限时，同样回退到请求内容计数。

use crate::anthropic::converter::{
    get_context_overhead_tokens, get_context_window_size, normalize_model_id,
};
use crate::anthropic::types::{
    CountTokensRequest, CountTokensResponse, Message, SystemMessage, Tool,
};
use crate::http_client::{ProxyConfig, build_client};
use crate::model::config::TlsBackend;
use std::sync::OnceLock;

/// 统一修正系数：输出估算、缓存 profile，以及输入估算的统一口径都用它。
const CLAUDE_TOKEN_CORRECTION_FACTOR: f64 = 1.10;
// contextUsage 扣减结果的可信下限（单条最短消息的 usage envelope）。
// 低于它说明扣减已触底，改用请求内容计数。
const CLAUDE_PUBLIC_CONTEXT_USAGE_MIN_TOKENS: i32 = 8;
const APPROX_IMAGE_INPUT_TOKENS: u64 = 100;
const APPROX_DOCUMENT_INPUT_TOKENS: u64 = 3_000;

static CL100K: OnceLock<Option<tiktoken_rs::CoreBPE>> = OnceLock::new();

/// Count Tokens API 配置
#[derive(Clone, Default)]
pub struct CountTokensConfig {
    /// 外部 count_tokens API 地址
    pub api_url: Option<String>,
    /// count_tokens API 密钥
    pub api_key: Option<String>,
    /// count_tokens API 认证类型（"x-api-key" 或 "bearer"）
    pub auth_type: String,
    /// 代理配置
    pub proxy: Option<ProxyConfig>,

    pub tls_backend: TlsBackend,
}

/// 全局配置存储
static COUNT_TOKENS_CONFIG: OnceLock<CountTokensConfig> = OnceLock::new();

/// 初始化 count_tokens 配置
///
/// 应在应用启动时调用一次
pub fn init_config(config: CountTokensConfig) {
    let _ = COUNT_TOKENS_CONFIG.set(config);
}

/// 获取配置
fn get_config() -> Option<&'static CountTokensConfig> {
    COUNT_TOKENS_CONFIG.get()
}

fn cl100k_count(text: &str) -> Option<u64> {
    if text.is_empty() {
        return Some(0);
    }
    CL100K
        .get_or_init(|| match tiktoken_rs::cl100k_base() {
            Ok(bpe) => Some(bpe),
            Err(e) => {
                tracing::warn!("cl100k_base 加载失败，回退词法 token 估算: {}", e);
                None
            }
        })
        .as_ref()
        .map(|bpe| bpe.encode_ordinary(text).len() as u64)
}

/// `cl100k_base` 文本 token 数；编码器不可用时回退词法估算。
pub fn count_tokens(text: &str) -> u64 {
    cl100k_count(text).unwrap_or_else(|| estimate_approx_tokens(text) as u64)
}

/// Kiro-Go `estimateApproxTokens` 的 Rust 实现，用于输出与 cache profile。
pub(crate) fn estimate_approx_tokens(text: &str) -> i32 {
    if text.is_empty() {
        return 0;
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 5 {
        return (((chars.len() as f64) / 3.0).ceil() as i32).max(1);
    }

    let mut lexical = 0i32;
    let mut ascii_word_len = 0usize;
    let flush_word = |len: &mut usize, total: &mut i32| {
        if *len == 0 {
            return;
        }
        *total += if *len <= 12 {
            1
        } else {
            ((*len as f64) / 6.0).ceil() as i32
        };
        *len = 0;
    };
    for c in chars {
        if c.is_ascii_alphabetic() {
            ascii_word_len += 1;
            continue;
        }
        flush_word(&mut ascii_word_len, &mut lexical);
        if !c.is_whitespace() {
            lexical += 1;
        }
    }
    flush_word(&mut ascii_word_len, &mut lexical);
    ((lexical as f64 * CLAUDE_TOKEN_CORRECTION_FACTOR).ceil() as i32).max(1)
}

/// 请求输入 token 的两个估算口径，都是整个 prompt 的总量（含被缓存覆盖的部分）。
///
/// 配置了远程 count_tokens API 且调用成功时，两个口径都等于远程返回值。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InputTokenEstimate {
    /// cl100k 计数 × 统一系数 1.10。contextUsage 不可用时的回退值、缓存拆分分母的
    /// 对齐值、`/count_tokens` 的返回值都用它。
    pub uniform: u64,
    /// cl100k 计数 × 按模型组标定的系数（[`input_token_factor`]）。
    /// 只用于流式 `message_start` 的总量，不参与最终计量。
    pub by_model: u64,
}

impl InputTokenEstimate {
    fn from_raw(raw_total: u64, model: &str) -> Self {
        let scale = |factor: f64| ((raw_total as f64 * factor) as u64).max(1);
        Self {
            uniform: scale(CLAUDE_TOKEN_CORRECTION_FACTOR),
            by_model: scale(input_token_factor(model)),
        }
    }
}

/// 输入估算的模型修正系数：上游精确输入值 / cl100k 计数。
///
/// 分组标定数据是 `test/overhead_check/results.jsonl`（2026-11-25，25 个模型）的
/// k40 / k160 场景：同一句英文 cl100k 计 14 token，上游按模型组计 14 / 16 / 24，
/// 在 40 ~ 4000 句之间线性。
///
/// 线上 agent 流量的比值低于合成样本，opus-5.5 与 fable-5.2 改用线上中位数
/// （`traces.db` 2026-12-02 ~ 12-05 的流式成功请求，各 1,189 / 807 条，见
/// `docs/2026-12-05-input-estimate-error-report.md`）。比值随内容和请求规模变化，
/// 这两个值在 1 万 token 以下的小请求上会偏高约 10%～20%。
///
/// 未列出的模型沿用统一系数。新增模型先实测，不按同代模型推断。
fn input_token_factor(model: &str) -> f64 {
    match normalize_model_id(model).as_str() {
        "claude-sonnet-4.5" | "claude-opus-4.5" | "claude-haiku-4.5" | "claude-sonnet-4.6"
        | "claude-opus-4.6" => 1.14,
        "claude-opus-5.5" => 1.55,
        "claude-fable-5.2" => 1.63,
        "claude-opus-4.7" | "claude-opus-4.8" | "claude-opus-5" | "claude-sonnet-5"
        | "claude-sonnet-5.5" | "claude-haiku-5.5" | "claude-fable-5.1" | "auto" => 1.71,
        "gpt-5.6-sol" | "gpt-5.6-luna" | "gpt-5.6-terra" | "grok-4.7" | "kimi-k3" | "glm-5"
        | "deepseek-3.2" | "minimax-m2.5" | "minimax-m2.1" | "qwen3-coder-next" => 1.00,
        _ => CLAUDE_TOKEN_CORRECTION_FACTOR,
    }
}

/// 估算请求的输入 tokens（统一系数口径）。
///
/// 需要按模型系数的口径时用 [`estimate_input_tokens`]，两个口径一次算出。
pub(crate) fn count_all_tokens(
    model: &str,
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> u64 {
    estimate_input_tokens(model, system, messages, tools).uniform
}

/// 估算请求的输入 tokens，同时给出统一系数和按模型系数两个口径。
///
/// 优先调用远程 API，失败时回退到本地计算。
///
/// 全部按引用收参：本函数在首字关键路径上每轮被调用一次，按值收参会导致每轮把
/// 整段会话（messages/system/tools）深拷贝一份，随对话轮数线性放大首字延迟。
pub(crate) fn estimate_input_tokens(
    model: &str,
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> InputTokenEstimate {
    // 检查是否配置了远程 API
    if let Some(config) = get_config() {
        if let Some(api_url) = &config.api_url {
            // 尝试调用远程 API
            let result = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(call_remote_count_tokens(
                    api_url, config, model, system, messages, tools,
                ))
            });

            match result {
                Ok(tokens) => {
                    tracing::debug!("远程 count_tokens API 返回: {}", tokens);
                    return InputTokenEstimate {
                        uniform: tokens,
                        by_model: tokens,
                    };
                }
                Err(e) => {
                    tracing::warn!("远程 count_tokens API 调用失败，回退到本地计算: {}", e);
                }
            }
        }
    }

    // 本地计算
    InputTokenEstimate::from_raw(count_raw_input_tokens(system, messages, tools), model)
}

/// 调用远程 count_tokens API
async fn call_remote_count_tokens(
    api_url: &str,
    config: &CountTokensConfig,
    model: &str,
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
    let client = build_client(config.proxy.as_ref(), 300, config.tls_backend)?;

    // 构建请求体（远程 API 需要拥有所有权的请求体，仅此分支付一次 clone；
    // 未配置远程 API 的默认路径不进入此函数，无 clone 开销）。
    let request = CountTokensRequest {
        model: model.to_string(),
        messages: messages.to_vec(),
        system: system.map(|s| s.to_vec()),
        tools: tools.map(|t| t.to_vec()),
        output_config: None,
    };

    // 构建请求
    let mut req_builder = client.post(api_url);

    // 设置认证头
    if let Some(api_key) = &config.api_key {
        if config.auth_type == "bearer" {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", api_key));
        } else {
            req_builder = req_builder.header("x-api-key", api_key);
        }
    }

    // 发送请求
    let response = req_builder
        .header("Content-Type", "application/json")
        .json(&request)
        .send()
        .await?;

    if !response.status().is_success() {
        return Err(format!("API 返回错误状态: {}", response.status()).into());
    }

    let result: CountTokensResponse = response.json().await?;
    Ok(result.input_tokens as u64)
}

/// 本地计算请求输入的 cl100k 计数（未乘修正系数）
fn count_raw_input_tokens(
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> u64 {
    let mut raw_total = 0u64;

    // 系统消息
    if let Some(system) = system {
        for msg in system {
            raw_total += count_tokens(&msg.text);
        }
    }

    // Claude 消息 envelope：每条 4 token，整个对话尾部 3 token。
    for msg in messages {
        raw_total += 4;
        raw_total += count_tokens(&msg.role);
        raw_total += estimate_value_tokens(&msg.content);
    }
    if !messages.is_empty() {
        raw_total += 3;
    }

    // 工具定义
    if let Some(tools) = tools {
        for tool in tools {
            raw_total += 4;
            raw_total += count_tokens(&tool.name);
            raw_total += count_tokens(&tool.description);
            let input_schema_json = serde_json::to_string(&tool.input_schema).unwrap_or_default();
            raw_total += count_tokens(&input_schema_json);
        }
    }

    raw_total
}

/// 递归估算 Claude content value，覆盖 tool_use/tool_result/图片/文档。
fn estimate_value_tokens(value: &serde_json::Value) -> u64 {
    use serde_json::Value;
    match value {
        Value::Null => 0,
        Value::String(text) => count_tokens(text),
        Value::Array(items) => items.iter().map(estimate_value_tokens).sum(),
        Value::Object(map) => {
            let block_type = map.get("type").and_then(Value::as_str).unwrap_or("");
            match block_type {
                "text" => map
                    .get("text")
                    .and_then(Value::as_str)
                    .map(count_tokens)
                    .unwrap_or(0),
                "thinking" => map
                    .get("thinking")
                    .and_then(Value::as_str)
                    .map(count_tokens)
                    .unwrap_or(0),
                "tool_use" => {
                    let mut total = map
                        .get("id")
                        .and_then(Value::as_str)
                        .map(count_tokens)
                        .unwrap_or(0);
                    total += map
                        .get("name")
                        .and_then(Value::as_str)
                        .map(count_tokens)
                        .unwrap_or(0);
                    if let Some(input) = map.get("input") {
                        total += count_tokens(&serde_json::to_string(input).unwrap_or_default());
                    }
                    total
                }
                "tool_result" => {
                    let mut total = map
                        .get("tool_use_id")
                        .and_then(Value::as_str)
                        .map(count_tokens)
                        .unwrap_or(0);
                    if let Some(is_error) = map.get("is_error") {
                        total += count_tokens(if is_error.as_bool() == Some(true) {
                            "true"
                        } else {
                            "false"
                        });
                    }
                    total + map.get("content").map(estimate_value_tokens).unwrap_or(0)
                }
                "image" | "image_url" | "input_image" => APPROX_IMAGE_INPUT_TOKENS,
                "document" | "input_file" | "file" => APPROX_DOCUMENT_INPUT_TOKENS,
                _ => {
                    let mut total = 0;
                    if let Some(text) = map.get("text").and_then(Value::as_str) {
                        total += count_tokens(text);
                    }
                    if let Some(thinking) = map.get("thinking").and_then(Value::as_str) {
                        total += count_tokens(thinking);
                    }
                    if let Some(content) = map.get("content") {
                        total += estimate_value_tokens(content);
                    }
                    if total > 0 {
                        total
                    } else {
                        count_tokens(&serde_json::to_string(value).unwrap_or_default())
                    }
                }
            }
        }
        _ => count_tokens(&serde_json::to_string(value).unwrap_or_default()),
    }
}

/// 估算输出 tokens（与 Kiro-Go 轻量词法口径一致）。
pub(crate) fn estimate_output_tokens(content: &[serde_json::Value]) -> i32 {
    let mut total = 0;

    for block in content {
        if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
            total += estimate_approx_tokens(text);
        }
        if let Some(thinking) = block.get("thinking").and_then(|v| v.as_str()) {
            total += estimate_approx_tokens(thinking);
        }
        if block.get("type").and_then(|v| v.as_str()) == Some("redacted_thinking") {
            total += 8;
        }
        if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
            if let Some(name) = block.get("name").and_then(|v| v.as_str()) {
                total += estimate_approx_tokens(name);
            }
            if let Some(input) = block.get("input") {
                let input_str = serde_json::to_string(input).unwrap_or_default();
                total += estimate_approx_tokens(&input_str);
            }
        }
    }

    total.max(1)
}

/// 生成客户端可见的 public total input。
///
/// Kiro 百分比是首要依据：先换算已占用上下文，再扣掉同轮输出和该模型的
/// 后端固定开销（Kiro 自有 system prompt 等，不属于客户端输入）。
/// 以下情况回退请求内容计数：百分比不可用、模型未标定固定开销、
/// 或扣减结果低于下限（标定值过期、输出估算偏大时会触底）。
pub(crate) fn finalize_public_input_tokens(
    estimated_input_tokens: i32,
    context_usage_percentage: Option<f64>,
    model: &str,
    output_tokens: i32,
) -> i32 {
    context_usage_input_tokens(
        estimated_input_tokens,
        context_usage_percentage,
        get_context_window_size(model),
        get_context_overhead_tokens(model),
        output_tokens,
    )
}

fn context_usage_input_tokens(
    estimated_input_tokens: i32,
    context_usage_percentage: Option<f64>,
    context_window: i32,
    backend_overhead_tokens: Option<i32>,
    output_tokens: i32,
) -> i32 {
    let fallback = estimated_input_tokens.max(0);
    let (Some(percentage), Some(overhead)) = (
        context_usage_percentage.filter(|value| value.is_finite() && *value > 0.0),
        backend_overhead_tokens,
    ) else {
        return fallback;
    };

    let window = context_window.max(0);
    let occupied = ((window as f64) * percentage / 100.0).round() as i32;
    let client_visible = occupied - output_tokens.max(0) - overhead.max(0);
    if client_visible < CLAUDE_PUBLIC_CONTEXT_USAGE_MIN_TOKENS {
        return fallback;
    }
    client_visible.min(window)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn estimate_output_tokens_counts_thinking_blocks() {
        let with_thinking = estimate_output_tokens(&[json!({
            "type": "thinking",
            "thinking": "需要计入输出 token"
        })]);
        let text_only = estimate_output_tokens(&[json!({
            "type": "text",
            "text": ""
        })]);

        assert!(with_thinking > text_only);
    }

    #[test]
    fn estimate_output_tokens_counts_redacted_thinking() {
        let tokens = estimate_output_tokens(&[json!({
            "type": "redacted_thinking",
            "data": "encrypted"
        })]);

        assert!(tokens >= 8);
    }

    #[test]
    fn local_token_count_is_monotonic_across_old_boundaries() {
        assert!(count_tokens(&"word ".repeat(100)) >= count_tokens(&"word ".repeat(99)));
        assert!(count_tokens(&"word ".repeat(800)) >= count_tokens(&"word ".repeat(799)));
    }

    /// 2026-07 tokencheap R8 样本（1M 窗口，当时后端固定开销约 6480）：
    /// 校验「已占用 - 固定开销」在各输入档位上与基准线性一致。
    #[test]
    fn context_usage_conversion_is_linear_against_r8_samples() {
        let baseline = [32, 1_023, 9_945, 99_177, 495_762];
        let context_inputs = [
            [6_516, 7_548, 16_432, 105_618, 502_202],
            [6_510, 7_473, 16_385, 105_617, 502_201],
        ];

        for samples in context_inputs {
            for (context_input, expected) in samples.into_iter().zip(baseline) {
                let percentage = context_input as f64 / 10_000.0;
                let actual =
                    context_usage_input_tokens(1, Some(percentage), 1_000_000, Some(6_480), 0);
                let tolerance = (expected as f64 * 0.10).max(5.0);
                assert!(
                    (actual - expected).abs() as f64 <= tolerance,
                    "context input {context_input}: actual={actual}, baseline={expected}, tolerance={tolerance}"
                );
            }
        }
    }

    #[test]
    fn public_input_tokens_fall_back_when_kiro_percentage_is_unavailable() {
        for percentage in [None, Some(0.0), Some(f64::NAN)] {
            assert_eq!(
                context_usage_input_tokens(123, percentage, 1_000_000, Some(2_172), 1),
                123
            );
        }
    }

    #[test]
    fn public_input_tokens_fall_back_when_model_overhead_is_uncalibrated() {
        assert_eq!(
            context_usage_input_tokens(123, Some(1.5), 1_000_000, None, 1),
            123
        );
        assert_eq!(
            finalize_public_input_tokens(123, Some(1.5), "some-unknown-model", 1),
            123
        );
    }

    /// 回归：扣减触底时曾被钳到固定的 8。现在回退请求内容计数。
    #[test]
    fn public_input_tokens_fall_back_when_deduction_bottoms_out() {
        // 已占用 2188，小于固定开销 6504
        assert_eq!(
            context_usage_input_tokens(16, Some(0.2188), 1_000_000, Some(6_504), 1),
            16
        );
        // 输出估算偏大，把扣减结果压到下限以下
        assert_eq!(
            context_usage_input_tokens(27, Some(2.5625), 200_000, Some(4_300), 1_202),
            27
        );
        // 刚好等于下限时仍采用换算值
        assert_eq!(
            context_usage_input_tokens(500, Some(0.2180), 1_000_000, Some(2_172), 0),
            8
        );
    }

    /// 2026-11-25 真实上游样本（ide 端点）的 contextUsagePercentage，输出均为 1 token。
    /// tiny = "Reply with the single word: ok"，单条 user 消息，约 14 token。
    /// mid = tiny 前加 160 句英文填充；各家分词结果不同（约 2.56k ~ 4.0k），
    /// 本地估算为 2832。
    ///
    /// gpt-5.6-terra、grok-4.7、kimi-k3、minimax-m2.1 的 tiny 样本取 12 次重复中的
    /// 最小值，这几个模型同一请求体的占用量会向上浮动。
    /// 未收录：claude-fable-5.2 的 tiny 样本（8 次为 0.2240% ~ 0.2332%，
    /// 比同组多 53 ~ 145 token），不适合做定值断言。
    #[test]
    fn public_input_tokens_track_prompt_size_on_upstream_samples() {
        let tiny = [
            ("claude-sonnet-4-5-20250929", 2.1575000286102295),
            ("claude-haiku-4.5", 2.1575000286102295),
            ("claude-opus-4-5-20251101", 2.1575000286102295),
            ("claude-sonnet-4.6", 0.4315999746322632),
            ("claude-opus-4.6", 0.4377000033855438),
            ("claude-opus-4.7", 0.6263999938964844),
            ("claude-opus-4.8", 0.21860000491142273),
            ("claude-opus-5.5", 0.21879999339580536),
            ("claude-sonnet-5", 0.21860000491142273),
            ("claude-sonnet-5-5", 0.21879999339580536),
            ("claude-haiku-5-5", 0.21879999339580536),
            ("claude-fable-5.1", 0.21879999339580536),
            ("auto", 0.21879999339580536),
            ("gpt-5.6-sol", 0.1395537555217743),
            ("gpt-5.6-luna", 0.1395537555217743),
            ("gpt-5.6-terra", 0.1414807289838791),
            ("grok-4.7", 0.2858000099658966),
            ("kimi-k3", 0.15129999816417694),
            ("glm-5", 1.945500135421753),
            ("deepseek-3.2", 2.404268264770508),
            ("minimax-m2.5", 1.974489688873291),
            ("minimax-m2.1", 1.9750001430511477),
            ("qwen3-coder-next", 1.5265624523162842),
        ];
        for (model, percentage) in tiny {
            let actual = finalize_public_input_tokens(1, Some(percentage), model, 1);
            assert!(
                (9..=19).contains(&actual),
                "tiny: model={model} percentage={percentage} actual={actual}"
            );
        }

        let mid = [
            ("claude-sonnet-4-5-20250929", 3.5179998874664307),
            ("claude-haiku-4.5", 3.5179998874664307),
            ("claude-opus-4-5-20251101", 3.5179998874664307),
            ("claude-sonnet-4.6", 0.7037000060081482),
            ("claude-opus-4.7", 1.0264999866485596),
            ("claude-opus-5.5", 0.6189000010490417),
            ("claude-sonnet-5", 0.6186999678611755),
            ("claude-sonnet-5-5", 0.6189000010490417),
            ("claude-haiku-5-5", 0.6189000010490417),
            ("claude-fable-5.2", 0.6189000010490417),
            ("gpt-5.6-luna", 0.4016227126121521),
            ("grok-4.7", 0.7996000051498413),
            ("kimi-k3", 0.4108999967575073),
            ("glm-5", 3.225500106811523),
        ];
        for (model, percentage) in mid {
            let actual = finalize_public_input_tokens(1, Some(percentage), model, 1);
            assert!(
                (2_500..=4_100).contains(&actual),
                "mid: model={model} percentage={percentage} actual={actual}"
            );
        }
    }

    /// `test/overhead_check/probe_overhead.py` 的 k<N> 场景：N 句填充 + tiny。
    fn filler_prompt(sentences: usize) -> Vec<Message> {
        let unit = "The quick brown fox jumps over the lazy dog near the river bank.\n";
        vec![Message {
            role: "user".to_string(),
            content: json!(format!(
                "{}Reply with the single word: ok",
                unit.repeat(sentences)
            )),
        }]
    }

    #[test]
    fn input_token_factor_groups_models_by_measured_ratio() {
        for model in [
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4.5",
            "claude-opus-4-5-20251101",
            "claude-sonnet-4.6",
            "claude-opus-4-6",
        ] {
            assert_eq!(input_token_factor(model), 1.14, "{model}");
        }
        for model in [
            "claude-opus-4.7",
            "claude-opus-4-8",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-sonnet-5.5",
            "claude-haiku-5-5",
            "claude-fable-5.1",
            "auto",
        ] {
            assert_eq!(input_token_factor(model), 1.71, "{model}");
        }
        // 按线上中位数标定，各种写法都要落到同一个值
        for model in ["claude-opus-5.5", "claude-opus-5-5", "claude-opus-5-5-thinking"] {
            assert_eq!(input_token_factor(model), 1.55, "{model}");
        }
        for model in ["claude-fable-5.2", "claude-fable-5-2", "claude-fable-5-2-thinking"] {
            assert_eq!(input_token_factor(model), 1.63, "{model}");
        }
        for model in ["gpt-5.6-sol", "grok-4.7", "kimi-k3", "glm-5", "deepseek-3.2"] {
            assert_eq!(input_token_factor(model), 1.00, "{model}");
        }
        // 没有实测过的模型沿用统一系数
        for model in ["claude-sonnet-4", "some-unknown-model", "glm-6"] {
            assert_eq!(
                input_token_factor(model),
                CLAUDE_TOKEN_CORRECTION_FACTOR,
                "{model}"
            );
        }
    }

    /// 2026-11-25 真实上游样本（`test/overhead_check/results.jsonl`，输出 1 token）。
    /// 按合成样本标定系数的模型，估算应落在上游精确值的 1.5% 以内；统一系数口径保持原值不变。
    /// opus-5.5 / fable-5.2 改用线上标定，不在此列，见下一个测试。
    #[test]
    fn by_model_estimate_tracks_upstream_samples() {
        // (模型, k40 精确值, k160 精确值)
        let samples = [
            ("claude-opus-4.7", 974, 3_854),
            ("claude-sonnet-5", 973, 3_853),
            ("claude-haiku-4.5", 654, 2_574),
            ("claude-opus-4.6", 654, 2_574),
            ("gpt-5.6-sol", 574, 2_254),
            ("glm-5", 574, 2_254),
        ];
        for (model, k40, k160) in samples {
            for (sentences, exact, uniform) in [(40, k40, 632), (160, k160, 2_480)] {
                let estimate =
                    estimate_input_tokens(model, None, &filler_prompt(sentences), None);
                assert_eq!(estimate.uniform, uniform, "{model} k{sentences}");
                let error = (estimate.by_model as f64 - exact as f64).abs() / exact as f64;
                assert!(
                    error <= 0.015,
                    "{model} k{sentences}: by_model={} exact={exact}",
                    estimate.by_model
                );
            }
        }
    }

    /// opus-5.5 / fable-5.2 的系数取自线上 agent 流量，在重复英文的合成样本上
    /// 会低估。锁定这个已知偏差的方向和幅度，防止系数被误改回合成样本的值。
    #[test]
    fn online_calibrated_factors_underestimate_synthetic_samples() {
        for (model, low, high) in [
            ("claude-opus-5.5", -0.11, -0.08),
            ("claude-fable-5.2", -0.06, -0.03),
        ] {
            let estimate = estimate_input_tokens(model, None, &filler_prompt(160), None);
            let error = estimate.by_model as f64 / 3_855.0 - 1.0;
            assert!(
                (low..=high).contains(&error),
                "{model}: by_model={} error={error:.4}",
                estimate.by_model
            );
        }
    }

    #[test]
    fn by_model_estimate_equals_uniform_for_uncalibrated_models() {
        let estimate = estimate_input_tokens("some-unknown-model", None, &filler_prompt(40), None);
        assert_eq!(estimate.by_model, estimate.uniform);
        assert_eq!(
            count_all_tokens("claude-opus-5.5", None, &filler_prompt(40), None),
            632
        );
    }

    #[test]
    fn input_estimator_counts_tool_results_and_images() {
        let value = json!([
            {"type":"tool_result","tool_use_id":"toolu_1","content":"hello world"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"x"}}
        ]);
        assert!(estimate_value_tokens(&value) > APPROX_IMAGE_INPUT_TOKENS);
    }
}
