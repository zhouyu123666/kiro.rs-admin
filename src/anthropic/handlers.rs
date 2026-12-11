//! Anthropic API Handler 函数

use std::convert::Infallible;
use std::time::Instant;

use crate::admin::client_keys::SharedClientKeyManager;
use crate::admin::trace_db::{
    SharedTraceStore, TraceAttempt, TraceKeySource, TraceRecord, TraceRoute, TraceSink, TraceStage,
    outcome, usage_source,
};
use crate::admin::usage_stats::{SharedAggregator, SharedRecorder, UsageRecord};
use crate::kiro::model::events::Event;
use crate::kiro::model::requests::kiro::KiroRequest;
use crate::kiro::parser::decoder::EventStreamDecoder;
use crate::token;
use anyhow::Error;
use axum::{
    Json as JsonExtractor,
    body::Body,
    extract::{Extension, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Json, Response},
};
use bytes::Bytes;
use chrono::Utc;
use futures::{Stream, StreamExt, stream};
use serde_json::json;
use std::time::Duration;
use tokio::time::interval;
use uuid::Uuid;

use super::converter::{ConversionError, convert_request_with_mode};
use super::middleware::{AppState, KeyContext};
use super::stream::{
    SseEvent, StreamContext, UPSTREAM_EMPTY_COMPLETION_MESSAGE,
};
use super::types::{
    CountTokensRequest, CountTokensResponse, ErrorResponse, MessagesRequest, Model, ModelsResponse,
    OutputConfig, Thinking,
};
use super::structured_rewrite::{
    StructuredCollector, append_schema_instruction, inject_system_instruction,
    rewrite_message_json, split_initial_events,
};
use super::websearch;

/// 请求结束时记录用量的钩子
///
/// 在 handler 入口构造，调用 [`Self::record`] 时把当次请求的 input/output token、
/// 命中的上游凭据 ID、状态写入：
/// - `usage_log.YYYY-MM-DD.jsonl`（持久化历史）
/// - 内存聚合器（仪表盘趋势）
/// - 客户端 Key 计数（按 Key 累计）
#[derive(Clone)]
pub(crate) struct UsageRecordHook {
    pub recorder: Option<SharedRecorder>,
    pub aggregator: Option<SharedAggregator>,
    pub client_keys: Option<SharedClientKeyManager>,
    pub key_id: u64,
    pub model: String,
    pub started_at: Instant,
}

impl UsageRecordHook {
    pub fn from_state(state: &AppState, key_id: u64, model: String) -> Self {
        Self {
            recorder: state.usage_recorder.clone(),
            aggregator: state.usage_aggregator.clone(),
            client_keys: state.client_keys.clone(),
            key_id,
            model,
            started_at: Instant::now(),
        }
    }

    pub fn record(
        &self,
        credential_id: u64,
        input_tokens: i32,
        output_tokens: i32,
        cache_creation_tokens: i32,
        cache_read_tokens: i32,
        credits: f64,
        status: &str,
    ) {
        let rec = UsageRecord {
            ts: Utc::now().to_rfc3339(),
            key_id: self.key_id,
            credential_id,
            model: self.model.clone(),
            input_tokens: input_tokens.max(0) as u64,
            output_tokens: output_tokens.max(0) as u64,
            cache_creation_tokens: cache_creation_tokens.max(0) as u64,
            cache_read_tokens: cache_read_tokens.max(0) as u64,
            credits: if credits.is_finite() && credits > 0.0 {
                credits
            } else {
                0.0
            },
            duration_ms: self.started_at.elapsed().as_millis() as u64,
            status: status.to_string(),
        };
        if let Some(r) = &self.recorder {
            r.record(&rec);
        }
        if let Some(a) = &self.aggregator {
            a.ingest(&rec);
        }
        // 系统 Key 固定为 id=0，同样要累计 token / credits，不能按 id 排除。
        if status == "success" {
            if let Some(m) = &self.client_keys {
                m.record_usage(
                    self.key_id,
                    rec.input_tokens,
                    rec.output_tokens,
                    rec.cache_creation_tokens,
                    rec.cache_read_tokens,
                    rec.credits,
                );
            }
        }
    }
}

/// 单次请求的链路追踪器
///
/// 在 handler 入口构造，作为 [`TraceSink`] 传入 provider；provider 在重试循环里
/// 每跳调用 [`on_attempt`](TraceSink::on_attempt) 累积一条 [`TraceAttempt`]。
/// 请求结束时调用 [`Self::finalize`] 组装 [`TraceRecord`] 并写入 SQLite。
///
/// `store` 为 None（未启用 Admin / trace）时所有方法都是空操作，零开销。
pub(crate) struct RequestTracer {
    store: Option<SharedTraceStore>,
    trace_id: String,
    ts: String,
    key_id: u64,
    key_source: TraceKeySource,
    client_ip: Option<String>,
    /// 与自定义响应头共享的元数据（回写 model / 最终凭据）
    response_meta: crate::model::custom_headers::SharedResponseMeta,
    model: String,
    is_stream: bool,
    started_at: Instant,
    /// 首个上游 chunk 到达时刻（仅流式标记；取第一次）
    first_token_at: parking_lot::Mutex<Option<Instant>>,
    attempts: parking_lot::Mutex<Vec<TraceAttempt>>,
    /// 各处理阶段耗时（按 mark_stage 调用顺序累积）
    stages: parking_lot::Mutex<Vec<TraceStage>>,
    /// 首次选号的路由决策（重试换号不覆盖）
    route: parking_lot::Mutex<Option<TraceRoute>>,
    /// 客户端原始思考配置与实际下发给上游的思考控制
    thinking_request: parking_lot::Mutex<Option<(String, String)>>,
    /// 上游实际返回的思考形式与字符数
    returned_thinking: parking_lot::Mutex<Option<(&'static str, u64)>>,
    /// 最终终止原因
    stop_reason: parking_lot::Mutex<Option<String>>,
}

/// 本次请求的用量快照（落入 trace 行，与 usage_log 同源）
#[derive(Clone, Copy, Default)]
pub(crate) struct TraceUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_tokens: u64,
    pub cache_read_tokens: u64,
    pub credits: f64,
    /// 用量来源（usage_source::*）；None 表示无用量（错误早退）
    pub source: Option<&'static str>,
    /// 请求侧本地估算的 prompt 总量（统一系数口径）；None 表示没有做估算
    pub input_estimate_uniform: Option<u64>,
    /// 请求侧本地估算的 prompt 总量（按模型系数口径）
    pub input_estimate_by_model: Option<u64>,
}

/// 由本地缓存计量结果推断用量来源。上游不下发 token 用量，所以只有估算和无两种。
fn usage_source_of(cache_usage: &super::cache_metering::CacheUsage) -> &'static str {
    if cache_usage.cache_covered_est > 0 {
        usage_source::SIMULATED
    } else {
        usage_source::NONE
    }
}

impl TraceUsage {
    /// 错误早退等无用量场景
    pub fn zero() -> Self {
        Self::default()
    }
}

struct RequestTraceOptions {
    key_ctx: KeyContext,
    model: String,
    is_stream: bool,
}

impl RequestTracer {
    fn new(state: &AppState, options: RequestTraceOptions) -> Self {
        let response_meta = options.key_ctx.response_meta.clone();
        let trace_id = {
            let mut meta = response_meta.lock();
            meta.model = Some(options.model.clone());
            if meta.trace_id.is_empty() {
                meta.trace_id = Uuid::new_v4().to_string();
            }
            meta.trace_id.clone()
        };
        Self {
            store: state.trace_store.clone(),
            trace_id,
            ts: Utc::now().to_rfc3339(),
            key_id: options.key_ctx.key_id,
            key_source: options.key_ctx.key_source,
            client_ip: options.key_ctx.client_ip,
            response_meta,
            model: options.model,
            is_stream: options.is_stream,
            started_at: Instant::now(),
            first_token_at: parking_lot::Mutex::new(None),
            attempts: parking_lot::Mutex::new(Vec::new()),
            stages: parking_lot::Mutex::new(Vec::new()),
            route: parking_lot::Mutex::new(None),
            thinking_request: parking_lot::Mutex::new(None),
            returned_thinking: parking_lot::Mutex::new(None),
            stop_reason: parking_lot::Mutex::new(None),
        }
    }

    /// 记录客户端原始思考配置与实际下发给上游的思考控制
    pub(crate) fn set_thinking_request(&self, client: String, upstream: String) {
        *self.thinking_request.lock() = Some((client, upstream));
    }

    /// 记录上游实际返回的思考形式与字符数
    pub(crate) fn set_returned_thinking(&self, mode: &'static str, chars: u64) {
        *self.returned_thinking.lock() = Some((mode, chars));
    }

    /// 记录最终终止原因
    pub(crate) fn set_stop_reason(&self, reason: impl Into<String>) {
        *self.stop_reason.lock() = Some(reason.into());
    }

    /// 流式收尾前，从 StreamContext 抄录思考返回情况与终止原因
    fn capture_stream_outcome(&self, ctx: &StreamContext) {
        let (mode, chars) = ctx.returned_thinking();
        self.set_returned_thinking(mode, chars);
        self.set_stop_reason(ctx.final_stop_reason());
    }

    /// 标记首个可发送的内容到达（幂等，仅记录第一次）
    pub fn mark_first_token(&self) {
        let mut slot = self.first_token_at.lock();
        if slot.is_none() {
            *slot = Some(Instant::now());
        }
    }

    /// 本批 SSE 事件里有实际内容（非空 text / thinking / 工具参数，或工具块开始）时
    /// 标记首字时间。上游的 metadata、contextUsage、metering 等元数据帧不计入，
    /// 否则首字耗时只反映上游开始回包的时间。
    pub(crate) fn mark_first_content(&self, events: &[SseEvent]) {
        if self.first_token_at.lock().is_some() {
            return;
        }
        if events.iter().any(sse_event_has_content) {
            self.mark_first_token();
        }
    }

    /// 记录一个处理阶段的耗时（毫秒）。按调用顺序累积到 stages。
    /// store 为 None（未启用 trace）时也累积，开销极小；finalize 时若无 store 才丢弃。
    pub fn mark_stage(&self, name: &str, elapsed: std::time::Duration) {
        self.stages.lock().push(TraceStage {
            name: name.to_string(),
            duration_ms: elapsed.as_millis() as u64,
        });
    }

    /// 组装并落库一条完整链路。store 为 None 时不做任何事。
    pub fn finalize(
        &self,
        final_status: &str,
        error_type: Option<&str>,
        error_message: Option<&str>,
        interrupted_after_bytes: Option<u64>,
        usage: TraceUsage,
    ) {
        let Some(store) = &self.store else { return };
        let attempts = std::mem::take(&mut *self.attempts.lock());
        // 最终凭据：最后一跳的命中凭据（成功跳即命中凭据，失败跳即最后尝试的凭据）
        let final_credential_id = attempts.last().map(|a| a.credential_id).unwrap_or(0);
        let first_token_ms = self
            .first_token_at
            .lock()
            .map(|t| t.duration_since(self.started_at).as_millis() as u64);
        let route = self.route.lock().take();
        let (client_effort, upstream_effort) = match self.thinking_request.lock().take() {
            Some((c, u)) => (Some(c), Some(u)),
            None => (None, None),
        };
        let (returned_thinking_mode, returned_thinking_chars) =
            match *self.returned_thinking.lock() {
                Some((mode, chars)) => (Some(mode.to_string()), Some(chars)),
                None if final_status == "success" => (
                    Some(crate::admin::trace_db::returned_thinking_mode::NONE.to_string()),
                    Some(0),
                ),
                None => (None, None),
            };
        let thinking_match = super::converter::compute_thinking_match(
            client_effort.as_deref(),
            upstream_effort.as_deref(),
            returned_thinking_mode.as_deref(),
            returned_thinking_chars.unwrap_or(0),
            final_status,
        )
        .map(str::to_string);
        let rec = TraceRecord {
            trace_id: self.trace_id.clone(),
            ts: self.ts.clone(),
            key_id: self.key_id,
            key_source: self.key_source,
            model: self.model.clone(),
            is_stream: self.is_stream,
            final_status: final_status.to_string(),
            final_credential_id,
            error_type: error_type.map(|s| s.to_string()),
            error_message: error_message.map(|s| s.to_string()),
            total_attempts: attempts.len() as u32,
            duration_ms: self.started_at.elapsed().as_millis() as u64,
            interrupted_after_bytes,
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_creation_tokens: usage.cache_creation_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            credits: usage.credits,
            first_token_ms,
            stages: std::mem::take(&mut *self.stages.lock()),
            session_id: route.as_ref().and_then(|r| r.session_id.clone()),
            sticky_outcome: route.as_ref().map(|r| r.sticky_outcome.to_string()),
            previous_credential_id: route.as_ref().and_then(|r| r.previous_credential_id),
            usage_source: usage.source.map(str::to_string),
            input_estimate_uniform: usage.input_estimate_uniform,
            input_estimate_by_model: usage.input_estimate_by_model,
            client_ip: self.client_ip.clone(),
            client_effort,
            upstream_effort,
            returned_thinking_mode,
            returned_thinking_chars,
            thinking_match,
            stop_reason: self.stop_reason.lock().take(),
            attempts,
        };
        store.insert(&rec);
    }
}

impl TraceSink for RequestTracer {
    fn on_attempt(&self, attempt: TraceAttempt) {
        if attempt.credential_id > 0 {
            self.response_meta.lock().credential_id = Some(attempt.credential_id);
        }
        self.attempts.lock().push(attempt);
    }

    fn on_stage(&self, stage: TraceStage) {
        self.stages.lock().push(stage);
    }

    fn on_route(&self, route: TraceRoute) {
        let mut slot = self.route.lock();
        if slot.is_none() {
            *slot = Some(route);
        }
    }
}

/// 取追踪器里最后一跳的 outcome（用于把 provider 的失败分类提升到 record.error_type）。
/// 返回 'static str（outcome 常量），无 attempt 时返回 None。
fn last_attempt_outcome(tracer: &RequestTracer) -> Option<&'static str> {
    let last = tracer.attempts.lock().last()?.outcome.clone();
    Some(match last.as_str() {
        outcome::QUOTA_EXHAUSTED => outcome::QUOTA_EXHAUSTED,
        outcome::ACCOUNT_THROTTLED => outcome::ACCOUNT_THROTTLED,
        outcome::AUTH_FAILED => outcome::AUTH_FAILED,
        outcome::TRANSIENT => outcome::TRANSIENT,
        outcome::NETWORK_ERROR => outcome::NETWORK_ERROR,
        outcome::BAD_REQUEST => outcome::BAD_REQUEST,
        _ => outcome::UNKNOWN,
    })
}

/// Image-budget warning threshold (in raw base64 chars, not decoded bytes).
/// Emits a warning when the total base64 char count of all image content in one request exceeds this threshold.
/// The threshold does not reject the request (the upstream makes the final call); it only gives operators more precise diagnostics.
const IMAGE_BUDGET_WARN_BYTES: usize = 800 * 1024;

/// Budget statistics for the image content in one inbound request.
struct ImageBudget {
    count: usize,
    total_b64_bytes: usize,
    largest_b64_bytes: usize,
}

/// Counts the total number of images in the payload and their base64 byte size.
/// Looks only at inline base64 (image source.type == "base64"). It runs before url-mode images are
/// downloaded and inlined, so those are not counted. This is a lightweight O(N) scan that does not decode base64.
fn count_image_budget(payload: &super::types::MessagesRequest) -> ImageBudget {
    let mut count = 0usize;
    let mut total = 0usize;
    let mut largest = 0usize;
    for msg in &payload.messages {
        if let serde_json::Value::Array(arr) = &msg.content {
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) != Some("image") {
                    continue;
                }
                let Some(src) = item.get("source") else {
                    continue;
                };
                if src.get("type").and_then(|v| v.as_str()) != Some("base64") {
                    continue;
                }
                let n = src
                    .get("data")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len())
                    .unwrap_or(0);
                count += 1;
                total += n;
                if n > largest {
                    largest = n;
                }
            }
        }
    }
    ImageBudget {
        count,
        total_b64_bytes: total,
        largest_b64_bytes: largest,
    }
}

/// 把请求里的 URL 图片下载并改写成内联 base64 图片（Kiro 上游只接受图片字节），
/// 把文档块（URL / base64 的 PDF、纯文本）改写成文本块，PDF 里的扫描页改写成图片块
/// （Kiro 上游没有文档通道）。
/// 本轮消息里的图片 / 文档取不到时返回 400 响应，由调用方直接返回给客户端。
async fn resolve_media_sources_or_reject(
    payload: &mut MessagesRequest,
    hook: &UsageRecordHook,
) -> Result<(), Response> {
    let Err(e) = super::media_url::resolve_media_sources(&mut payload.messages).await else {
        return Ok(());
    };
    tracing::warn!("图片 / 文档来源解析失败: {}", e);
    hook.record(0, 0, 0, 0, 0, 0.0, "error");
    Err((
        StatusCode::BAD_REQUEST,
        Json(ErrorResponse::new("invalid_request_error", e.to_string())),
    )
        .into_response())
}

/// 将 KiroProvider 错误映射为 HTTP 响应
pub(super) fn map_provider_error(err: Error) -> Response {
    if let Some(rate_limit) = err.downcast_ref::<crate::kiro::error::UpstreamRateLimitError>() {
        let message = if rate_limit.is_local() {
            tracing::warn!(error = %err, "本地单账号 RPM 限流（映射为 429）");
            "Gateway per-account rate limit reached. Retry later."
        } else {
            tracing::warn!(error = %err, "上游限流（映射为 429）");
            "Upstream rate limit exceeded. Retry later."
        };
        let mut response = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ErrorResponse::new("rate_limit_error", message)),
        )
            .into_response();
        if let Some(value) = rate_limit
            .retry_after()
            .and_then(|value| value.parse::<header::HeaderValue>().ok())
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }

    if let Some(unavailable) =
        err.downcast_ref::<crate::kiro::error::UpstreamModelUnavailableError>()
    {
        tracing::warn!(error = %err, "上游模型暂时不可用（映射为 503）");
        let mut response = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse::new(
                "overloaded_error",
                "Upstream model is temporarily unavailable. Retry later.",
            )),
        )
            .into_response();
        if let Ok(value) = unavailable.retry_after().parse::<header::HeaderValue>() {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }

    if err
        .downcast_ref::<crate::kiro::error::UpstreamTimeoutError>()
        .is_some()
    {
        tracing::warn!(error = %err, "上游响应超时（映射为 504）");
        return (
            StatusCode::GATEWAY_TIMEOUT,
            Json(ErrorResponse::new(
                "api_error",
                "Upstream timed out before returning a response.",
            )),
        )
            .into_response();
    }

    let err_str = err.to_string();

    // 上下文窗口满了（对话历史累积超出模型上下文窗口限制）
    if err_str.contains("CONTENT_LENGTH_EXCEEDS_THRESHOLD") {
        tracing::warn!(error = %err, "上游拒绝请求：上下文窗口已满（不应重试）");
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Context window is full. Reduce conversation history, system prompt, or tools.",
            )),
        )
            .into_response();
    }

    // 单次输入太长（请求体本身超出上游限制）
    if err_str.contains("Input is too long") {
        tracing::warn!(error = %err, "上游拒绝请求：输入过长（不应重试）");
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Input is too long. Reduce the size of your messages.",
            )),
        )
            .into_response();
    }

    // Bedrock client-side validation errors (tool_use <-> tool_result mismatch, invalid message sequence, etc.)
    // The root cause is the client's own messages array, not an upstream failure, so it must not map to 5xx
    // otherwise it triggers an upstream cooldown that amplifies one client error into a 30+ burst of 503s.
    // Detection is centralized in the endpoint layer (single source of truth for the markers); the provider
    // already bails out without retry on these, and this mapping is the client-facing safety net.
    if crate::kiro::endpoint::default_is_client_validation_error(&err_str) {
        tracing::warn!(
            error = %err,
            "client messages array violates the protocol (Bedrock validation; mapped to 400 to avoid a false cooldown)"
        );
        // Return a stable, client-facing message and avoid echoing the raw upstream
        // error string (which can carry request IDs or internal validation details).
        // The full error is already logged above for diagnostics.
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Invalid message sequence: tool_use and tool_result blocks must be correctly paired and ordered.".to_string(),
            )),
        )
            .into_response();
    }

    tracing::error!("Kiro API 调用失败: {}", err);
    (
        StatusCode::BAD_GATEWAY,
        Json(ErrorResponse::new(
            "api_error",
            "Upstream API request failed.",
        )),
    )
        .into_response()
}

/// 计算 Anthropic usage 口径的 input_tokens
fn resolve_usage_input_tokens(
    fallback_total_input_tokens: i32,
    context_usage_percentage: Option<f64>,
    output_tokens: i32,
    model: &str,
) -> i32 {
    token::finalize_public_input_tokens(
        fallback_total_input_tokens,
        context_usage_percentage,
        model,
        output_tokens,
    )
}

struct RequestMetering {
    /// 本地估算的 prompt 总量（统一系数）：contextUsage 不可用时的回退值
    input_tokens: i32,
    /// 本地估算的 prompt 总量（按模型系数）：只用于流式 message_start 和请求日志
    input_tokens_by_model: i32,
    cache_usage: super::cache_metering::CacheUsage,
    cache_meter: Option<super::cache_metering::SharedCacheMeter>,
}

impl RequestMetering {
    fn commit_cache(&self) {
        if let Some(cache) = &self.cache_meter {
            self.cache_usage.commit(cache);
        }
    }
}

pub(crate) fn available_models() -> Vec<Model> {
    let model = |id: &str, display_name: &str, owned_by: &str, max_tokens: i32| Model {
        id: id.to_string(),
        object: "model".to_string(),
        created: 1781481600,
        owned_by: owned_by.to_string(),
        display_name: display_name.to_string(),
        model_type: "chat".to_string(),
        context_window: super::converter::get_context_window_size(id),
        max_tokens,
    };

    let mut models = vec![
        model("auto", "Auto", "kiro", 64000),
        model("gpt-5.6-sol", "GPT-5.6 Sol", "openai", 64000),
        model("gpt-5.6-terra", "GPT-5.6 Terra", "openai", 64000),
        model("gpt-5.6-luna", "GPT-5.6 Luna", "openai", 64000),
        model("claude-sonnet-5", "Claude Sonnet 5", "anthropic", 64000),
        model("claude-opus-4.8", "Claude Opus 4.8", "anthropic", 64000),
        model("claude-opus-4.7", "Claude Opus 4.7", "anthropic", 64000),
        model("claude-opus-4.6", "Claude Opus 4.6", "anthropic", 64000),
        model("claude-sonnet-4.6", "Claude Sonnet 4.6", "anthropic", 64000),
        model("claude-opus-4.5", "Claude Opus 4.5", "anthropic", 64000),
        model("claude-sonnet-4.5", "Claude Sonnet 4.5", "anthropic", 64000),
        model("claude-sonnet-4", "Claude Sonnet 4", "anthropic", 64000),
        model("claude-haiku-4.5", "Claude Haiku 4.5", "anthropic", 64000),
        model("grok-4.7", "Grok 4.7", "xai", 64000),
        model("kimi-k3", "Kimi K3", "moonshot", 64000),
        model("deepseek-3.2", "DeepSeek v3.2", "deepseek", 64000),
        model("minimax-m2.5", "MiniMax M2.5", "minimax", 64000),
        model("minimax-m2.1", "MiniMax M2.1", "minimax", 64000),
        model("glm-5", "GLM 5", "zhipu", 64000),
        model("qwen3-coder-next", "Qwen3 Coder Next", "qwen", 64000),
        // Fable 5.x：上游 ListAvailableModels 仅暴露 5.1 / 5.2；裸 claude-fable-5
        // 已下线（请求会被判为 INVALID_MODEL_ID），故不再对外公布。
        // 点号与短横线两种 ID 都列出，便于不同客户端直接选用。
        model("claude-fable-5.1", "Claude Fable 5.1", "anthropic", 64000),
        model(
            "claude-fable-5.1-thinking",
            "Claude Fable 5.1 (Thinking)",
            "anthropic",
            64000,
        ),
        model("claude-fable-5-1", "Claude Fable 5.1", "anthropic", 64000),
        model(
            "claude-fable-5-1-thinking",
            "Claude Fable 5.1 (Thinking)",
            "anthropic",
            64000,
        ),
        model("claude-fable-5.2", "Claude Fable 5.2", "anthropic", 64000),
        model(
            "claude-fable-5.2-thinking",
            "Claude Fable 5.2 (Thinking)",
            "anthropic",
            64000,
        ),
        model("claude-fable-5-2", "Claude Fable 5.2", "anthropic", 64000),
        model(
            "claude-fable-5-2-thinking",
            "Claude Fable 5.2 (Thinking)",
            "anthropic",
            64000,
        ),
        Model {
            id: "claude-opus-5.5".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5.5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-5.5-thinking".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5.5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-5-5".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5-5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-5-5-thinking".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5-5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-5-5".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 5.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-5-5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-5-5-thinking".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 5.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-5-5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-haiku-5-5".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Haiku 5.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-haiku-5-5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-haiku-5-5-thinking".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Haiku 5.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-haiku-5-5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-5".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-5-thinking".to_string(),
            object: "model".to_string(),
            created: 1784073600, // Jul 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-5".to_string(),
            object: "model".to_string(),
            created: 1781481600, // Jun 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-5"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-5-thinking".to_string(),
            object: "model".to_string(),
            created: 1781481600, // Jun 15, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-5-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-8".to_string(),
            object: "model".to_string(),
            created: 1779897600, // May 28, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.8".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-8"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-8-thinking".to_string(),
            object: "model".to_string(),
            created: 1779897600, // May 28, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.8 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-8-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-7".to_string(),
            object: "model".to_string(),
            created: 1776276000, // Apr 16, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.7".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-7"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-7-thinking".to_string(),
            object: "model".to_string(),
            created: 1776276000, // Apr 16, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.7 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-7-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-6".to_string(),
            object: "model".to_string(),
            created: 1770163200, // Feb 4, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.6".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-6"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-6-thinking".to_string(),
            object: "model".to_string(),
            created: 1770163200, // Feb 4, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.6 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-6-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-4-6".to_string(),
            object: "model".to_string(),
            created: 1771286400, // Feb 17, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 4.6".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-4-6"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-4-6-thinking".to_string(),
            object: "model".to_string(),
            created: 1771286400, // Feb 17, 2026
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 4.6 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-4-6-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-5-20251101".to_string(),
            object: "model".to_string(),
            created: 1763942400, // Nov 24, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-5-20251101"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-opus-4-5-20251101-thinking".to_string(),
            object: "model".to_string(),
            created: 1763942400, // Nov 24, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Opus 4.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-opus-4-5-20251101-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-4-5-20250929".to_string(),
            object: "model".to_string(),
            created: 1759104000, // Sep 29, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 4.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-4-5-20250929"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-sonnet-4-5-20250929-thinking".to_string(),
            object: "model".to_string(),
            created: 1759104000, // Sep 29, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Sonnet 4.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-sonnet-4-5-20250929-thinking"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-haiku-4-5-20251001".to_string(),
            object: "model".to_string(),
            created: 1760486400, // Oct 15, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Haiku 4.5".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-haiku-4-5-20251001"),
            max_tokens: 64000,
        },
        Model {
            id: "claude-haiku-4-5-20251001-thinking".to_string(),
            object: "model".to_string(),
            created: 1760486400, // Oct 15, 2025
            owned_by: "anthropic".to_string(),
            display_name: "Claude Haiku 4.5 (Thinking)".to_string(),
            model_type: "chat".to_string(),
            context_window: super::converter::get_context_window_size("claude-haiku-4-5-20251001-thinking"),
            max_tokens: 64000,
        },
    ];

    let mut seen = std::collections::HashSet::new();
    models.retain(|model| seen.insert(model.id.clone()));
    models
}

/// GET /v1/models
///
/// 返回可用的模型列表（自动同步 Kiro 上游 ListAvailableModels，带缓存）
pub async fn get_models(State(state): State<AppState>) -> impl IntoResponse {
    tracing::info!("Received GET /v1/models request");

    let token_manager = state.kiro_provider.as_ref().map(|p| p.token_manager());
    let models = super::model_catalog::list_models(token_manager, available_models()).await;

    Json(ModelsResponse {
        object: "list".to_string(),
        data: models,
    })
}

/// POST /v1/messages
///
/// 创建消息（对话）
pub async fn post_messages(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    JsonExtractor(mut payload): JsonExtractor<MessagesRequest>,
) -> Response {
    fill_session_metadata_from_headers(&mut payload, &headers);
    // Count the image budget on inbound to provide precise diagnostics for later context-window-full errors
    let img_stats = count_image_budget(&payload);
    tracing::info!(
        model = %payload.model,
        max_tokens = %payload.max_tokens,
        stream = %payload.stream,
        message_count = %payload.messages.len(),
        image_count = %img_stats.count,
        image_total_b64_kb = %(img_stats.total_b64_bytes / 1024),
        image_largest_b64_kb = %(img_stats.largest_b64_bytes / 1024),
        "Received POST /v1/messages request"
    );
    if img_stats.total_b64_bytes > IMAGE_BUDGET_WARN_BYTES {
        tracing::warn!(
            image_count = %img_stats.count,
            image_total_b64_kb = %(img_stats.total_b64_bytes / 1024),
            "incoming image payload is large; if upstream rejects with CONTENT_LENGTH_EXCEEDS_THRESHOLD, reduce image count or use lower-resolution screenshots"
        );
    }
    let hook = UsageRecordHook::from_state(&state, key_ctx.key_id, payload.model.clone());
    if let Err(resp) = resolve_media_sources_or_reject(&mut payload, &hook).await {
        return resp;
    }
    // 检查 KiroProvider 是否可用
    let provider = match &state.kiro_provider {
        Some(p) => p.clone(),
        None => {
            tracing::error!("KiroProvider 未配置");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse::new(
                    "service_unavailable",
                    "Claude API provider not configured",
                )),
            )
                .into_response();
        }
    };

    // 思考三段核对的第一段：必须在模型名后缀覆写 thinking 之前取
    let client_effort = super::converter::describe_client_effort(&payload);
    // 检测模型名是否包含 "thinking" 后缀，若包含则覆写 thinking 配置
    override_thinking_from_model_name(&mut payload);

    warn_structured_output_with_web_search(&payload);

    // 检查是否为 WebSearch 请求
    if websearch::has_web_search_tool(&payload) {
        tracing::info!("检测到 WebSearch 工具，路由到 WebSearch 处理");

        // 估算输入 tokens
        let input_tokens = token::count_all_tokens(
            &payload.model,
            payload.system.as_deref(),
            &payload.messages,
            payload.tools.as_deref(),
        ) as i32;

        let resp = websearch::handle_websearch_request(
            provider,
            &payload,
            input_tokens,
            key_ctx.group.as_deref(),
        )
        .await;
        // WebSearch 路径走 MCP 端点，没有 credential_id 上下文，统一记 0
        let status = if resp.status().is_success() {
            "success"
        } else {
            "error"
        };
        hook.record(0, input_tokens, 0, 0, 0, 0.0, status);
        return resp;
    }

    let payload_stream = payload.stream;
    // Mixed-tools (web_search + exec...) case: web_search coexists with other tools and falls onto the normal chat path,
    // where the upstream may return a tool_use with name=web_search. Take the internal agentic loop: search internally and feed the results back.
    if websearch::has_web_search_among_tools(&payload) {
        tracing::info!(
            "detected mixed tools containing web_search, entering the web_search agentic loop"
        );
        return super::websearch_loop::run_web_search_loop(
            provider,
            payload,
            hook,
            payload_stream,
            key_ctx.group.clone(),
            state.tool_compatibility_mode(),
        )
        .await;
    }

    // output_config.format=json_schema：Kiro 无原生字段，注入 schema 指令，响应侧再提取改写。
    let structured_schema = inject_system_instruction(&mut payload);

    // 转换请求
    let stage_convert_start = Instant::now();
    let conversion_result = match convert_request_with_mode(&payload, state.tool_compatibility_mode())
    {
        Ok(result) => result,
        Err(e) => {
            let (error_type, message) = match &e {
                ConversionError::UnsupportedModel(model) => {
                    ("invalid_request_error", format!("模型不支持: {}", model))
                }
                ConversionError::EmptyMessages => {
                    ("invalid_request_error", "消息列表为空".to_string())
                }
                ConversionError::UnsupportedToolMapping(reason) => (
                    "invalid_request_error",
                    format!("工具映射不支持: {}", reason),
                ),
                ConversionError::InvalidMessageSequence(reason) => (
                    "invalid_request_error",
                    format!("消息序列无效: {}", reason),
                ),
            };
            tracing::warn!("请求转换失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(error_type, message)),
            )
                .into_response();
        }
    };

    let stage_convert_ms = stage_convert_start.elapsed();

    // Build the Kiro request. profile_arn is injected by the provider layer from the actual
    // credentials; additional_model_request_fields is already filtered by converter model support.
    let stage_serialize_start = Instant::now();
    let kiro_request = KiroRequest {
        conversation_state: conversion_result.conversation_state,
        profile_arn: None,
        additional_model_request_fields: conversion_result.additional_model_request_fields,
    };
    let upstream_thinking = conversion_result.upstream_thinking;

    let request_body = match serde_json::to_string(&kiro_request) {
        Ok(body) => body,
        Err(e) => {
            tracing::error!("序列化请求失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new(
                    "internal_error",
                    format!("序列化请求失败: {}", e),
                )),
            )
                .into_response();
        }
    };

    let stage_serialize_ms = stage_serialize_start.elapsed();

    tracing::debug!("Kiro request body: {}", request_body);

    // 在把 payload 移入延迟计量闭包之前，先取出后续仍需的标量字段。
    let is_stream = payload.stream;
    let model = payload.model.clone();

    // 检查是否启用了thinking
    let thinking_enabled = payload
        .thinking
        .as_ref()
        .map(|t| t.is_enabled())
        .unwrap_or(false);

    let tool_name_map = conversion_result.tool_name_map;
    let known_tool_names = conversion_result.known_tool_names;

    // 计量（输入 token 估算 + CacheMeter 查/写）延后到上游返回后再算，避免坐在首字
    // 关键路径上：这两项都是 O(会话长度) 的同步 CPU 工作，随对话轮数线性放大 TTFT，
    // 且结果仅在响应完成后的 trace/用量记账里消费，不参与构建上游请求。
    // 打包成一个延迟闭包，由下游 handler 在 call_api[_stream] 返回后、构建响应上下文前调用。
    let compute_metering = {
        let cache_meter = state.cache_meter.clone();
        // payload 移入闭包（此处之后不再需要 payload 本体，request_body 已序列化）
        move |credential_id: u64| -> RequestMetering {
            let estimate = token::estimate_input_tokens(
                &payload.model,
                payload.system.as_deref(),
                &payload.messages,
                payload.tools.as_deref(),
            );
            let total_input_tokens = estimate.uniform as i32;
            let mut cache_usage = cache_meter
                .as_ref()
                .map(|cache| {
                    super::cache_metering::compute_cache_usage(cache, &payload, credential_id)
                })
                .unwrap_or_default();
            // 缓存拆分的分母仍按统一系数对齐，换模型系数不改变拆分比例。
            cache_usage.align_prompt_total_estimate(total_input_tokens);
            RequestMetering {
                input_tokens: total_input_tokens,
                input_tokens_by_model: estimate.by_model as i32,
                cache_usage,
                cache_meter,
            }
        }
    };

    // tracer 提前创建一次，补记首字之前已发生的 convert/serialize 两阶段耗时，
    // 再传入下游 handler（provider 会通过 on_stage 继续追加 acquire/execute 等阶段）。
    let tracer = std::sync::Arc::new(RequestTracer::new(
        &state,
        RequestTraceOptions {
            key_ctx: key_ctx.clone(),
            model: model.clone(),
            is_stream,
        },
    ));
    tracer.mark_stage("convert", stage_convert_ms);
    tracer.mark_stage("serialize", stage_serialize_ms);
    tracer.set_thinking_request(client_effort, upstream_thinking);

    if is_stream {
        // 流式响应
        handle_stream_request(
            provider,
            &request_body,
            &model,
            compute_metering,
            thinking_enabled,
            tool_name_map,
            known_tool_names,
            hook,
            tracer,
            key_ctx.group.clone(),
            structured_schema,
        )
        .await
    } else {
        // 非流式响应：仅在配置开启时提取 thinking 块
        let extract_thinking = state.extract_thinking && thinking_enabled;
        handle_non_stream_request(
            provider,
            &request_body,
            &model,
            compute_metering,
            extract_thinking,
            tool_name_map,
            known_tool_names,
            hook,
            tracer,
            key_ctx.group.clone(),
            structured_schema,
        )
        .await
    }
}

/// 处理流式请求
async fn handle_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    // 延迟计量：在上游 call_api_stream 返回后才调用，避免把 O(会话长度) 的
    // token 估算 + CacheMeter 查写坐在首字关键路径上。
    compute_metering: impl FnOnce(u64) -> RequestMetering,
    thinking_enabled: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    known_tool_names: std::collections::HashSet<String>,
    hook: UsageRecordHook,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    structured_schema: Option<serde_json::Value>,
) -> Response {
    // 调用 Kiro API（支持多凭据故障转移）
    let call_result = match provider
        .call_api_stream(request_body, Some(tracer.as_ref()), group.as_deref())
        .await
    {
        Ok(resp) => resp,
        Err(e) => {
            // 上游整链失败：此时仍需 input_tokens 记一次 error 用量。计量在此惰性求值，
            // 不影响首字（首字已失败）。
            let metering = compute_metering(0);
            hook.record(0, metering.input_tokens, 0, 0, 0, 0.0, "error");
            // 重试链路全部失败、未开始返回内容：error_type 取最后一跳分类
            tracer.finalize(
                "error",
                last_attempt_outcome(&tracer),
                Some(&e.to_string()),
                None,
                TraceUsage::zero(),
            );
            return map_provider_error(e);
        }
    };
    let response = call_result.response;
    let credential_id = call_result.credential_id;

    // 上游已返回（首字已拿到）：此刻再做计量，不阻塞 TTFT。
    let stage_metering_start = Instant::now();
    let metering = compute_metering(credential_id);
    tracer.mark_stage("metering", stage_metering_start.elapsed());

    // 创建流处理上下文
    let mut ctx = StreamContext::new_with_thinking(
        model,
        metering.input_tokens,
        thinking_enabled,
        tool_name_map,
        known_tool_names,
    );
    ctx.message_start_input_tokens = metering.input_tokens_by_model;
    ctx.cache_usage = metering.cache_usage;
    ctx.cache_meter = metering.cache_meter;

    // 生成初始事件
    let initial_events = ctx.generate_initial_events();
    let structured = structured_schema.map(|schema| StructuredCollector::new(schema, model));

    // 创建 SSE 流
    let stream = create_sse_stream(
        response,
        ctx,
        initial_events,
        hook,
        credential_id,
        tracer,
        structured,
    );

    // 返回 SSE 响应
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .header(header::CONNECTION, "keep-alive")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// Ping 事件间隔（25秒）
const PING_INTERVAL_SECS: u64 = 25;

/// 创建 ping 事件的 SSE 字符串
/// SSE 事件是否携带实际内容：工具块开始，或非空的 text / thinking / 工具参数增量。
fn sse_event_has_content(event: &SseEvent) -> bool {
    match event.event.as_str() {
        "content_block_start" => {
            event
                .data
                .pointer("/content_block/type")
                .and_then(serde_json::Value::as_str)
                == Some("tool_use")
        }
        "content_block_delta" => ["text", "thinking", "partial_json"].iter().any(|field| {
            event
                .data
                .get("delta")
                .and_then(|delta| delta.get(*field))
                .and_then(serde_json::Value::as_str)
                .is_some_and(|value| !value.is_empty())
        }),
        _ => false,
    }
}

fn create_ping_sse() -> Bytes {
    Bytes::from("event: ping\ndata: {\"type\": \"ping\"}\n\n")
}

/// 创建 SSE 事件流
fn create_sse_stream(
    response: reqwest::Response,
    ctx: StreamContext,
    initial_events: Vec<SseEvent>,
    hook: UsageRecordHook,
    credential_id: u64,
    tracer: std::sync::Arc<RequestTracer>,
    mut structured: Option<StructuredCollector>,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    // 结构化输出模式：只先发 message_start，其余初始事件与后续内容缓冲到流结束再改写发出。
    let initial_events = match structured.as_mut() {
        Some(collector) => {
            let (sent, held) = split_initial_events(initial_events);
            collector.hold(held);
            sent
        }
        None => initial_events,
    };
    // 先发送初始事件
    let initial_stream = stream::iter(
        initial_events
            .into_iter()
            .map(|e| Ok(Bytes::from(e.to_sse_string()))),
    );

    // 然后处理 Kiro 响应流，同时每25秒发送 ping 保活
    let body_stream = response.bytes_stream();

    let processing_stream = stream::unfold(
        (body_stream, ctx, EventStreamDecoder::new(), false, interval(Duration::from_secs(PING_INTERVAL_SECS)), hook, credential_id, tracer, 0u64, structured),
        |(mut body_stream, mut ctx, mut decoder, finished, mut ping_interval, hook, credential_id, tracer, mut sent_bytes, mut structured)| async move {
            if finished {
                return None;
            }

            // 使用 select! 同时等待数据和 ping 定时器
            tokio::select! {
                // 处理数据流
                chunk_result = body_stream.next() => {
                    match chunk_result {
                        Some(Ok(chunk)) => {
                            sent_bytes += chunk.len() as u64;
                            // 解码事件
                            if let Err(e) = decoder.feed(&chunk) {
                                tracing::warn!("缓冲区溢出: {}", e);
                            }

                            let mut events = Vec::new();
                            for result in decoder.decode_iter() {
                                match result {
                                    Ok(frame) => {
                                        if let Ok(event) = Event::from_frame(frame) {
                                            let sse_events = ctx.process_kiro_event(&event);
                                            events.extend(sse_events);
                                        }
                                    }
                                    Err(e) => {
                                        tracing::warn!("解码事件失败: {}", e);
                                    }
                                }
                            }
                            // 结构化模式下内容被缓冲，首字时间在流末真正发出时再记
                            let events = match structured.as_mut() {
                                Some(collector) => {
                                    collector.hold(events);
                                    Vec::new()
                                }
                                None => {
                                    tracer.mark_first_content(&events);
                                    events
                                }
                            };

                            // 转换为 SSE 字节流
                            let bytes: Vec<Result<Bytes, Infallible>> = events
                                .into_iter()
                                .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                .collect();

                            Some((stream::iter(bytes), (body_stream, ctx, decoder, false, ping_interval, hook, credential_id, tracer, sent_bytes, structured)))
                        }
                        Some(Err(e)) => {
                            tracing::error!("读取响应流失败: {}", e);
                            // 发送最终事件并结束（记为 error）。
                            // 结构化模式下已缓冲的事件按原顺序放在前面，不做改写。
                            let mut final_events = structured
                                .as_mut()
                                .map(StructuredCollector::take_unchanged)
                                .unwrap_or_default();
                            final_events.extend(ctx.generate_interrupted_final_events());
                            record_stream_usage(&hook, &ctx, credential_id, "error");
                            tracer.capture_stream_outcome(&ctx);
                            // 已开始返回内容后上游断流：标记为 interrupted，带已发送字节数
                            tracer.finalize(
                                "interrupted",
                                Some(outcome::STREAM_INTERRUPTED),
                                Some(&e.to_string()),
                                Some(sent_bytes),
                                stream_trace_usage(&ctx),
                            );
                            let bytes: Vec<Result<Bytes, Infallible>> = final_events
                                .into_iter()
                                .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                .collect();
                            Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, hook, credential_id, tracer, sent_bytes, structured)))
                        }
                        None => {
                            // 流结束，发送最终事件（generate_final_events 内部会 finish()
                            // 累积器，据此判定是否有半截 / 非法工具调用 JSON）。
                            let final_events = ctx.generate_final_events();
                            let final_events = match structured.as_mut() {
                                Some(collector) => collector.finish(final_events),
                                None => final_events,
                            };
                            tracer.mark_first_content(&final_events);
                            tracer.capture_stream_outcome(&ctx);
                            if let Some(message) = ctx.tool_stream_refusal_message() {
                                // 拒答打断了参数已逐片转发的工具调用：以 error 结束，不记成功。
                                record_stream_usage(&hook, &ctx, credential_id, "error");
                                tracer.finalize(
                                    "error",
                                    Some("upstream_refusal"),
                                    Some(message),
                                    None,
                                    stream_trace_usage(&ctx),
                                );
                            } else if let Some(message) = ctx.tool_json_error_message() {
                                // 工具调用 JSON 半截 / 非法：实时流已回 200，无法改状态码，
                                // 只能记 error；generate_final_events 已以 `error` 事件结束且未关闭工具块。
                                record_stream_usage(&hook, &ctx, credential_id, "error");
                                tracer.finalize(
                                    "error",
                                    Some(outcome::BAD_REQUEST),
                                    Some(&message),
                                    None,
                                    stream_trace_usage(&ctx),
                                );
                            } else if ctx.has_empty_completion_error() {
                                record_stream_usage(&hook, &ctx, credential_id, "error");
                                tracer.finalize(
                                    "error",
                                    Some(outcome::EMPTY_RESPONSE),
                                    Some(UPSTREAM_EMPTY_COMPLETION_MESSAGE),
                                    None,
                                    stream_trace_usage(&ctx),
                                );
                            } else {
                                ctx.commit_cache();
                                record_stream_usage(&hook, &ctx, credential_id, "success");
                                tracer.finalize(
                                    "success",
                                    None,
                                    None,
                                    None,
                                    stream_trace_usage(&ctx),
                                );
                            }
                            let bytes: Vec<Result<Bytes, Infallible>> = final_events
                                .into_iter()
                                .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                .collect();
                            Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, hook, credential_id, tracer, sent_bytes, structured)))
                        }
                    }
                }
                // 发送 ping 保活
                _ = ping_interval.tick() => {
                    tracing::trace!("发送 ping 保活事件");
                    let bytes: Vec<Result<Bytes, Infallible>> = vec![Ok(create_ping_sse())];
                    Some((stream::iter(bytes), (body_stream, ctx, decoder, false, ping_interval, hook, credential_id, tracer, sent_bytes, structured)))
                }
            }
        },
    )
    .flatten();

    initial_stream.chain(processing_stream)
}

/// 从 StreamContext 提取最终用量并写入 hook
fn record_stream_usage(
    hook: &UsageRecordHook,
    ctx: &StreamContext,
    credential_id: u64,
    status: &str,
) {
    // 互斥分摊后的 (input, cache_creation, cache_read)，与 trace 上报口径一致。
    let (input, cache_creation, cache_read) = ctx.resolved_usage();
    hook.record(
        credential_id,
        input,
        ctx.output_tokens,
        cache_creation,
        cache_read,
        ctx.credits,
        status,
    );
}

/// 从 StreamContext 提取用量，转成 trace 行用量（与 record_stream_usage 同源）
fn stream_trace_usage(ctx: &StreamContext) -> TraceUsage {
    let (input, cache_creation, cache_read) = ctx.resolved_usage();
    TraceUsage {
        input_tokens: input.max(0) as u64,
        output_tokens: ctx.output_tokens.max(0) as u64,
        cache_creation_tokens: cache_creation.max(0) as u64,
        cache_read_tokens: cache_read.max(0) as u64,
        credits: if ctx.credits.is_finite() && ctx.credits > 0.0 {
            ctx.credits
        } else {
            0.0
        },
        source: Some(usage_source_of(&ctx.cache_usage)),
        input_estimate_uniform: Some(ctx.input_tokens.max(0) as u64),
        input_estimate_by_model: Some(ctx.message_start_input_tokens.max(0) as u64),
    }
}

/// 处理非流式请求
async fn handle_non_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    // 延迟计量：上游返回后才求值，不阻塞响应（见 handle_stream_request 同款说明）。
    compute_metering: impl FnOnce(u64) -> RequestMetering,
    thinking_enabled: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    // 非流式路径直接处理结构化 Event::ToolUse，不经过 <invoke> 文本嗅探，
    // 因此这里不需要工具表校验；保留参数以对齐调用方签名。
    _known_tool_names: std::collections::HashSet<String>,
    hook: UsageRecordHook,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    structured_schema: Option<serde_json::Value>,
) -> Response {
    // 调用 Kiro API（支持多凭据故障转移）
    let call_result = match provider
        .call_api(request_body, Some(tracer.as_ref()), group.as_deref())
        .await
    {
        Ok(resp) => resp,
        Err(e) => {
            // 上游整链失败：惰性求值计量记一次 error 用量（不影响响应，已失败）。
            let metering = compute_metering(0);
            hook.record(0, metering.input_tokens, 0, 0, 0, 0.0, "error");
            tracer.finalize(
                "error",
                last_attempt_outcome(&tracer),
                Some(&e.to_string()),
                None,
                TraceUsage::zero(),
            );
            return map_provider_error(e);
        }
    };

    let response = call_result.response;
    let credential_id = call_result.credential_id;

    // 上游已返回：此刻求值计量，不阻塞响应返回。
    let stage_metering_start = Instant::now();
    let metering = compute_metering(credential_id);
    let input_tokens = metering.input_tokens;
    tracer.mark_stage("metering", stage_metering_start.elapsed());

    // 读取响应体
    let stage_decode_start = Instant::now();
    let body_bytes = match response.bytes().await {
        Ok(bytes) => bytes,
        Err(e) => {
            tracing::error!("读取响应体失败: {}", e);
            hook.record(credential_id, input_tokens, 0, 0, 0, 0.0, "error");
            tracer.finalize(
                "interrupted",
                Some(outcome::STREAM_INTERRUPTED),
                Some(&e.to_string()),
                None,
                TraceUsage::zero(),
            );
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse::new(
                    "api_error",
                    format!("读取响应失败: {}", e),
                )),
            )
                .into_response();
        }
    };

    // 解析事件流：按块边喂边解，整体大小不受 16MB 解码缓冲限制。
    // 单帧超限、解码器连续出错停止、或末尾是半截帧时，响应不完整，直接报错，
    // 不把已解出的部分当作正常完成返回。
    let frames = match EventStreamDecoder::decode_complete(&body_bytes).and_then(|frames| {
        match frames.last() {
            Some(Err(crate::kiro::parser::error::ParseError::Incomplete { available, .. })) => {
                Err(crate::kiro::parser::error::ParseError::Incomplete {
                    needed: 0,
                    available: *available,
                })
            }
            _ => Ok(frames),
        }
    }) {
        Ok(frames) => frames,
        Err(e) => {
            tracing::error!(body_len = body_bytes.len(), "非流式响应解码失败: {}", e);
            hook.record(credential_id, input_tokens, 0, 0, 0, 0.0, "error");
            tracer.finalize(
                "interrupted",
                Some(outcome::STREAM_INTERRUPTED),
                Some(&e.to_string()),
                None,
                TraceUsage::zero(),
            );
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse::new(
                    "api_error",
                    format!("上游响应不完整，解码失败: {}", e),
                )),
            )
                .into_response();
        }
    };

    let mut text_content = String::new();
    let mut native_thinking = String::new();
    let mut native_thinking_signature: Option<String> = None;
    let mut native_redacted_thinking: Vec<String> = Vec::new();
    let mut tool_uses: Vec<serde_json::Value> = Vec::new();
    let mut has_tool_use = false;
    let mut stop_reason = "end_turn".to_string();
    // 上游内容过滤拒答。拒答是终态，循环结束后统一覆盖其它 stop_reason。
    let mut refusal: Option<super::stream::UpstreamRefusal> = None;
    // Kiro 上下文占用百分比，是最终输入计费的首要依据。
    let mut context_usage_percentage: Option<f64> = None;
    // meteringEvent 上报的 credit 计费量（上游真实下发）；
    // input/cache_* 的互斥分摊在拿到 total 真值后由 cache_usage 完成。
    let mut credits: f64 = 0.0;

    // 工具调用参数 JSON 累积器：按 tool_use_id 缓冲分片，stop 时整体解析。
    // 半截 / 非法 JSON 显式暴露为错误（返回 502），不再静默回退 {} 或丢弃。
    let mut tool_accumulator = super::stream::ToolJsonAccumulator::new();
    let mut tool_json_error: Option<super::stream::ToolJsonAccumulatorError> = None;

    for result in frames {
        match result {
            Ok(frame) => {
                if let Ok(event) = Event::from_frame(frame) {
                    match event {
                        Event::AssistantResponse(resp) => {
                            text_content.push_str(&resp.content);
                        }
                        Event::ReasoningContent(reasoning) => {
                            if let Some(text) = reasoning.text
                                && !text.is_empty()
                            {
                                native_thinking.push_str(&text);
                            }
                            if let Some(signature) = reasoning.signature
                                && !signature.is_empty()
                            {
                                native_thinking_signature = Some(signature);
                            }
                            if let Some(redacted) = reasoning.redacted_content
                                && !redacted.is_empty()
                            {
                                native_redacted_thinking.push(redacted);
                            }
                        }
                        Event::Metadata(metadata) => {
                            if metadata.is_content_filtered() {
                                tracing::warn!(
                                    "上游模型因内容策略拒绝响应: {}",
                                    metadata.refusal_detail()
                                );
                                refusal = Some(super::stream::UpstreamRefusal::from_metadata(&metadata));
                            } else {
                                tracing::debug!(
                                    stop_reason = ?metadata.stop_reason,
                                    "收到 Kiro metadataEvent"
                                );
                                if let Some(reason) = metadata.native_truncation_stop_reason() {
                                    stop_reason = reason.to_string();
                                }
                            }
                        }
                        Event::ToolUse(tool_use) => {
                            has_tool_use = true;
                            match tool_accumulator.push(&tool_use, &tool_name_map) {
                                Ok(Some(completed)) => {
                                    tool_uses.push(completed.to_anthropic_block());
                                }
                                Ok(None) => {}
                                Err(e) => {
                                    tracing::error!("{}", e);
                                    tool_json_error = Some(e);
                                }
                            }
                        }
                        Event::ContextUsage(context_usage) => {
                            context_usage_percentage = Some(context_usage.context_usage_percentage);
                            // 上下文使用量达到 100% 时，设置 stop_reason 为 model_context_window_exceeded
                            if context_usage.context_usage_percentage >= 100.0 {
                                stop_reason = "model_context_window_exceeded".to_string();
                            }
                            tracing::debug!(
                                "收到 contextUsageEvent: {}%",
                                context_usage.context_usage_percentage
                            );
                        }
                        Event::Metering(metering) => {
                            // 上游只下发 credit；token / cache 字段不存在
                            credits += metering.usage;
                            tracing::debug!("metering credits +{:.6}", metering.usage);
                        }
                        Event::Exception { exception_type, .. } => {
                            if exception_type == "ContentLengthExceededException" {
                                stop_reason = "max_tokens".to_string();
                            }
                        }
                        Event::Error {
                            error_code,
                            error_message,
                        } => {
                            tracing::warn!(
                                error_code = %error_code,
                                error_message = %error_message,
                                "收到上游错误事件"
                            );
                        }
                        Event::Unknown {
                            event_type,
                            payload,
                        } => {
                            // 仅 trace 级输出原始 payload，用于诊断上游新增事件类型。
                            tracing::trace!(
                                event_type = %event_type,
                                payload = %String::from_utf8_lossy(&payload),
                                "收到未知 Kiro 事件"
                            );
                        }
                    }
                }
            }
            Err(e) => {
                tracing::warn!("解码事件失败: {}", e);
            }
        }
    }

    // 拒答是终态：不论之后是否还收到上下文用量 100% / ContentLengthExceededException，
    // 都以 refusal 结束；被打断的半截工具调用直接丢弃，不当作上游 JSON 错误。
    let (refusal_explanation, stop_details) = if let Some(refusal) = refusal {
        stop_reason = super::stream::REFUSAL_STOP_REASON.to_string();
        tool_json_error = None;
        (Some(refusal.explanation), refusal.stop_details)
    } else {
        // 收尾：若仍有未收到 stop=true 的工具调用缓冲（上游在参数写到一半时截断），
        // finish() 返回 IncompleteJson。已有错误则保持不变。
        if tool_json_error.is_none()
            && let Err(e) = tool_accumulator.finish()
        {
            tracing::error!("{}", e);
            tool_json_error = Some(e);
        }
        (None, None)
    };

    // 工具调用 JSON 半截 / 非法：非流式路径尚未发送任何字节，直接回 502，
    // 明确暴露上游问题，而不是把无法解析的参数当成完整调用返回。
    if let Some(err) = tool_json_error {
        let message = err.message();
        hook.record(credential_id, input_tokens, 0, 0, 0, 0.0, "error");
        tracer.finalize(
            "error",
            Some(outcome::BAD_REQUEST),
            Some(&message),
            None,
            TraceUsage::zero(),
        );
        return (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse::new("upstream_tool_json_error", message)),
        )
            .into_response();
    }

    // 确定 stop_reason（拒答时 stop_reason 已是 refusal，不会被改写）
    if has_tool_use && stop_reason == "end_turn" {
        stop_reason = "tool_use".to_string();
    }

    // 剥离混入文本的字面 <tool_use> XML 泄漏（非流式：整段文本已就绪，一次性剥离）。
    let text_content = crate::kiro::model::events::strip_tool_use_xml_leaks(&text_content);
    // 非流式响应没有经过 StreamContext 的逐事件出口，这里复用同一套短 token 复读熔断，
    // 防止退化 thinking / text 在一次性响应中把垃圾完整带回客户端和下一轮上下文。
    let text_content =
        super::stream::collapse_repeated_short_line_floods(&text_content).into_owned();
    let native_thinking =
        super::stream::collapse_repeated_short_line_floods(&native_thinking).into_owned();

    // 记录上游实际返回的思考形式（客户端未启用 thinking 时原生推理被网关丢弃，记为 suppressed）
    {
        use crate::admin::trace_db::returned_thinking_mode as rtm;
        let native_chars = native_thinking.chars().count() as u64;
        let redacted_chars: u64 = native_redacted_thinking
            .iter()
            .map(|r| r.chars().count() as u64)
            .sum();
        let returned = if !thinking_enabled && native_chars + redacted_chars > 0 {
            Some((rtm::SUPPRESSED, native_chars + redacted_chars))
        } else if native_chars > 0 {
            Some((rtm::NATIVE, native_chars + redacted_chars))
        } else if redacted_chars > 0 {
            Some((rtm::REDACTED, redacted_chars))
        } else if thinking_enabled {
            super::stream::extract_thinking_from_complete_text(&text_content)
                .0
                .map(|t| (rtm::TAG, t.chars().count() as u64))
                .filter(|(_, n)| *n > 0)
        } else {
            None
        };
        if let Some((mode, chars)) = returned {
            tracer.set_returned_thinking(mode, chars);
        }
    }
    tracer.set_stop_reason(stop_reason.clone());

    // 构建响应内容
    let mut content = build_non_stream_content(
        thinking_enabled,
        text_content,
        native_thinking,
        native_thinking_signature,
        native_redacted_thinking,
    );
    content.extend(tool_uses);

    // 拒答且没有任何正文 / 工具调用：把说明补成可见文本，让不认识 `stop_details`
    // 的客户端也能看到原因。已有输出时不往半截回答后面追加拒答文案。
    if let Some(explanation) = refusal_explanation
        && !has_visible_output(&content)
    {
        content.push(json!({ "type": "text", "text": explanation }));
    }

    if content.is_empty() && stop_reason == "end_turn" {
        tracing::warn!("上游响应正常结束，但没有产生任何 assistant 内容");
        tracer.mark_stage("decode", stage_decode_start.elapsed());
        let total_input_tokens =
            resolve_usage_input_tokens(input_tokens, context_usage_percentage, 0, model);
        let resolved_cache = metering
            .cache_usage
            .resolve_against_total(total_input_tokens);
        hook.record(
            credential_id,
            resolved_cache.input,
            0,
            resolved_cache.creation,
            resolved_cache.read,
            credits,
            "error",
        );
        tracer.finalize(
            "error",
            Some(outcome::EMPTY_RESPONSE),
            Some(UPSTREAM_EMPTY_COMPLETION_MESSAGE),
            None,
            TraceUsage {
                input_tokens: resolved_cache.input.max(0) as u64,
                output_tokens: 0,
                cache_creation_tokens: resolved_cache.creation.max(0) as u64,
                cache_read_tokens: resolved_cache.read.max(0) as u64,
                credits: if credits.is_finite() && credits > 0.0 {
                    credits
                } else {
                    0.0
                },
                source: Some(usage_source_of(&metering.cache_usage)),
                input_estimate_uniform: Some(input_tokens.max(0) as u64),
                input_estimate_by_model: Some(metering.input_tokens_by_model.max(0) as u64),
            },
        );
        return (
            StatusCode::BAD_GATEWAY,
            Json(ErrorResponse::new(
                "api_error",
                UPSTREAM_EMPTY_COMPLETION_MESSAGE,
            )),
        )
            .into_response();
    }

    // 估算输出 tokens（上游不下发 token，全部走估算）
    let output_tokens = token::estimate_output_tokens(&content);

    // 输入 tokens 优先使用 Kiro contextUsage 直接换算，缺失时回退请求计数。
    let total_input_tokens =
        resolve_usage_input_tokens(input_tokens, context_usage_percentage, output_tokens, model);
    // 互斥分摊：input + cache_creation + cache_read == total
    let resolved_cache = metering
        .cache_usage
        .resolve_against_total(total_input_tokens);
    let final_input_tokens = resolved_cache.input;
    let cache_creation_tokens = resolved_cache.creation;
    let cache_read_tokens = resolved_cache.read;

    // 构建 Anthropic 响应
    let mut response_body = json!({
        "id": format!("msg_{}", Uuid::new_v4().to_string().replace('-', "")),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": final_input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "cache_read_input_tokens": cache_read_tokens,
            "cache_creation": {
                "ephemeral_5m_input_tokens": resolved_cache.creation_5m,
                "ephemeral_1h_input_tokens": resolved_cache.creation_1h
            }
        }
    });
    // 官方约定：非流式拒答时 `stop_details` 位于响应体顶层。
    if let Some(details) = stop_details {
        response_body["stop_details"] = details;
    }
    if let Some(schema) = &structured_schema {
        rewrite_message_json(&mut response_body, schema, model);
    }

    // decode=读响应体 + 解析事件流的耗时（非流式路径）
    tracer.mark_stage("decode", stage_decode_start.elapsed());
    let source = usage_source_of(&metering.cache_usage);
    let input_tokens_by_model = metering.input_tokens_by_model;
    metering.commit_cache();
    hook.record(
        credential_id,
        final_input_tokens,
        output_tokens,
        cache_creation_tokens,
        cache_read_tokens,
        credits,
        "success",
    );
    tracer.finalize(
        "success",
        None,
        None,
        None,
        TraceUsage {
            input_tokens: final_input_tokens.max(0) as u64,
            output_tokens: output_tokens.max(0) as u64,
            cache_creation_tokens: cache_creation_tokens.max(0) as u64,
            cache_read_tokens: cache_read_tokens.max(0) as u64,
            credits: if credits.is_finite() && credits > 0.0 {
                credits
            } else {
                0.0
            },
            source: Some(source),
            input_estimate_uniform: Some(input_tokens.max(0) as u64),
            input_estimate_by_model: Some(input_tokens_by_model.max(0) as u64),
        },
    );
    (StatusCode::OK, Json(response_body)).into_response()
}

/// content 里是否已有客户端可见的输出（正文或工具调用）；thinking 块不算。
fn has_visible_output(content: &[serde_json::Value]) -> bool {
    content.iter().any(|block| {
        match block.get("type").and_then(|v| v.as_str()) {
            Some("text") => block
                .get("text")
                .and_then(|v| v.as_str())
                .is_some_and(|text| !text.trim().is_empty()),
            Some("tool_use") => true,
            _ => false,
        }
    })
}

fn build_non_stream_content(
    thinking_enabled: bool,
    text_content: String,
    native_thinking: String,
    native_thinking_signature: Option<String>,
    native_redacted_thinking: Vec<String>,
) -> Vec<serde_json::Value> {
    let mut content = Vec::new();
    let has_native_thinking = !native_thinking.is_empty();

    if thinking_enabled {
        if has_native_thinking {
            let mut block = json!({
                "type": "thinking",
                "thinking": native_thinking.clone(),
            });
            if let Some(signature) = native_thinking_signature {
                block["signature"] = serde_json::Value::String(signature);
            }
            content.push(block);
        } else {
            // 从完整文本中提取 thinking 块，兼容旧的 <thinking> 文本路径。
            let (thinking, remaining_text) =
                super::stream::extract_thinking_from_complete_text(&text_content);

            if let Some(thinking_text) = thinking {
                content.push(json!({
                    "type": "thinking",
                    "thinking": thinking_text,
                }));
            }

            if !remaining_text.is_empty() {
                content.push(json!({
                    "type": "text",
                    "text": remaining_text
                }));
            }
        }

        for redacted in native_redacted_thinking {
            content.push(json!({
                "type": "redacted_thinking",
                "data": redacted
            }));
        }

        if has_native_thinking && !text_content.is_empty() {
            content.push(json!({
                "type": "text",
                "text": text_content
            }));
        }
    } else if !text_content.is_empty() {
        content.push(json!({
            "type": "text",
            "text": text_content
        }));
    }
    // 原生 reasoning 绝不能被重新标记为普通 text。thinking 关闭且没有可见输出
    // 时保留空 content（工具块由调用方追加）：否则客户端下一轮回传的 text 会
    // 把推理原文带进历史正文，绕过本次修复并再次触发上游拒答。
    content
}

/// 检测模型名是否包含 "thinking" 后缀，若包含则覆写 thinking 配置
///
/// - Opus 4.6：覆写为 adaptive 类型
/// - 其他模型：覆写为 enabled 类型
/// - budget_tokens 固定为 20000
fn override_thinking_from_model_name(payload: &mut MessagesRequest) {
    let model_lower = payload.model.to_lowercase();
    if !model_lower.contains("thinking") {
        return;
    }

    let is_opus_4_6 = model_lower.contains("opus")
        && (model_lower.contains("4-6") || model_lower.contains("4.6"));

    let thinking_type = if is_opus_4_6 { "adaptive" } else { "enabled" };

    tracing::info!(
        model = %payload.model,
        thinking_type = thinking_type,
        "模型名包含 thinking 后缀，覆写 thinking 配置"
    );

    payload.thinking = Some(Thinking {
        thinking_type: thinking_type.to_string(),
        budget_tokens: 20000,
    });

    if is_opus_4_6 {
        // 只覆写思考强度，保留请求里可能带的结构化输出 format。
        let format = payload.output_config.take().and_then(|config| config.format);
        payload.output_config = Some(OutputConfig {
            effort: "high".to_string(),
            format,
        });
    }
}

/// web_search 路径（纯 web_search 与混合工具循环）暂不支持结构化输出：请求按普通方式处理，
/// 这里只记一条 warn，避免调用方拿到自由文本却无从排查。
fn warn_structured_output_with_web_search(payload: &MessagesRequest) {
    let wants_schema = payload
        .output_config
        .as_ref()
        .and_then(|config| config.json_schema())
        .is_some();
    if wants_schema
        && (websearch::has_web_search_tool(payload)
            || websearch::has_web_search_among_tools(payload))
    {
        tracing::warn!(
            model = %payload.model,
            "structured output: output_config.format is not supported together with web_search; the reply is returned unchanged"
        );
    }
}

/// 请求体没带 metadata.user_id 时，用会话亲和请求头（x-session-affinity / x-session-id 等）补上。
/// pi-ai 系客户端（例如 DeepSeek Harness）不发 metadata.user_id，只在请求头里带会话 id。
/// 不补的话 conversationId 退回内容派生，按会话固定账号的粘性路由可能漂移。
/// 客户端自己带了 user_id 时不覆盖。
fn fill_session_metadata_from_headers(payload: &mut MessagesRequest, headers: &HeaderMap) {
    let has_user_id = payload
        .metadata
        .as_ref()
        .and_then(|m| m.user_id.as_deref())
        .is_some_and(|s| !s.trim().is_empty());
    if has_user_id {
        return;
    }
    if let Some(metadata) = crate::openai::handlers::resolve_session_metadata(None, headers) {
        payload.metadata = Some(metadata);
    }
}

/// POST /v1/messages/count_tokens
///
/// 计算消息的 token 数量
pub async fn count_tokens(
    Extension(_key_ctx): Extension<KeyContext>,
    JsonExtractor(mut payload): JsonExtractor<CountTokensRequest>,
) -> impl IntoResponse {
    tracing::info!(
        model = %payload.model,
        message_count = %payload.messages.len(),
        "Received POST /v1/messages/count_tokens request"
    );
    // 结构化输出会在 system 末尾注入 schema 指令，估算时一并计入。
    append_schema_instruction(payload.output_config.as_ref(), &mut payload.system);

    let total_tokens = token::count_all_tokens(
        &payload.model,
        payload.system.as_deref(),
        &payload.messages,
        payload.tools.as_deref(),
    ) as i32;

    Json(CountTokensResponse {
        input_tokens: total_tokens.max(1) as i32,
    })
}

/// POST /cc/v1/messages
///
/// Claude Code 兼容端点。流式响应与 /v1/messages 一样边收边发：
/// message_start 的 usage 以本地估算的总量做缓存拆分，最终 message_delta.usage
/// 以上游精确总量做同样的拆分。
pub async fn post_messages_cc(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    JsonExtractor(mut payload): JsonExtractor<MessagesRequest>,
) -> Response {
    fill_session_metadata_from_headers(&mut payload, &headers);
    tracing::info!(
        model = %payload.model,
        max_tokens = %payload.max_tokens,
        stream = %payload.stream,
        message_count = %payload.messages.len(),
        "Received POST /cc/v1/messages request"
    );
    let hook = UsageRecordHook::from_state(&state, key_ctx.key_id, payload.model.clone());
    if let Err(resp) = resolve_media_sources_or_reject(&mut payload, &hook).await {
        return resp;
    }

    // 检查 KiroProvider 是否可用
    let provider = match &state.kiro_provider {
        Some(p) => p.clone(),
        None => {
            tracing::error!("KiroProvider 未配置");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse::new(
                    "service_unavailable",
                    "Claude API provider not configured",
                )),
            )
                .into_response();
        }
    };

    // 思考三段核对的第一段：必须在模型名后缀覆写 thinking 之前取
    let client_effort = super::converter::describe_client_effort(&payload);
    // 检测模型名是否包含 "thinking" 后缀，若包含则覆写 thinking 配置
    override_thinking_from_model_name(&mut payload);

    warn_structured_output_with_web_search(&payload);

    // 检查是否为 WebSearch 请求
    if websearch::has_web_search_tool(&payload) {
        tracing::info!("检测到 WebSearch 工具，路由到 WebSearch 处理");

        // 估算输入 tokens
        let input_tokens = token::count_all_tokens(
            &payload.model,
            payload.system.as_deref(),
            &payload.messages,
            payload.tools.as_deref(),
        ) as i32;

        let resp = websearch::handle_websearch_request(
            provider,
            &payload,
            input_tokens,
            key_ctx.group.as_deref(),
        )
        .await;
        let status = if resp.status().is_success() {
            "success"
        } else {
            "error"
        };
        hook.record(0, input_tokens, 0, 0, 0, 0.0, status);
        return resp;
    }

    let payload_stream = payload.stream;
    // Mixed-tools (web_search + exec...) case: web_search coexists with other tools and falls onto the normal chat path,
    // where the upstream may return a tool_use with name=web_search. Take the internal agentic loop: search internally and feed the results back.
    if websearch::has_web_search_among_tools(&payload) {
        tracing::info!(
            "detected mixed tools containing web_search, entering the web_search agentic loop"
        );
        return super::websearch_loop::run_web_search_loop(
            provider,
            payload,
            hook,
            payload_stream,
            key_ctx.group.clone(),
            state.tool_compatibility_mode(),
        )
        .await;
    }

    // output_config.format=json_schema：Kiro 无原生字段，注入 schema 指令，响应侧再提取改写。
    let structured_schema = inject_system_instruction(&mut payload);

    // 转换请求
    let stage_convert_start = Instant::now();
    let conversion_result = match convert_request_with_mode(&payload, state.tool_compatibility_mode())
    {
        Ok(result) => result,
        Err(e) => {
            let (error_type, message) = match &e {
                ConversionError::UnsupportedModel(model) => {
                    ("invalid_request_error", format!("模型不支持: {}", model))
                }
                ConversionError::EmptyMessages => {
                    ("invalid_request_error", "消息列表为空".to_string())
                }
                ConversionError::UnsupportedToolMapping(reason) => (
                    "invalid_request_error",
                    format!("工具映射不支持: {}", reason),
                ),
                ConversionError::InvalidMessageSequence(reason) => (
                    "invalid_request_error",
                    format!("消息序列无效: {}", reason),
                ),
            };
            tracing::warn!("请求转换失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(error_type, message)),
            )
                .into_response();
        }
    };

    let stage_convert_ms = stage_convert_start.elapsed();

    // Build the Kiro request. profile_arn is injected by the provider layer from the actual
    // credentials; additional_model_request_fields is already filtered by converter model support.
    let stage_serialize_start = Instant::now();
    let kiro_request = KiroRequest {
        conversation_state: conversion_result.conversation_state,
        profile_arn: None,
        additional_model_request_fields: conversion_result.additional_model_request_fields,
    };
    let upstream_thinking = conversion_result.upstream_thinking;

    let request_body = match serde_json::to_string(&kiro_request) {
        Ok(body) => body,
        Err(e) => {
            tracing::error!("序列化请求失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new(
                    "internal_error",
                    format!("序列化请求失败: {}", e),
                )),
            )
                .into_response();
        }
    };

    let stage_serialize_ms = stage_serialize_start.elapsed();

    tracing::debug!("Kiro request body: {}", request_body);

    // 在把 payload 移入延迟计量闭包之前，先取出后续仍需的标量字段。
    let is_stream = payload.stream;
    let model = payload.model.clone();

    // 检查是否启用了thinking
    let thinking_enabled = payload
        .thinking
        .as_ref()
        .map(|t| t.is_enabled())
        .unwrap_or(false);

    let tool_name_map = conversion_result.tool_name_map;
    let known_tool_names = conversion_result.known_tool_names;

    // 计量延后到上游返回后再算，避免坐在首字关键路径上（详见 stream_request 同款说明）。
    let compute_metering = {
        let cache_meter = state.cache_meter.clone();
        move |credential_id: u64| -> RequestMetering {
            let estimate = token::estimate_input_tokens(
                &payload.model,
                payload.system.as_deref(),
                &payload.messages,
                payload.tools.as_deref(),
            );
            let total_input_tokens = estimate.uniform as i32;
            let mut cache_usage = cache_meter
                .as_ref()
                .map(|cache| {
                    super::cache_metering::compute_cache_usage(cache, &payload, credential_id)
                })
                .unwrap_or_default();
            // 缓存拆分的分母仍按统一系数对齐，换模型系数不改变拆分比例。
            cache_usage.align_prompt_total_estimate(total_input_tokens);
            RequestMetering {
                input_tokens: total_input_tokens,
                input_tokens_by_model: estimate.by_model as i32,
                cache_usage,
                cache_meter,
            }
        }
    };

    // tracer 提到分支前创建一次，先补记 convert/serialize 两个阶段耗时（发生在 tracer 之前）。
    let tracer = std::sync::Arc::new(RequestTracer::new(
        &state,
        RequestTraceOptions {
            key_ctx: key_ctx.clone(),
            model: model.clone(),
            is_stream,
        },
    ));
    tracer.mark_stage("convert", stage_convert_ms);
    tracer.mark_stage("serialize", stage_serialize_ms);
    tracer.set_thinking_request(client_effort, upstream_thinking);

    if is_stream {
        // 流式响应：与 /v1/messages 相同的实时流。message_start 的 usage 先按本地估算
        // 的总量拆分，最终 message_delta 按上游精确总量拆分。
        handle_stream_request(
            provider,
            &request_body,
            &model,
            compute_metering,
            thinking_enabled,
            tool_name_map,
            known_tool_names,
            hook,
            tracer,
            key_ctx.group.clone(),
            structured_schema,
        )
        .await
    } else {
        // 非流式响应：仅在配置开启时提取 thinking 块
        let extract_thinking = state.extract_thinking && thinking_enabled;
        handle_non_stream_request(
            provider,
            &request_body,
            &model,
            compute_metering,
            extract_thinking,
            tool_name_map,
            known_tool_names,
            hook,
            tracer,
            key_ctx.group.clone(),
            structured_schema,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage_hook_for(
        keys: &std::sync::Arc<crate::admin::client_keys::ClientKeyManager>,
        key_id: u64,
    ) -> UsageRecordHook {
        UsageRecordHook {
            recorder: None,
            aggregator: None,
            client_keys: Some(keys.clone()),
            key_id,
            model: "claude-sonnet-4.5".to_string(),
            started_at: Instant::now(),
        }
    }

    #[test]
    fn count_tokens_includes_structured_output_instruction() {
        let request = |output_config: serde_json::Value| -> CountTokensRequest {
            serde_json::from_value(json!({
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Is the goal done?"}],
                "output_config": output_config
            }))
            .unwrap()
        };
        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]});
        let mut with_format = request(json!({"format": {"type": "json_schema", "schema": schema}}));
        assert!(append_schema_instruction(with_format.output_config.as_ref(), &mut with_format.system).is_some());
        let system = with_format.system.as_ref().unwrap();
        assert_eq!(system.len(), 1);
        assert!(system[0].text.contains("\"ok\""));
        // 不带 format：不注入
        let mut plain = request(json!({"effort": "high"}));
        assert!(append_schema_instruction(plain.output_config.as_ref(), &mut plain.system).is_none());
        assert!(plain.system.is_none());
        // output_config 不会被转发给外部 count_tokens API
        assert!(serde_json::to_value(&with_format).unwrap().get("output_config").is_none());
    }

    #[test]
    fn opus_4_6_thinking_override_keeps_output_format() {
        let mut payload: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-6-thinking",
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        }))
        .unwrap();
        override_thinking_from_model_name(&mut payload);
        let config = payload.output_config.as_ref().unwrap();
        assert_eq!(config.effort, "high");
        assert!(config.json_schema().is_some());
        assert!(inject_system_instruction(&mut payload).is_some());
    }

    #[test]
    fn session_headers_fill_metadata_without_overriding_body() {
        let make = || -> MessagesRequest {
            serde_json::from_value(json!({
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap()
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-session-affinity",
            "session-0b4445e1-f5be-49e1-87ce-62bbc28ad705".parse().unwrap(),
        );
        let mut req = make();
        fill_session_metadata_from_headers(&mut req, &headers);
        assert_eq!(
            req.metadata.unwrap().user_id.as_deref(),
            Some("session_0b4445e1-f5be-49e1-87ce-62bbc28ad705")
        );

        let mut x_id = HeaderMap::new();
        x_id.insert(
            "x-session-id",
            "67e55044-10b1-426f-9247-bb680e5fe0c8".parse().unwrap(),
        );
        let mut req = make();
        fill_session_metadata_from_headers(&mut req, &x_id);
        assert_eq!(
            req.metadata.unwrap().user_id.as_deref(),
            Some("session_67e55044-10b1-426f-9247-bb680e5fe0c8")
        );

        let own = "user_x_account__session_123e4567-e89b-12d3-a456-426614174000";
        let mut req = make();
        req.metadata = Some(super::super::types::Metadata {
            user_id: Some(own.to_string()),
        });
        fill_session_metadata_from_headers(&mut req, &headers);
        assert_eq!(req.metadata.unwrap().user_id.as_deref(), Some(own));

        let mut req = make();
        fill_session_metadata_from_headers(&mut req, &HeaderMap::new());
        assert!(req.metadata.is_none());
    }

    #[test]
    fn visible_output_ignores_thinking_and_blank_text() {
        assert!(!has_visible_output(&[]));
        assert!(!has_visible_output(&[
            json!({"type": "thinking", "thinking": "hmm"}),
            json!({"type": "redacted_thinking", "data": "x"}),
            json!({"type": "text", "text": "  \n"}),
        ]));
        assert!(has_visible_output(&[json!({"type": "text", "text": "hi"})]));
        assert!(has_visible_output(&[
            json!({"type": "thinking", "thinking": "hmm"}),
            json!({"type": "tool_use", "id": "toolu_1", "name": "exec", "input": {}}),
        ]));
    }

    #[test]
    fn system_key_usage_is_recorded_on_success() {
        // 回归：系统 Key 固定 id=0，过去被 `key_id != 0` 排除，token / credits 永远是 0。
        let keys = std::sync::Arc::new(crate::admin::client_keys::ClientKeyManager::new());
        keys.ensure_system_key("默认密钥".into(), None, "sk-kiro-abc".into());
        let regular = keys.create("regular".to_string(), None, None);

        usage_hook_for(&keys, 0).record(1, 100, 50, 7, 9, 1.5, "success");
        usage_hook_for(&keys, regular.id).record(1, 10, 5, 0, 0, 0.25, "success");

        let list = keys.list();
        let system = list.iter().find(|k| k.id == 0).unwrap();
        assert_eq!(system.total_input_tokens, 100);
        assert_eq!(system.total_output_tokens, 50);
        assert_eq!(system.total_cache_creation_tokens, 7);
        assert_eq!(system.total_cache_read_tokens, 9);
        assert!((system.total_credits - 1.5).abs() < 1e-9);
        let regular = list.iter().find(|k| k.id == regular.id).unwrap();
        assert_eq!(regular.total_input_tokens, 10);
        assert_eq!(regular.total_output_tokens, 5);
    }

    #[test]
    fn failed_requests_do_not_accumulate_key_usage() {
        let keys = std::sync::Arc::new(crate::admin::client_keys::ClientKeyManager::new());
        keys.ensure_system_key("默认密钥".into(), None, "sk-kiro-abc".into());

        usage_hook_for(&keys, 0).record(1, 100, 50, 0, 0, 1.0, "error");

        let list = keys.list();
        let system = list.iter().find(|k| k.id == 0).unwrap();
        assert_eq!(system.total_input_tokens, 0);
        assert_eq!(system.total_output_tokens, 0);
        assert_eq!(system.total_credits, 0.0);
    }

    #[test]
    fn bedrock_client_validation_errors_map_to_400() {
        // 客户端校验错误必须映射为 400（而非 5xx），否则会被 provider 当作上游
        // 瞬态错误触发冷却，放大成 503 风暴。识别逻辑集中在 endpoint 层。
        for needle in [
            // 精确 reason（provider 错误串里嵌着上游 body）
            "非流式 API 请求失败: 500 {\"reason\":\"TOOL_USE_RESULT_MISMATCH\"}",
            // message 级特异短语（纯文本报文）
            "Expected toolResult blocks but found none",
        ] {
            let resp = map_provider_error(anyhow::anyhow!(needle.to_string()));
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "错误串 `{needle}` 应映射为 400"
            );
        }
    }

    #[test]
    fn generic_upstream_error_still_maps_to_502() {
        // 回归：普通上游错误不应被新分支误伤，仍应是 502 BAD_GATEWAY。
        let resp = map_provider_error(anyhow::anyhow!("connection reset by peer"));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        // 回归：宽泛的 ValidationException 不再被当作客户端校验错误而误判为 400，
        // 仍按上游错误走 502（避免把可重试故障误杀）。
        let resp = map_provider_error(anyhow::anyhow!(
            "ValidationException: transient backend issue".to_string()
        ));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn upstream_rate_limit_maps_to_429_with_retry_after() {
        let err = crate::kiro::error::UpstreamRateLimitError::new(Some("1800".to_string()));
        let resp = map_provider_error(err.into());

        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1800");
    }

    #[tokio::test]
    async fn upstream_model_unavailable_maps_to_503_overloaded() {
        let err = crate::kiro::error::UpstreamModelUnavailableError::from_headers(
            &http::HeaderMap::new(),
        );
        let resp = map_provider_error(err.into());

        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "5");
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "overloaded_error");
    }

    #[test]
    fn upstream_rate_limit_drops_invalid_retry_after() {
        let err =
            crate::kiro::error::UpstreamRateLimitError::new(Some("not-a-retry-delay".to_string()));
        let resp = map_provider_error(err.into());

        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp.headers().get(header::RETRY_AFTER).is_none());
    }

    #[tokio::test]
    async fn upstream_timeout_maps_to_504() {
        // 接受连接后不回任何数据，制造一个真实的 reqwest 读超时。
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _held = listener.accept().await;
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        });
        let client = crate::http_client::build_client_with_timeouts(
            None,
            0,
            crate::model::config::TlsBackend::Rustls,
            15,
            1,
        )
        .unwrap();
        let source = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .expect_err("silent upstream must time out");

        let err = crate::kiro::error::UpstreamTimeoutError { source };
        let resp = map_provider_error(err.into());
        assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "api_error");
        assert_eq!(
            body["error"]["message"],
            "Upstream timed out before returning a response."
        );
    }

    /// 每个 SSE 响应都要带 `x-accel-buffering: no`，让前置 nginx 对本次响应关闭缓冲。
    ///
    /// 走源码扫描而非构造响应：SSE 端点散落在多个模块且构造成本高，
    /// 风险点恰是「新增端点时忘了带」。
    #[test]
    fn every_sse_response_disables_proxy_buffering() {
        const SSE_CONTENT_TYPE: &str = r#".header(header::CONTENT_TYPE, "text/event-stream")"#;
        const NO_BUFFERING: &str = r#".header("x-accel-buffering", "no")"#;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut checked = 0;
        let mut missing = Vec::new();

        let mut stack = vec![root];
        while let Some(path) = stack.pop() {
            for entry in std::fs::read_dir(&path).expect("read src dir") {
                let p = entry.expect("dir entry").path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let src = std::fs::read_to_string(&p).expect("read rs file");
                for (idx, _) in src.match_indices(SSE_CONTENT_TYPE) {
                    checked += 1;
                    // 头部块紧邻 content-type；按字符截取，避免切断中文注释的 UTF-8 编码。
                    let tail: String = src[idx..].chars().take(400).collect();
                    if !tail.contains(NO_BUFFERING) {
                        let line = src[..idx].lines().count();
                        missing.push(format!("{}:{}", p.display(), line));
                    }
                }
            }
        }

        assert!(checked >= 8, "只扫描到 {checked} 个 SSE 响应，断言可能失效");
        assert!(
            missing.is_empty(),
            "以下 SSE 响应缺少 `x-accel-buffering: no`：{missing:?}"
        );
    }

    #[tokio::test]
    async fn generic_upstream_error_does_not_expose_raw_body() {
        let secret = "aws-account=123456789012 request-id=private-request";
        let resp = map_provider_error(anyhow::anyhow!(secret));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(!body.contains(secret));
        assert!(body.contains("Upstream API request failed"));
    }

    #[test]
    fn non_stream_content_builder_preserves_empty_completion_for_handler_rejection() {
        let content =
            build_non_stream_content(false, String::new(), String::new(), None, Vec::new());

        assert!(content.is_empty());
    }

    #[test]
    fn non_stream_native_thinking_precedes_redacted_and_text() {
        let content = build_non_stream_content(
            true,
            "final answer".to_string(),
            "native thinking".to_string(),
            Some("real-signature".to_string()),
            vec!["encrypted-thinking".to_string()],
        );

        assert_eq!(content.len(), 3);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "native thinking");
        assert_eq!(content[0]["signature"], "real-signature");
        assert_eq!(content[1]["type"], "redacted_thinking");
        assert_eq!(content[1]["data"], "encrypted-thinking");
        assert_eq!(content[2]["type"], "text");
        assert_eq!(content[2]["text"], "final answer");
    }

    #[test]
    fn non_stream_legacy_thinking_extraction_still_works_without_native_reasoning() {
        let content = build_non_stream_content(
            true,
            "<thinking>legacy thinking</thinking>\n\nfinal answer".to_string(),
            String::new(),
            None,
            Vec::new(),
        );

        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "legacy thinking");
        assert!(content[0].get("signature").is_none());
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "final answer");
    }

    #[test]
    fn non_stream_unsigned_native_thinking_omits_signature() {
        let content = build_non_stream_content(
            true,
            "final answer".to_string(),
            "unsigned native thinking".to_string(),
            None,
            Vec::new(),
        );

        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "unsigned native thinking");
        assert!(content[0].get("signature").is_none());
        assert_eq!(content[1]["text"], "final answer");
    }

    #[test]
    fn non_stream_native_thinking_is_not_text_when_thinking_disabled() {
        let content = build_non_stream_content(
            false,
            String::new(),
            "native thinking fallback".to_string(),
            Some("ignored-signature".to_string()),
            vec!["ignored-redacted".to_string()],
        );

        // 只有推理、没有可见正文时保留空 content，不用推理兜底。
        assert!(content.is_empty());
        // 客户端回放这些 content block 时，无法把被抑制的推理重新当作 text 带回。
        assert!(
            !serde_json::to_string(&content)
                .unwrap()
                .contains("native thinking")
        );
    }

    #[test]
    fn non_stream_disabled_thinking_keeps_only_visible_answer() {
        let content = build_non_stream_content(
            false,
            "answer".into(),
            "private reasoning".into(),
            Some("private-signature".into()),
            vec!["private-redacted".into()],
        );
        assert_eq!(content, vec![json!({"type": "text", "text": "answer"})]);
    }

    #[test]
    fn non_stream_thinking_only_preserves_type_and_signature_when_enabled() {
        let content = build_non_stream_content(
            true,
            String::new(),
            "native reasoning".into(),
            Some("real-signature".into()),
            Vec::new(),
        );
        assert_eq!(
            content,
            vec![json!({
                "type": "thinking",
                "thinking": "native reasoning",
                "signature": "real-signature"
            })]
        );
    }

    #[test]
    fn available_models_include_opus_4_7_variants() {
        let models = available_models();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        assert!(ids.contains(&"claude-opus-4-7"));
        assert!(ids.contains(&"claude-opus-4-7-thinking"));
    }

    #[test]
    fn available_models_include_opus_5_variants() {
        let models = available_models();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        assert!(ids.contains(&"claude-opus-5.5"));
        assert!(ids.contains(&"claude-opus-5.5-thinking"));
        assert!(ids.contains(&"claude-opus-5"));
        assert!(ids.contains(&"claude-opus-5-thinking"));
    }

    #[test]
    fn available_models_include_5_5_family() {
        let models = available_models();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        for id in [
            "claude-opus-5-5",
            "claude-opus-5-5-thinking",
            "claude-sonnet-5-5",
            "claude-sonnet-5-5-thinking",
            "claude-haiku-5-5",
            "claude-haiku-5-5-thinking",
        ] {
            assert!(ids.contains(&id), "missing {id}");
        }
    }

    #[test]
    fn available_models_include_fable_5_x() {
        let models = available_models();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        for id in [
            "claude-fable-5.1",
            "claude-fable-5.1-thinking",
            "claude-fable-5-1",
            "claude-fable-5-1-thinking",
            "claude-fable-5.2",
            "claude-fable-5.2-thinking",
            "claude-fable-5-2",
            "claude-fable-5-2-thinking",
        ] {
            assert!(ids.contains(&id), "missing {id}");
        }
        // 上游已下线的裸 ID 不再对外公布
        assert!(!ids.contains(&"claude-fable-5"));
        assert!(!ids.contains(&"claude-fable-5-thinking"));
    }

    #[test]
    fn available_models_include_native_kiro_models() {
        let models = available_models();
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        assert!(ids.contains(&"auto"));
        assert!(ids.contains(&"deepseek-3.2"));
        assert!(ids.contains(&"minimax-m2.5"));
        assert!(ids.contains(&"minimax-m2.1"));
        assert!(ids.contains(&"glm-5"));
        assert!(ids.contains(&"qwen3-coder-next"));
        assert!(ids.contains(&"grok-4.7"));
        assert!(ids.contains(&"kimi-k3"));
        assert!(ids.contains(&"claude-sonnet-4.6"));
        assert!(ids.contains(&"claude-opus-4.8"));
    }

    #[test]
    fn available_models_include_gpt_5_6_family() {
        let ids: std::collections::HashSet<_> =
            available_models().into_iter().map(|model| model.id).collect();
        for id in ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"] {
            assert!(ids.contains(id), "missing {id}");
        }
    }

    #[test]
    fn available_models_have_unique_ids() {
        let models = available_models();
        let mut seen = std::collections::HashSet::new();

        for model in models {
            assert!(
                seen.insert(model.id.clone()),
                "duplicate model id: {}",
                model.id
            );
        }
    }

    #[test]
    fn count_image_budget_handles_empty() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(
            r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": []
        }"#,
        )
        .unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 0);
        assert_eq!(stats.total_b64_bytes, 0);
        assert_eq!(stats.largest_b64_bytes, 0);
    }

    #[test]
    fn count_image_budget_counts_inline_base64() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA1111"}},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "BBBBBBBBBB"}},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}}
                ]
            }]
        }"#).unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 2);
        assert_eq!(stats.total_b64_bytes, 18);
        assert_eq!(stats.largest_b64_bytes, 10);
    }

    #[test]
    fn count_image_budget_skips_url_only_images() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(
            r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}}
                ]
            }]
        }"#,
        )
        .unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 0);
    }

    #[test]
    fn first_content_ignores_metadata_only_events() {
        let ev = |name: &str, data: serde_json::Value| SseEvent {
            event: name.to_string(),
            data,
        };
        assert!(!sse_event_has_content(&ev("message_start", json!({}))));
        assert!(!sse_event_has_content(&ev(
            "content_block_start",
            json!({"content_block": {"type": "text", "text": ""}})
        )));
        assert!(!sse_event_has_content(&ev(
            "content_block_delta",
            json!({"delta": {"type": "text_delta", "text": ""}})
        )));
        assert!(sse_event_has_content(&ev(
            "content_block_delta",
            json!({"delta": {"type": "text_delta", "text": "hi"}})
        )));
        assert!(sse_event_has_content(&ev(
            "content_block_delta",
            json!({"delta": {"type": "thinking_delta", "thinking": "x"}})
        )));
        assert!(sse_event_has_content(&ev(
            "content_block_start",
            json!({"content_block": {"type": "tool_use"}})
        )));
    }
}
