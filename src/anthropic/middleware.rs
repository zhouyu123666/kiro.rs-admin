//! Anthropic API 中间件

use std::sync::Arc;

use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Json, Response},
};

use crate::admin::client_keys::SharedClientKeyManager;
use crate::admin::trace_db::{SharedTraceStore, TraceKeySource};
use crate::admin::usage_stats::{SharedAggregator, SharedRecorder};
use crate::common::auth;
use crate::kiro::provider::KiroProvider;

use super::cache_metering::SharedCacheMeter;
use super::types::ErrorResponse;
use crate::model::custom_headers::{
    CustomHeadersManager, HeaderInterpolationContext, ResponseMeta, SharedResponseMeta,
};

/// 命中的鉴权上下文（注入到请求扩展，供 handler 记录用量）
#[derive(Clone, Debug)]
pub struct KeyContext {
    /// 命中的客户端 Key id
    pub key_id: u64,
    /// 该 Key 绑定的账号分组；None 表示未绑定，可使用全部账号
    pub group: Option<String>,
    /// 命中的入口 Key 类型。
    pub key_source: TraceKeySource,
    /// 客户端 IP（转发头优先，回落到 TCP 对端）
    pub client_ip: Option<String>,
    /// 响应元数据（预生成 trace_id，handler 回写 model / credential_id，用于自定义响应头）
    pub response_meta: SharedResponseMeta,
}

/// 应用共享状态
#[derive(Clone)]
pub struct AppState {
    /// Kiro Provider（可选，用于实际 API 调用）
    /// 内部使用 MultiTokenManager，已支持线程安全的多凭据管理
    pub kiro_provider: Option<Arc<KiroProvider>>,
    /// 是否开启非流式响应的 thinking 块提取
    pub extract_thinking: bool,
    /// 工具兼容模式（ClaudeCode 内置工具名/入参双向适配 / Raw 透传）
    pub tool_compatibility_mode: crate::model::config::ToolCompatibilityMode,
    /// 客户端 Key 管理器（可选，未启用 Admin 时为 None）
    pub client_keys: Option<SharedClientKeyManager>,
    /// 用量日志记录器
    pub usage_recorder: Option<SharedRecorder>,
    /// 用量聚合器
    pub usage_aggregator: Option<SharedAggregator>,
    /// 中转层缓存计量（基于 cache_control 断点的内存缓存）
    pub cache_meter: Option<SharedCacheMeter>,
    /// 请求链路追踪存储（SQLite，可选）
    pub trace_store: Option<SharedTraceStore>,
    /// 模型映射（OpenAI 兼容层请求时把源模型名转发到目标模型名）
    pub model_mappings: Option<crate::admin::SharedModelMappingManager>,
    /// 自定义响应头规则（可热更新）
    pub custom_headers: Option<CustomHeadersManager>,
}

impl AppState {
    /// 创建新的应用状态（不含 client_keys 的基础构造，供嵌入 / 测试使用）
    #[allow(dead_code)]
    pub fn new(
        extract_thinking: bool,
        tool_compatibility_mode: crate::model::config::ToolCompatibilityMode,
    ) -> Self {
        Self {
            kiro_provider: None,
            extract_thinking,
            tool_compatibility_mode,
            client_keys: None,
            usage_recorder: None,
            usage_aggregator: None,
            cache_meter: None,
            trace_store: None,
            model_mappings: None,
            custom_headers: None,
        }
    }

    /// 注入自定义响应头管理器
    pub fn with_custom_headers(mut self, headers: Option<CustomHeadersManager>) -> Self {
        self.custom_headers = headers;
        self
    }

    /// 当前生效的工具兼容模式：有上游 provider 时实时读取（支持 Admin 热切换），
    /// 否则用启动时的配置值。
    pub fn tool_compatibility_mode(&self) -> crate::model::config::ToolCompatibilityMode {
        self.kiro_provider
            .as_ref()
            .map(|provider| provider.token_manager().tool_compatibility_mode())
            .unwrap_or(self.tool_compatibility_mode)
    }

    /// 设置 KiroProvider
    pub fn with_kiro_provider(mut self, provider: Arc<KiroProvider>) -> Self {
        self.kiro_provider = Some(provider);
        self
    }

    /// 注入用量记录组件
    pub fn with_usage(
        mut self,
        client_keys: Option<SharedClientKeyManager>,
        recorder: Option<SharedRecorder>,
        aggregator: Option<SharedAggregator>,
    ) -> Self {
        self.client_keys = client_keys;
        self.usage_recorder = recorder;
        self.usage_aggregator = aggregator;
        self
    }

    /// 注入缓存计量器
    pub fn with_cache_meter(mut self, cache: Option<SharedCacheMeter>) -> Self {
        self.cache_meter = cache;
        self
    }

    /// 注入链路追踪存储
    pub fn with_trace_store(mut self, store: Option<SharedTraceStore>) -> Self {
        self.trace_store = store;
        self
    }

    /// 注入模型映射管理器
    pub fn with_model_mappings(
        mut self,
        mappings: Option<crate::admin::SharedModelMappingManager>,
    ) -> Self {
        self.model_mappings = mappings;
        self
    }
}

/// API Key 认证中间件
///
/// 鉴权顺序：master apiKey → 客户端 Key（`csk_*`）。命中后向请求扩展注入
/// [`KeyContext`]，供 handler 记录用量时使用。
pub async fn auth_middleware(
    State(state): State<AppState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let meta: SharedResponseMeta = Arc::new(parking_lot::Mutex::new(ResponseMeta {
        trace_id: uuid::Uuid::new_v4().to_string(),
        ..Default::default()
    }));
    let client_ip = auth::extract_client_ip(&request);
    let (mut resp, key_ctx) = authenticate(&state, request, next, meta.clone(), client_ip.clone()).await;
    if let Some(mgr) = &state.custom_headers {
        let m = meta.lock().clone();
        let ctx = HeaderInterpolationContext {
            trace_id: &m.trace_id,
            model: m.model.as_deref().unwrap_or(""),
            key_id: key_ctx.as_ref().map(|k| k.0),
            group: key_ctx.as_ref().and_then(|k| k.1.as_deref()),
            credential_id: m.credential_id.filter(|id| *id > 0),
            client_ip: client_ip.as_deref(),
        };
        mgr.attach_to_response(&mut resp, &ctx);
    }
    resp
}

/// 鉴权并执行后续 handler；返回响应与命中的 (key_id, group)
async fn authenticate(
    state: &AppState,
    mut request: Request<Body>,
    next: Next,
    response_meta: SharedResponseMeta,
    client_ip: Option<String>,
) -> (Response, Option<(u64, Option<String>)>) {
    let presented = match auth::extract_api_key(&request) {
        Some(k) => k,
        None => {
            let error = ErrorResponse::authentication_error();
            return ((StatusCode::UNAUTHORIZED, Json(error)).into_response(), None);
        }
    };

    // 所有 Key 统一走客户端 Key 管理器校验
    if let Some(mgr) = &state.client_keys {
        use crate::admin::client_keys::KeyAuth;
        match mgr.verify_and_touch_ex(&presented) {
            KeyAuth::Ok(id) => {
                let group = mgr.group_of(id);
                request.extensions_mut().insert(KeyContext {
                    key_id: id,
                    group: group.clone(),
                    key_source: TraceKeySource::ClientKey,
                    client_ip,
                    response_meta,
                });
                return (next.run(request).await, Some((id, group)));
            }
            KeyAuth::OverLimit { used, limit, .. } => {
                let error = ErrorResponse::new(
                    "rate_limit_error",
                    format!(
                        "该 API Key 已达到积分使用上限（已用 {:.2} / 上限 {:.2}），请联系管理员调整额度或重置统计",
                        used, limit
                    ),
                );
                return ((StatusCode::TOO_MANY_REQUESTS, Json(error)).into_response(), None);
            }
            KeyAuth::CallsOverLimit { used, limit, .. } => {
                let error = ErrorResponse::new(
                    "rate_limit_error",
                    format!(
                        "该 API Key 已达到有效调用次数上限（已用 {} / 上限 {}），请联系管理员调整额度或重置统计",
                        used, limit
                    ),
                );
                return ((StatusCode::TOO_MANY_REQUESTS, Json(error)).into_response(), None);
            }
            KeyAuth::NotFound => {}
        }
    }

    let error = ErrorResponse::authentication_error();
    ((StatusCode::UNAUTHORIZED, Json(error)).into_response(), None)
}

/// CORS 中间件层
///
/// **安全说明**：当前配置允许所有来源（Any），这是为了支持公开 API 服务。
/// 如果需要更严格的安全控制，请根据实际需求配置具体的允许来源、方法和头信息。
///
/// # 配置说明
/// - `allow_origin(Any)`: 允许任何来源的请求
/// - `allow_methods(Any)`: 允许任何 HTTP 方法
/// - `allow_headers(Any)`: 允许任何请求头
pub fn cors_layer() -> tower_http::cors::CorsLayer {
    use tower_http::cors::{Any, CorsLayer};

    CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any)
}
