//! Kiro API Provider
//!
//! 核心组件，负责与 Kiro API 通信
//! 支持流式和非流式请求
//! 支持多凭据故障转移和重试
//! 支持按凭据级 endpoint 切换不同 Kiro API 端点

use reqwest::{Client, header};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::sleep;

use crate::admin::proxy_pool::{ProxyInFlightGuard, ProxyPoolManager};
use crate::admin::trace_db::{
    TraceAttempt, TraceRoute, TraceSink, TraceStage, outcome, truncate_snippet,
};
use crate::anthropic::converter::normalize_model_id;
use crate::http_client::{ProxyConfig, build_client_with_timeouts};
use crate::kiro::endpoint::{
    KiroEndpoint, RequestContext, is_model_capacity_limited, is_model_temporarily_unavailable,
};
use crate::kiro::error::{
    UpstreamModelUnavailableError, UpstreamRateLimitError, UpstreamTimeoutError,
    is_response_timeout,
};
use crate::kiro::machine_id;
use crate::kiro::model::credentials::KiroCredentials;
use crate::kiro::model::events::Event;
use crate::kiro::model::requests::conversation::{
    ConversationState, CurrentMessage, UserInputMessage,
};
use crate::kiro::model::requests::kiro::KiroRequest;
use crate::kiro::parser::decoder::EventStreamDecoder;
use crate::kiro::session_affinity::StickyOutcome;
use crate::kiro::token_manager::MultiTokenManager;
use crate::model::config::{RetryMode, RetryPolicy, TlsBackend};
use parking_lot::Mutex;

/// 错误是否为上游响应超时（见 [`UpstreamTimeoutError`]）。
fn is_upstream_timeout(error: &anyhow::Error) -> bool {
    error.downcast_ref::<UpstreamTimeoutError>().is_some()
}

/// 每个凭据的最大重试次数
const MAX_RETRIES_PER_CREDENTIAL: usize = 3;

/// 总重试次数硬上限（避免无限重试）
///
/// 注：上游 429 多为账号级速率配额（SERVICE_REQUEST_RATE_EXCEEDED），高峰期
/// 多账号同时触顶时，过多重试会在账号间连环撞墙、放大限流。故上限取较小值，
/// 配合 429 专用长退避（见 retry_delay_throttle），被限时尽早返回而非耗尽配额。
const MAX_TOTAL_RETRIES: usize = 4;

/// 可配置 429 策略的总重试次数硬上限。仅非默认策略使用，避免 GreyGunG 的高重试
/// 预设在多账号池里无限放大。
const MAX_POLICY_TOTAL_RETRIES: usize = 30;

/// HTTP Client 缓存容量上限（不含常驻的全局代理 client）。
/// 代理池条目较多时，避免每个不同代理都常驻一个 reqwest::Client 导致内存无界增长。
const CLIENT_CACHE_CAP: usize = 64;

/// 带容量上限的 HTTP Client 缓存。
///
/// - key 为 effective proxy 配置（None = 直连/全局回退）
/// - 受保护 key（全局代理对应的 effective 配置）永不被淘汰
/// - 超出容量时按插入顺序淘汰最旧的「非受保护」条目
struct ClientCache {
    map: HashMap<Option<ProxyConfig>, Client>,
    /// 插入顺序（仅记录可淘汰的非受保护 key）
    order: std::collections::VecDeque<Option<ProxyConfig>>,
    /// 受保护、不参与淘汰的 key（全局代理）
    protected: Option<ProxyConfig>,
    cap: usize,
    /// 构建这些 Client 时使用的上游超时版本号
    generation: u64,
}

impl ClientCache {
    fn new(protected: Option<ProxyConfig>, initial: Client, cap: usize) -> Self {
        let mut map = HashMap::new();
        map.insert(protected.clone(), initial);
        Self {
            map,
            order: std::collections::VecDeque::new(),
            protected,
            cap,
            generation: 0,
        }
    }

    /// 上游超时变更后丢弃全部 Client（含受保护条目），之后按需重建。
    /// 已经拿到旧 Client 的进行中请求不受影响。
    fn reset(&mut self, generation: u64) {
        self.map.clear();
        self.order.clear();
        self.generation = generation;
    }

    fn get(&self, key: &Option<ProxyConfig>) -> Option<Client> {
        self.map.get(key).cloned()
    }

    /// 插入新条目，必要时淘汰最旧的非受保护条目
    fn insert(&mut self, key: Option<ProxyConfig>, client: Client) {
        if key == self.protected || self.map.contains_key(&key) {
            self.map.insert(key, client);
            return;
        }
        while self.order.len() >= self.cap {
            if let Some(evict) = self.order.pop_front() {
                self.map.remove(&evict);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, client);
    }
}

/// API 调用结果，附带本次实际命中的上游凭据 ID（用于用量统计）
pub struct KiroCallResult {
    pub response: reqwest::Response,
    pub credential_id: u64,
}

/// Admin 手动响应测试结果。
pub struct CredentialTestResult {
    pub credential_id: u64,
    pub model: String,
    pub success: bool,
    pub latency_ms: u64,
    pub http_status: Option<u16>,
    pub response_snippet: Option<String>,
    pub error: Option<String>,
}

struct ProxyAttemptResult {
    response: reqwest::Response,
    proxy: Option<ProxyConfig>,
}

/// 判断响应体是否为纯 JSON/文本错误体而非 AWS Event Stream 二进制帧。
///
/// 上游在 4xx/5xx 时直接返回 JSON（如
/// `{"message":"Invalid model ID...","reason":"INVALID_MODEL_ID"}`），把它喂进
/// [`EventStreamDecoder`] 会让 prelude 校验连续失败，打出
/// 「Prelude 错误恢复: 跳过字节 0x7b」这类噪声告警。Event Stream 帧的首字节是
/// 4 字节大端 total_length 的最高位，帧长上限 16MB，因此首字节恒为 0x00；
/// 而 JSON / 纯文本错误体首字节是可见 ASCII。据此直接短路。
fn is_plain_text_body(body: &[u8]) -> bool {
    match body.first() {
        None => true,
        // 仅 0x00 开头才可能是合法 Event Stream 帧的 total_length 高位
        Some(0) => false,
        Some(&b) => b.is_ascii_graphic() || b.is_ascii_whitespace(),
    }
}

fn readable_response_snippet_from_bytes(body: &[u8]) -> Option<String> {
    // 纯 JSON/文本错误体不走事件流解码，避免无意义的 prelude 容错告警
    if is_plain_text_body(body) {
        return truncate_snippet(&String::from_utf8_lossy(body));
    }

    let mut decoder = EventStreamDecoder::new();
    if decoder.feed(body).is_ok() {
        let mut text = String::new();
        let mut errors = Vec::new();

        for result in decoder.decode_iter() {
            let Ok(frame) = result else {
                continue;
            };
            match Event::from_frame(frame) {
                Ok(Event::AssistantResponse(resp)) => text.push_str(&resp.content),
                Ok(Event::Error {
                    error_code,
                    error_message,
                }) => errors.push(format!("{}: {}", error_code, error_message)),
                Ok(Event::Exception {
                    exception_type,
                    message,
                }) => errors.push(format!("{}: {}", exception_type, message)),
                _ => {}
            }
        }

        if !text.trim().is_empty() {
            return truncate_snippet(&text);
        }
        if !errors.is_empty() {
            return truncate_snippet(&errors.join("\n"));
        }
    }

    let fallback = String::from_utf8_lossy(body);
    truncate_snippet(&fallback)
}

fn should_try_next_proxy(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 407 | 502 | 503 | 504)
}

/// Kiro API Provider
///
/// 核心组件，负责与 Kiro API 通信
/// 支持多凭据故障转移和重试机制
/// 按凭据 `endpoint` 字段选择 [`KiroEndpoint`] 实现
pub struct KiroProvider {
    token_manager: Arc<MultiTokenManager>,
    /// Client 缓存：key = effective proxy config, value = reqwest::Client
    /// 不同代理配置的凭据使用不同的 Client，共享相同代理的凭据复用 Client。
    /// 带容量上限淘汰（全局代理 client 常驻），避免代理数量增长导致内存无界增长。
    client_cache: Mutex<ClientCache>,
    /// TLS 后端配置
    tls_backend: TlsBackend,
    /// 端点实现注册表（key: endpoint 名称）
    endpoints: HashMap<String, Arc<dyn KiroEndpoint>>,
    /// 默认端点名称（凭据未指定 endpoint 时使用）
    default_endpoint: String,
    /// 代理池运行时状态；用于代理健康过滤、均衡、粘性与失败自动禁用。
    proxy_pool: Option<Arc<ProxyPoolManager>>,
    /// 已尝试过 profileArn 解析的凭据 ID（进程内）。
    ///
    /// 避免对「无 Enterprise profile」的账号（如纯 BuilderID）在每次请求都重复调用
    /// `ListAvailableProfiles`。命中真实 ARN 的账号会把 ARN 持久化进凭据，之后
    /// 通过 `streaming_profile_arn()` 直接命中，不再进入解析路径。
    profile_resolution_attempted: Mutex<HashSet<u64>>,
}

impl KiroProvider {
    /// 获取多凭据 Token 管理器
    pub fn token_manager(&self) -> &Arc<MultiTokenManager> {
        &self.token_manager
    }

    /// 创建带代理配置和端点注册表的 KiroProvider 实例
    ///
    /// # Arguments
    /// * `token_manager` - 多凭据 Token 管理器
    /// * `proxy` - 全局代理配置
    /// * `endpoints` - 端点名 → 实现的注册表（至少包含 `default_endpoint` 对应条目）
    /// * `default_endpoint` - 凭据未显式指定 endpoint 时使用的名称
    pub fn with_proxy(
        token_manager: Arc<MultiTokenManager>,
        proxy: Option<ProxyConfig>,
        endpoints: HashMap<String, Arc<dyn KiroEndpoint>>,
        default_endpoint: String,
        proxy_pool: Option<Arc<ProxyPoolManager>>,
    ) -> Self {
        assert!(
            endpoints.contains_key(&default_endpoint),
            "默认端点 {} 未在 endpoints 注册表中",
            default_endpoint
        );
        let tls_backend = token_manager.config().tls_backend;
        let timeouts = token_manager.upstream_timeouts();
        // 预热：构建全局代理对应的 Client（作为受保护的常驻条目）
        let initial_client = build_client_with_timeouts(
            proxy.as_ref(),
            timeouts.total_secs,
            tls_backend,
            timeouts.connect_secs,
            timeouts.read_secs,
        )
        .expect("创建 HTTP 客户端失败");
        let mut client_cache = ClientCache::new(proxy.clone(), initial_client, CLIENT_CACHE_CAP);
        client_cache.generation = token_manager.upstream_timeouts_generation();

        Self {
            token_manager,
            client_cache: Mutex::new(client_cache),
            tls_backend,
            endpoints,
            default_endpoint,
            proxy_pool,
            profile_resolution_attempted: Mutex::new(HashSet::new()),
        }
    }

    fn client_for_proxy(&self, proxy: Option<ProxyConfig>) -> anyhow::Result<Client> {
        let mut cache = self.client_cache.lock();
        let generation = self.token_manager.upstream_timeouts_generation();
        if cache.generation != generation {
            cache.reset(generation);
        }
        if let Some(client) = cache.get(&proxy) {
            return Ok(client);
        }
        let timeouts = self.token_manager.upstream_timeouts();
        let client = build_client_with_timeouts(
            proxy.as_ref(),
            timeouts.total_secs,
            self.tls_backend,
            timeouts.connect_secs,
            timeouts.read_secs,
        )?;
        cache.insert(proxy, client.clone());
        Ok(client)
    }

    fn global_proxy_candidates(&self) -> Vec<Option<ProxyConfig>> {
        let Some(global) = self.token_manager.proxy() else {
            return vec![None];
        };

        let candidates = ProxyConfig::split_candidates(&global.url);
        if candidates.is_empty() {
            return vec![None];
        }

        let mut out = Vec::new();
        for candidate in candidates {
            if !ProxyConfig::is_supported_entry(&candidate) {
                tracing::warn!("忽略无效全局代理候选: {}", candidate);
                continue;
            }
            let next = ProxyConfig::from_url_with_auth(
                candidate,
                global.username.as_deref(),
                global.password.as_deref(),
            );
            if !out.iter().any(|existing| existing == &next) {
                out.push(next);
            }
        }

        if out.is_empty() { vec![None] } else { out }
    }

    fn proxy_candidates_for(
        &self,
        credential_id: u64,
        credentials: &KiroCredentials,
    ) -> Vec<Option<ProxyConfig>> {
        let global = self.global_proxy_candidates();
        let mut candidates = credentials.effective_proxy_candidates(&global);

        let has_direct = candidates.iter().any(|candidate| candidate.is_none());
        candidates.retain(|candidate| candidate.is_some());

        let proxy_candidates: Vec<ProxyConfig> = candidates.into_iter().flatten().collect();
        let ordered = if let Some(pool) = &self.proxy_pool {
            let mode = self.token_manager.get_proxy_balancing_mode();
            pool.order_candidates(credential_id, proxy_candidates, &mode)
        } else {
            proxy_candidates
        };

        let mut candidates: Vec<Option<ProxyConfig>> = ordered.into_iter().map(Some).collect();

        if self.proxy_pool.is_none() && candidates.len() > 1 {
            let offset = fastrand::usize(..candidates.len());
            candidates.rotate_left(offset);
        }

        // 代理候选随机轮询；直连只作为最后兜底，避免有代理可用时主动绕过代理。
        if has_direct || !candidates.is_empty() {
            candidates.push(None);
        }
        if candidates.is_empty() {
            candidates.push(None);
        }
        candidates
    }

    fn proxy_in_flight_guard(&self, proxy: Option<&ProxyConfig>) -> Option<ProxyInFlightGuard<'_>> {
        self.proxy_pool
            .as_ref()
            .zip(proxy)
            .map(|(pool, proxy)| pool.in_flight_guard(proxy))
    }

    fn report_proxy_success(&self, credential_id: u64, proxy: Option<&ProxyConfig>) {
        if let (Some(pool), Some(proxy)) = (&self.proxy_pool, proxy) {
            pool.report_proxy_success(credential_id, proxy);
        }
    }

    fn report_proxy_failure(&self, credential_id: u64, proxy: Option<&ProxyConfig>) {
        if let (Some(pool), Some(proxy)) = (&self.proxy_pool, proxy) {
            pool.report_proxy_failure(credential_id, proxy);
        }
    }

    /// 用指定 endpoint 构造并发送一次 API 请求，返回原始响应（不读取 body）。
    ///
    /// 从 `call_api_with_retry` 抽出，供主端点与 429 降级后的备用端点共用：
    /// 两者除 endpoint 实现不同外，凭据 / token / machineId / 请求体来源完全一致。
    /// 仅负责「构造 URL/body/header → execute」，成功/失败语义由调用方处理。
    async fn execute_api_request(
        &self,
        endpoint: &Arc<dyn KiroEndpoint>,
        ctx: &crate::kiro::token_manager::CallContext,
        machine_id: &str,
        config: &crate::model::config::Config,
        request_body: &str,
        proxy: Option<ProxyConfig>,
    ) -> anyhow::Result<reqwest::Response> {
        let rctx = RequestContext {
            credentials: &ctx.credentials,
            token: &ctx.token,
            machine_id,
            config,
        };

        let url = endpoint.api_url(&rctx);
        let body = endpoint.transform_api_body(request_body, &rctx);

        tracing::debug!("使用端点 [{}] POST {}", endpoint.name(), url);
        tracing::debug!("实际发送请求体: {}", body);

        let base = self
            .client_for_proxy(proxy.clone())?
            .post(&url)
            .body(body)
            .header("content-type", endpoint.content_type());
        let request = endpoint.decorate_api(base, &rctx);

        // 打印实际发送的请求头（RUST_LOG=debug 时输出，便于排查问题）
        let request = request
            .build()
            .map_err(|e| anyhow::anyhow!("构建请求失败: {}", e))?;
        if tracing::enabled!(tracing::Level::DEBUG) {
            for (k, v) in request.headers() {
                tracing::debug!("  header {}: {}", k, v.to_str().unwrap_or("<binary>"));
            }
        }
        match self.client_for_proxy(proxy)?.execute(request).await {
            Ok(response) => Ok(response),
            Err(e) if is_response_timeout(&e) => Err(UpstreamTimeoutError { source: e }.into()),
            Err(e) => Err(e.into()),
        }
    }

    async fn execute_api_request_with_proxy_failover(
        &self,
        endpoint: &Arc<dyn KiroEndpoint>,
        ctx: &crate::kiro::token_manager::CallContext,
        machine_id: &str,
        config: &crate::model::config::Config,
        request_body: &str,
    ) -> anyhow::Result<ProxyAttemptResult> {
        let candidates = self.proxy_candidates_for(ctx.id, &ctx.credentials);
        let candidate_count = candidates.len();
        let mut last_error: Option<anyhow::Error> = None;

        for (idx, proxy) in candidates.into_iter().enumerate() {
            let proxy_for_guard = proxy.clone();
            let _proxy_in_flight = self.proxy_in_flight_guard(proxy_for_guard.as_ref());
            if idx > 0 {
                tracing::info!(
                    "凭据 #{} 使用下一个代理候选重试: {}",
                    ctx.id,
                    proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct")
                );
            }

            match self
                .execute_api_request(
                    endpoint,
                    ctx,
                    machine_id,
                    config,
                    request_body,
                    proxy.clone(),
                )
                .await
            {
                Ok(response) => {
                    let status = response.status();
                    if should_try_next_proxy(status) {
                        self.report_proxy_failure(ctx.id, proxy.as_ref());
                    }
                    if idx + 1 < candidate_count && should_try_next_proxy(status) {
                        tracing::warn!(
                            "凭据 #{} 代理候选 {} 返回 HTTP {}，切换下一个候选",
                            ctx.id,
                            proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct"),
                            status.as_u16()
                        );
                        last_error = Some(anyhow::anyhow!(
                            "proxy candidate returned HTTP {}",
                            status.as_u16()
                        ));
                        continue;
                    }
                    if !should_try_next_proxy(status) {
                        self.report_proxy_success(ctx.id, proxy.as_ref());
                    }
                    return Ok(ProxyAttemptResult { response, proxy });
                }
                Err(err) => {
                    self.report_proxy_failure(ctx.id, proxy.as_ref());
                    tracing::warn!(
                        "凭据 #{} 代理候选 {} 请求发送失败: {}",
                        ctx.id,
                        proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct"),
                        err
                    );
                    // 已连上但等不到响应：换代理候选只会再等一轮读超时，直接结束。
                    if is_upstream_timeout(&err) {
                        return Err(err);
                    }
                    last_error = Some(err);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("没有可用代理候选")))
    }

    async fn execute_mcp_request_with_proxy_failover(
        &self,
        endpoint: &Arc<dyn KiroEndpoint>,
        ctx: &crate::kiro::token_manager::CallContext,
        machine_id: &str,
        config: &crate::model::config::Config,
        request_body: &str,
    ) -> anyhow::Result<reqwest::Response> {
        let rctx = RequestContext {
            credentials: &ctx.credentials,
            token: &ctx.token,
            machine_id,
            config,
        };
        let url = endpoint.mcp_url(&rctx);
        let body = endpoint.transform_mcp_body(request_body, &rctx);
        let candidates = self.proxy_candidates_for(ctx.id, &ctx.credentials);
        let candidate_count = candidates.len();
        let mut last_error: Option<anyhow::Error> = None;

        for (idx, proxy) in candidates.into_iter().enumerate() {
            let proxy_for_guard = proxy.clone();
            let _proxy_in_flight = self.proxy_in_flight_guard(proxy_for_guard.as_ref());
            if idx > 0 {
                tracing::info!(
                    "MCP 凭据 #{} 使用下一个代理候选重试: {}",
                    ctx.id,
                    proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct")
                );
            }
            let base = self
                .client_for_proxy(proxy.clone())?
                .post(&url)
                .body(body.clone())
                .header("content-type", endpoint.content_type());
            let request = endpoint.decorate_mcp(base, &rctx);
            match request.send().await {
                Ok(response) => {
                    let status = response.status();
                    if should_try_next_proxy(status) {
                        self.report_proxy_failure(ctx.id, proxy.as_ref());
                    }
                    if idx + 1 < candidate_count && should_try_next_proxy(status) {
                        tracing::warn!(
                            "MCP 凭据 #{} 代理候选 {} 返回 HTTP {}，切换下一个候选",
                            ctx.id,
                            proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct"),
                            status.as_u16()
                        );
                        last_error = Some(anyhow::anyhow!(
                            "proxy candidate returned HTTP {}",
                            status.as_u16()
                        ));
                        continue;
                    }
                    if !should_try_next_proxy(status) {
                        self.report_proxy_success(ctx.id, proxy.as_ref());
                    }
                    return Ok(response);
                }
                Err(err) => {
                    self.report_proxy_failure(ctx.id, proxy.as_ref());
                    tracing::warn!(
                        "MCP 凭据 #{} 代理候选 {} 请求发送失败: {}",
                        ctx.id,
                        proxy.as_ref().map(|p| p.url.as_str()).unwrap_or("direct"),
                        err
                    );
                    if is_response_timeout(&err) {
                        return Err(UpstreamTimeoutError { source: err }.into());
                    }
                    last_error = Some(err.into());
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("没有可用代理候选")))
    }

    /// 根据凭据选择 endpoint 实现

    /// 响应体是否表示账号被上游封禁（受 `suspendedDetectionEnabled` 控制）。
    fn is_suspended_response(&self, endpoint: &dyn KiroEndpoint, body: &str) -> bool {
        self.token_manager.suspended_detection_enabled()
            && (endpoint.is_account_suspended(body)
                || self.token_manager.matches_suspended_ban_keywords(body))
    }

    fn endpoint_for(&self, credentials: &KiroCredentials) -> anyhow::Result<Arc<dyn KiroEndpoint>> {
        let name = credentials
            .endpoint
            .as_deref()
            .unwrap_or(&self.default_endpoint);
        self.endpoints
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("未知端点: {}", name))
    }

    /// 在发起请求前，确保 Enterprise / IdC 账号的真实 profileArn 已解析并写入 `ctx`。
    ///
    /// 流式端点强制要求 profileArn；Enterprise / IdC 账号必须先把 BuilderID
    /// 占位符解析为真实 ARN，纯 BuilderID 账号则回退占位符。
    /// 仅对「OAuth 凭据 + profileArn 缺失或为占位符」的账号触发一次上游
    /// `ListAvailableProfiles` 查询（进程内去重）：
    /// - 命中真实 ARN → 写回 `ctx.credentials.profile_arn` 并由 token_manager 持久化；
    ///   之后该凭据的 `streaming_profile_arn()` 直接命中，不再进入此路径。
    /// - 无 Enterprise profile（纯 BuilderID 等）→ 保持占位符回退逻辑，并标记已尝试，
    ///   避免每次请求重复查询。
    async fn ensure_profile_arn(
        &self,
        ctx: &mut crate::kiro::token_manager::CallContext,
    ) -> anyhow::Result<()> {
        use crate::kiro::model::credentials::is_placeholder_profile_arn;

        // 惰性清理：进程内去重集只增不减，凭据被删除后（next_id 单调递增）会留下死 id。
        // 当集合规模超过当前凭据总数时，按「id 是否仍存在」剔除死 id，止住内存泄漏。
        // 仅在超阈值时才做，正常路径零开销。先快照待查 id 再释放锁，避免嵌套持锁
        // （profile_resolution_attempted 与 token_manager.entries）引发的锁序问题。
        {
            let live = self.token_manager.total_count();
            let candidates: Option<Vec<u64>> = {
                let set = self.profile_resolution_attempted.lock();
                (set.len() > live).then(|| set.iter().copied().collect())
            };
            if let Some(ids) = candidates {
                let dead: Vec<u64> = ids
                    .into_iter()
                    .filter(|id| !self.token_manager.credential_exists(*id))
                    .collect();
                if !dead.is_empty() {
                    let mut set = self.profile_resolution_attempted.lock();
                    for id in dead {
                        set.remove(&id);
                    }
                }
            }
        }

        if ctx.credentials.is_api_key_credential() {
            return Ok(());
        }
        let needs = match ctx.credentials.profile_arn.as_deref() {
            None => true,
            Some(arn) => is_placeholder_profile_arn(arn),
        };
        if !needs {
            return Ok(());
        }
        // 进程内去重：仅在「拿到上游确定结果」后才标记已尝试，避免一次网络抖动
        // 把账号永久卡在占位符上（重启前不再重试）。
        if self.profile_resolution_attempted.lock().contains(&ctx.id) {
            return Ok(());
        }
        match self
            .token_manager
            .resolve_profile_arn_for(ctx.id, &ctx.token)
            .await
        {
            Ok(Some(arn)) => {
                ctx.credentials.profile_arn = Some(arn);
                self.profile_resolution_attempted.lock().insert(ctx.id);
            }
            Ok(None) => {
                // 上游确认该账号无 Enterprise profile（纯 BuilderID 等）：标记已尝试，
                // 后续请求回退到占位符逻辑，不再重复查询。
                self.profile_resolution_attempted.lock().insert(ctx.id);
            }
            Err(e) => {
                if is_rate_limit_error(&e) {
                    return Err(e);
                }
                // 网络/瞬态错误：不标记，下次请求再试；本次按原 profileArn 继续
                tracing::warn!(
                    "凭据 #{} 解析真实 profileArn 失败（按原 profileArn 继续）: {}",
                    ctx.id,
                    e
                );
            }
        }
        Ok(())
    }

    /// 发送非流式 API 请求
    ///
    /// 支持多凭据故障转移（见 [`Self::call_api_with_retry`]）。
    /// `sink` 可选，用于逐跳上报链路追踪。
    pub async fn call_api(
        &self,
        request_body: &str,
        sink: Option<&dyn TraceSink>,
        group: Option<&str>,
    ) -> anyhow::Result<KiroCallResult> {
        self.call_api_with_retry(request_body, false, sink, group)
            .await
    }

    /// 发送流式 API 请求
    pub async fn call_api_stream(
        &self,
        request_body: &str,
        sink: Option<&dyn TraceSink>,
        group: Option<&str>,
    ) -> anyhow::Result<KiroCallResult> {
        self.call_api_with_retry(request_body, true, sink, group)
            .await
    }

    /// 发送 MCP API 请求（WebSearch 等工具调用）
    pub async fn call_mcp(
        &self,
        request_body: &str,
        group: Option<&str>,
    ) -> anyhow::Result<reqwest::Response> {
        self.call_mcp_with_retry(request_body, group).await
    }

    /// 使用指定凭据发送一次 `hello` 响应测试，不参与凭据故障转移。
    pub async fn test_credential_response(
        &self,
        credential_id: u64,
        model: &str,
    ) -> anyhow::Result<CredentialTestResult> {
        let mapped_model = normalize_model_id(model);
        let conversation_id = uuid::Uuid::new_v4().to_string();
        let state = ConversationState::new(conversation_id.clone())
            .with_agent_continuation_id(conversation_id)
            .with_agent_task_type("vibe")
            .with_chat_trigger_type("MANUAL")
            .with_current_message(CurrentMessage::new(UserInputMessage::new(
                "hello",
                mapped_model.clone(),
            )));
        let request = KiroRequest {
            conversation_state: state,
            profile_arn: None,
            additional_model_request_fields: None,
        };
        let request_body = serde_json::to_string(&request)?;

        let mut ctx = self
            .token_manager
            .acquire_context_for_id(credential_id)
            .await?;
        let _in_flight = self.token_manager.in_flight_guard(ctx.id);
        self.token_manager.record_request(ctx.id);
        self.ensure_profile_arn(&mut ctx).await?;

        let config = self.token_manager.config();
        let machine_id = machine_id::generate_from_credentials(&ctx.credentials, config);
        let endpoint = self.endpoint_for(&ctx.credentials)?;
        let started = Instant::now();

        let response = match self
            .execute_api_request_with_proxy_failover(
                &endpoint,
                &ctx,
                &machine_id,
                config,
                &request_body,
            )
            .await
        {
            Ok(result) => result.response,
            Err(e) => {
                return Ok(CredentialTestResult {
                    credential_id: ctx.id,
                    model: mapped_model,
                    success: false,
                    latency_ms: started.elapsed().as_millis() as u64,
                    http_status: None,
                    response_snippet: None,
                    error: Some(e.to_string()),
                });
            }
        };

        let status = response.status();
        let body = response.bytes().await.unwrap_or_default();
        let success = status.is_success();
        if success {
            self.token_manager.report_success(ctx.id);
        }

        Ok(CredentialTestResult {
            credential_id: ctx.id,
            model: mapped_model,
            success,
            latency_ms: started.elapsed().as_millis() as u64,
            http_status: Some(status.as_u16()),
            response_snippet: readable_response_snippet_from_bytes(&body),
            error: if success {
                None
            } else {
                Some(format!("HTTP {}", status.as_u16()))
            },
        })
    }

    /// 内部方法：带重试逻辑的 MCP API 调用
    async fn call_mcp_with_retry(
        &self,
        request_body: &str,
        group: Option<&str>,
    ) -> anyhow::Result<reqwest::Response> {
        let total_credentials = self.token_manager.available_count_in_group(group).max(1);
        let (retry_mode, retry_policy) = self.effective_retry_policy()?;
        let max_retries = Self::max_retries(total_credentials, retry_mode, &retry_policy);
        let mut last_error: Option<anyhow::Error> = None;
        let mut force_refreshed: HashSet<u64> = HashSet::new();
        let mut request_throttled_ids: HashSet<u64> = HashSet::new();
        // 会话级 RPM 记账去重（同 call_api_with_retry）
        let mut rpm_recorded: HashSet<u64> = HashSet::new();

        for attempt in 0..max_retries {
            // MCP 调用不涉及模型选择，但必须遵守客户端 Key 的凭据分组隔离。
            let ctx_result = if request_throttled_ids.is_empty() {
                self.token_manager.acquire_context(None, group).await
            } else {
                self.token_manager
                    .acquire_context_excluding(None, group, &request_throttled_ids)
                    .await
            };
            let ctx = match ctx_result {
                Ok(c) => c,
                Err(e) => {
                    if is_rate_limit_error(&e) {
                        return Err(e);
                    }
                    if let Some(rate_limit) = take_rate_limit_error(&mut last_error) {
                        return Err(rate_limit);
                    }
                    last_error = Some(e);
                    continue;
                }
            };
            // least_conn 在途计数守卫：随本次迭代作用域结束自动 -1（具名绑定，勿用裸 `_`）。
            let _in_flight = self.token_manager.in_flight_guard(ctx.id);

            // RPM 记账：本会话首次用到该凭据才记 1 次。
            if rpm_recorded.insert(ctx.id) {
                self.token_manager.record_request(ctx.id);
            }

            let config = self.token_manager.config();
            let machine_id = machine_id::generate_from_credentials(&ctx.credentials, config);

            let endpoint = match self.endpoint_for(&ctx.credentials) {
                Ok(e) => e,
                Err(e) => {
                    last_error = Some(e);
                    // endpoint 解析失败：记为失败，换下一张凭据
                    self.token_manager.report_failure(ctx.id);
                    continue;
                }
            };

            let response = match self
                .execute_mcp_request_with_proxy_failover(
                    &endpoint,
                    &ctx,
                    &machine_id,
                    config,
                    request_body,
                )
                .await
            {
                Ok(resp) => resp,
                Err(e) => {
                    tracing::warn!(
                        "MCP 请求发送失败（尝试 {}/{}）: {}",
                        attempt + 1,
                        max_retries,
                        e
                    );
                    if is_upstream_timeout(&e) {
                        return Err(e);
                    }
                    last_error = Some(e);
                    if attempt + 1 < max_retries {
                        sleep(Self::retry_delay(attempt)).await;
                    }
                    continue;
                }
            };

            let status = response.status();
            let retry_after = Self::retry_after_delay(response.headers(), &retry_policy);
            let rate_limit_error = (status.as_u16() == 429)
                .then(|| UpstreamRateLimitError::from_headers(response.headers()));
            let model_unavailable_error = status
                .is_server_error()
                .then(|| UpstreamModelUnavailableError::from_headers(response.headers()));

            // 成功响应
            if status.is_success() {
                self.token_manager.report_success(ctx.id);
                return Ok(response);
            }

            // 失败响应
            let body = response.text().await.unwrap_or_default();

            // 402 额度用尽
            if status.as_u16() == 402 && endpoint.is_monthly_request_limit(&body) {
                let has_available = self.token_manager.report_quota_exhausted(ctx.id);
                if !has_available {
                    anyhow::bail!("MCP 请求失败（所有凭据已用尽）: {} {}", status, body);
                }
                last_error = Some(anyhow::anyhow!("MCP 请求失败: {} {}", status, body));
                continue;
            }

            // 400 Bad Request
            if status.as_u16() == 400 {
                anyhow::bail!("MCP 请求失败: {} {}", status, body);
            }

            // 账号封禁：优先于 401/403/429
            if self.is_suspended_response(endpoint.as_ref(), &body) {
                tracing::error!("MCP 请求失败（账号被封禁，禁用凭据 #{} 并切换）: {} {}", ctx.id, status, body);
                if !self.token_manager.report_suspended(ctx.id, None, group) {
                    anyhow::bail!("MCP 请求失败（所有凭据已用尽）: {} {}", status, body);
                }
                last_error = Some(anyhow::anyhow!("MCP 请求失败（账号封禁）: {} {}", status, body));
                continue;
            }

            // 401/403 凭据问题
            if matches!(status.as_u16(), 401 | 403) {
                // token 被上游失效：先尝试 force-refresh，每凭据仅一次机会
                if endpoint.is_bearer_token_invalid(&body) && !force_refreshed.contains(&ctx.id) {
                    force_refreshed.insert(ctx.id);
                    tracing::info!("凭据 #{} token 疑似被上游失效，尝试强制刷新", ctx.id);
                    if Self::handle_force_refresh_result(
                        self.token_manager.force_refresh_token_for(ctx.id).await,
                    )? {
                        tracing::info!("凭据 #{} token 强制刷新成功，重试请求", ctx.id);
                        continue;
                    }
                    tracing::warn!("凭据 #{} token 强制刷新失败，计入失败", ctx.id);
                }

                let has_available = self.token_manager.report_failure(ctx.id);
                if !has_available {
                    anyhow::bail!("MCP 请求失败（所有凭据已用尽）: {} {}", status, body);
                }
                last_error = Some(anyhow::anyhow!("MCP 请求失败: {} {}", status, body));
                continue;
            }

            // 模型暂时不可用：返回 503，不重试
            if is_model_temporarily_unavailable(&body)
                && let Some(error) = model_unavailable_error
            {
                tracing::warn!("MCP 请求失败（上游模型暂时不可用，返回 503）: {} {}", status, body);
                return Err(error.into());
            }

            // 账号级限流：达到命中阈值后冷却当前凭据并切换
            if status.as_u16() == 429
                && self.token_manager.get_account_throttle_failover()
                && let Some(kind) = endpoint.account_throttle_kind(&body)
            {
                let (hits, should_cool) = self.token_manager.record_account_throttle_hit(ctx.id);
                if !should_cool {
                    let delay_ms = self.token_manager.get_account_throttle_retry_delay_ms();
                    tracing::warn!(
                        "MCP 请求失败（账号级限流，凭据 #{} 第 {} 次命中，未达冷却阈值，退避 {}ms 后重试）",
                        ctx.id,
                        hits,
                        delay_ms
                    );
                    let rate_limit =
                        rate_limit_error.unwrap_or_else(|| UpstreamRateLimitError::new(None));
                    if !rate_limit.should_retry_locally() {
                        return Err(rate_limit.into());
                    }
                    last_error = Some(rate_limit.into());
                    if delay_ms > 0 && attempt + 1 < max_retries {
                        sleep(Duration::from_millis(delay_ms)).await;
                    }
                    continue;
                }
                let cooldown = self.token_manager.account_throttle_cooldown(kind);
                let cooldown_secs = cooldown.as_secs();
                tracing::warn!(
                    "MCP 请求失败（账号级 429 {:?}，凭据 #{} 冷却 {}s 并切换）: {}",
                    kind,
                    ctx.id,
                    cooldown_secs,
                    body
                );
                let remaining = self.token_manager.report_account_throttled_for_request(
                    ctx.id,
                    kind,
                    cooldown,
                    None,
                    group,
                );
                let (rate_limit, must_wait_for_upstream) =
                    account_rate_limit_with_fallback(rate_limit_error, cooldown_secs);
                if must_wait_for_upstream || remaining == 0 {
                    return Err(rate_limit.into());
                }
                last_error = Some(rate_limit.into());
                continue;
            }

            // 非账号级 429 的网关内重试已关闭：直接交给客户端
            if status.as_u16() == 429 && !self.token_manager.model_api_429_retry_enabled() {
                return Err(rate_limit_error
                    .unwrap_or_else(|| UpstreamRateLimitError::new(None))
                    .into());
            }

            // 瞬态错误
            if matches!(status.as_u16(), 408 | 429) || status.is_server_error() {
                if status.as_u16() == 429 {
                    if let Some(rate_limit) = rate_limit_error
                        .as_ref()
                        .filter(|error| !error.should_retry_locally())
                    {
                        return Err(rate_limit.clone().into());
                    }
                    // 容量类 429 换号无意义，原号退避重试。
                    let switch_on_ordinary_429 = (retry_mode == RetryMode::Failover
                        || retry_policy.credential_switch_on_429)
                        && !is_model_capacity_limited(&body);
                    if switch_on_ordinary_429 {
                        request_throttled_ids.insert(ctx.id);
                        if self.token_manager.has_available_excluding(
                            None,
                            group,
                            &request_throttled_ids,
                        ) {
                            if retry_mode != RetryMode::Failover {
                                let cooldown = retry_after.unwrap_or_else(|| {
                                    Duration::from_millis(retry_policy.rate_limit_cooldown_ms)
                                });
                                self.token_manager.report_rate_limited(ctx.id, cooldown);
                            }
                            tracing::info!(
                                "MCP 凭据 #{} 返回普通 429，按 {} 策略优先切换其它凭据",
                                ctx.id,
                                retry_mode
                            );
                            last_error = Some(anyhow::anyhow!(
                                "MCP 请求失败（凭据 #{} 普通 429，已切换其它凭据重试）: {} {}",
                                ctx.id,
                                status,
                                body
                            ));
                            continue;
                        }
                        if retry_mode == RetryMode::Failover && !request_throttled_ids.is_empty() {
                            let keep_excluded = Some(ctx.id);
                            request_throttled_ids.clear();
                            if let Some(id) = keep_excluded {
                                request_throttled_ids.insert(id);
                            }
                        } else if retry_mode != RetryMode::Failover {
                            request_throttled_ids.clear();
                        }
                    }
                }

                tracing::warn!(
                    "MCP 请求失败（上游瞬态错误，尝试 {}/{}）: {} {}",
                    attempt + 1,
                    max_retries,
                    status,
                    body
                );
                last_error = if let Some(rate_limit) = rate_limit_error {
                    if !rate_limit.should_retry_locally() {
                        return Err(rate_limit.into());
                    }
                    Some(rate_limit.into())
                } else {
                    Some(anyhow::anyhow!("MCP 请求失败: {} {}", status, body))
                };
                if attempt + 1 < max_retries {
                    let delay = Self::retry_delay_for_status(
                        status,
                        attempt,
                        retry_mode,
                        &retry_policy,
                        retry_after,
                    );
                    sleep(delay).await;
                }
                continue;
            }

            // 其他 4xx
            if status.is_client_error() {
                anyhow::bail!("MCP 请求失败: {} {}", status, body);
            }

            // 兜底
            last_error = Some(anyhow::anyhow!("MCP 请求失败: {} {}", status, body));
            if attempt + 1 < max_retries {
                sleep(Self::retry_delay(attempt)).await;
            }
        }

        Err(last_error.unwrap_or_else(|| {
            anyhow::anyhow!("MCP 请求失败：已达到最大重试次数（{}次）", max_retries)
        }))
    }

    /// 内部方法：带重试逻辑的 API 调用
    ///
    /// 重试策略：
    /// - 每个凭据最多重试 MAX_RETRIES_PER_CREDENTIAL 次
    /// - 总重试次数 = min(凭据数量 × 每凭据重试次数, MAX_TOTAL_RETRIES)
    /// - 硬上限 9 次，避免无限重试
    async fn call_api_with_retry(
        &self,
        request_body: &str,
        is_stream: bool,
        sink: Option<&dyn TraceSink>,
        group: Option<&str>,
    ) -> anyhow::Result<KiroCallResult> {
        // 重试预算按当前请求所属分组的「可用」账号数计算（排除 disabled/throttled），
        // 避免删除/禁用凭据后仍按历史峰值获得过多无效重试（首字延迟阶梯增长的一环）。
        let total_credentials = self.token_manager.available_count_in_group(group).max(1);
        let (retry_mode, retry_policy) = self.effective_retry_policy()?;
        let max_retries = Self::max_retries(total_credentials, retry_mode, &retry_policy);
        let mut last_error: Option<anyhow::Error> = None;
        let mut force_refreshed: HashSet<u64> = HashSet::new();
        let mut request_throttled_ids: HashSet<u64> = HashSet::new();
        // 会话级 RPM 记账去重：同一凭据在本会话（含 429 重试）只记 1 次 tick；
        // 故障转移到不同凭据时各记 1 次。
        let mut rpm_recorded: HashSet<u64> = HashSet::new();
        let api_type = if is_stream { "流式" } else { "非流式" };
        // 实际发送的请求体。仅在上游明确拒绝历史思考签名时被替换为剥离版本，
        // 其余情况始终等于调用方传入的原始 body。
        let mut effective_body: Cow<'_, str> = Cow::Borrowed(request_body);
        let mut stripped_reasoning = false;

        // 尝试从请求体中提取模型信息与会话标识（会话粘性路由）
        let model = Self::extract_model_from_request(request_body);
        let session = Self::extract_session_from_request(request_body);

        for attempt in 0..max_retries {
            let attempt_start = Instant::now();
            // 获取调用上下文（绑定 index、credentials、token）
            let stage_acquire_start = Instant::now();
            let mut ctx = match self
                .token_manager
                .acquire_context_routed(
                    model.as_deref(),
                    group,
                    &request_throttled_ids,
                    session.as_deref(),
                )
                .await
            {
                Ok((c, route)) => {
                    // 命中率只统计每个请求的首次选号，重试换号不重复计入
                    if attempt == 0 {
                        self.token_manager.record_route(&route);
                        if let Some(sink) = sink {
                            sink.on_route(TraceRoute {
                                session_id: session.clone(),
                                sticky_outcome: route.sticky_outcome.as_str(),
                                previous_credential_id: route.previous_credential_id,
                            });
                        }
                    }
                    if route.sticky_outcome != StickyOutcome::Off {
                        tracing::debug!(
                            sticky = route.sticky_outcome.as_str(),
                            previous_credential_id = ?route.previous_credential_id,
                            credential_id = c.id,
                            "会话粘性选号"
                        );
                    }
                    c
                }
                Err(e) => {
                    // 选号阶段本地 RPM 打满时没有请求发到上游，单独归类
                    let kind = if is_local_rate_limit(&e) {
                        outcome::LOCAL_RATE_LIMITED
                    } else {
                        outcome::UNKNOWN
                    };
                    Self::emit_attempt(
                        sink,
                        attempt,
                        0,
                        "",
                        None,
                        kind,
                        Some(&e.to_string()),
                        attempt_start,
                    );
                    if is_rate_limit_error(&e) {
                        return Err(e);
                    }
                    if let Some(rate_limit) = take_rate_limit_error(&mut last_error) {
                        return Err(rate_limit);
                    }
                    last_error = Some(e);
                    continue;
                }
            };
            let stage_acquire = stage_acquire_start.elapsed();
            // least_conn 在途计数守卫：随本次迭代作用域结束自动 -1，覆盖所有退出路径
            // （return/continue/bail!/? 早退）。必须具名绑定，裸 `_` 会立即 Drop。
            let _in_flight = self.token_manager.in_flight_guard(ctx.id);

            // RPM 记账：本会话首次用到该凭据才记 1 次（同凭据重试不再记）。
            if rpm_recorded.insert(ctx.id) {
                self.token_manager.record_request(ctx.id);
            }

            // 确保 Enterprise / IdC 账号的真实 profileArn 已解析（流式端点强制要求）
            let stage_profile_start = Instant::now();
            self.ensure_profile_arn(&mut ctx).await?;
            let stage_profile = stage_profile_start.elapsed();

            let config = self.token_manager.config();
            let machine_id = machine_id::generate_from_credentials(&ctx.credentials, config);

            let endpoint = match self.endpoint_for(&ctx.credentials) {
                Ok(e) => e,
                Err(e) => {
                    Self::emit_attempt(
                        sink,
                        attempt,
                        ctx.id,
                        "",
                        None,
                        outcome::UNKNOWN,
                        Some(&e.to_string()),
                        attempt_start,
                    );
                    last_error = Some(e);
                    self.token_manager.report_failure(ctx.id);
                    continue;
                }
            };
            let endpoint_name = endpoint.name();

            let stage_execute_start = Instant::now();
            let attempt_result = match self
                .execute_api_request_with_proxy_failover(
                    &endpoint,
                    &ctx,
                    &machine_id,
                    config,
                    &effective_body,
                )
                .await
            {
                Ok(result) => result,
                Err(e) => {
                    tracing::warn!(
                        "API 请求发送失败（尝试 {}/{}）: {}",
                        attempt + 1,
                        max_retries,
                        e
                    );
                    Self::emit_attempt(
                        sink,
                        attempt,
                        ctx.id,
                        endpoint_name,
                        None,
                        outcome::NETWORK_ERROR,
                        Some(&e.to_string()),
                        attempt_start,
                    );
                    // 上游在读超时内没有响应：重试只会让客户端再等一轮，直接返回 504。
                    if is_upstream_timeout(&e) {
                        return Err(e);
                    }
                    // 网络错误通常是上游/链路瞬态问题，不应导致"禁用凭据"或"切换凭据"
                    // （否则一段时间网络抖动会把所有凭据都误禁用，需要重启才能恢复）
                    last_error = Some(e);
                    if attempt + 1 < max_retries {
                        sleep(Self::retry_delay(attempt)).await;
                    }
                    continue;
                }
            };
            let selected_proxy = attempt_result.proxy.clone();
            let response = attempt_result.response;

            let stage_execute = stage_execute_start.elapsed();

            let status = response.status();
            let retry_after = Self::retry_after_delay(response.headers(), &retry_policy);
            let rate_limit_error = (status.as_u16() == 429)
                .then(|| UpstreamRateLimitError::from_headers(response.headers()));
            let model_unavailable_error = status
                .is_server_error()
                .then(|| UpstreamModelUnavailableError::from_headers(response.headers()));

            // 成功响应
            if status.is_success() {
                tracing::info!(
                    "API 请求成功：凭据 #{} 端点 [{}]（尝试 {}/{}）",
                    ctx.id,
                    endpoint_name,
                    attempt + 1,
                    max_retries
                );
                // 上报本次成功链路的阶段耗时（首字之前的 provider 侧拆解：
                // acquire=选凭据+刷 token，profile_arn=解析真实 ARN，execute=上游到响应头）。
                Self::emit_stage(sink, "acquire", stage_acquire);
                Self::emit_stage(sink, "profile_arn", stage_profile);
                Self::emit_stage(sink, "execute", stage_execute);
                Self::emit_attempt(
                    sink,
                    attempt,
                    ctx.id,
                    endpoint_name,
                    Some(status.as_u16()),
                    outcome::SUCCESS,
                    None,
                    attempt_start,
                );
                self.token_manager.report_success(ctx.id);
                if let Some(session) = session.as_deref() {
                    self.token_manager.bind_session(session, ctx.id);
                }
                return Ok(KiroCallResult {
                    response,
                    credential_id: ctx.id,
                });
            }

            // 失败响应：读取 body 用于日志/错误信息
            let body = match response.text().await {
                Ok(body) => body,
                Err(e) if is_response_timeout(&e) => {
                    Self::emit_attempt(
                        sink,
                        attempt,
                        ctx.id,
                        endpoint_name,
                        Some(status.as_u16()),
                        outcome::NETWORK_ERROR,
                        Some(&e.to_string()),
                        attempt_start,
                    );
                    return Err(UpstreamTimeoutError { source: e }.into());
                }
                // 其它读取失败沿用原行为：按空 body 继续走状态码分类。
                Err(_) => String::new(),
            };

            // 402 Payment Required 且额度用尽：禁用凭据并故障转移
            if status.as_u16() == 402 && endpoint.is_monthly_request_limit(&body) {
                tracing::warn!(
                    "API 请求失败（额度已用尽，禁用凭据并切换，尝试 {}/{}）: {} {}",
                    attempt + 1,
                    max_retries,
                    status,
                    body
                );
                Self::emit_attempt(
                    sink,
                    attempt,
                    ctx.id,
                    endpoint_name,
                    Some(status.as_u16()),
                    outcome::QUOTA_EXHAUSTED,
                    Some(&body),
                    attempt_start,
                );

                let has_available = self.token_manager.report_quota_exhausted(ctx.id);
                if !has_available {
                    anyhow::bail!(
                        "{} API 请求失败（所有凭据已用尽）: {} {}",
                        api_type,
                        status,
                        body
                    );
                }

                last_error = Some(anyhow::anyhow!(
                    "{} API 请求失败: {} {}",
                    api_type,
                    status,
                    body
                ));
                continue;
            }

            // 400 Bad Request - 请求问题，重试/切换凭据无意义
            if status.as_u16() == 400 {
                // 唯一例外：可识别的历史签名失效，可通过移除 history reasoning 恢复。
                // 客户端中途换模型或改 MCP 工具集时，旧回合的 signature 会校验失败。
                // 这不是凭据问题，不惩罚账号；重试消耗既有预算，不额外加预算。
                if !stripped_reasoning
                    && attempt + 1 < max_retries
                    && is_thinking_signature_invalid(&body)
                    && let Some(stripped) = strip_history_reasoning_content(&effective_body)
                {
                    effective_body = Cow::Owned(stripped);
                    stripped_reasoning = true;
                    Self::emit_attempt(
                        sink,
                        attempt,
                        ctx.id,
                        endpoint_name,
                        Some(400),
                        outcome::BAD_REQUEST,
                        Some(&body),
                        attempt_start,
                    );
                    last_error = Some(anyhow::anyhow!(
                        "{} API 请求失败: {} {}",
                        api_type,
                        status,
                        body
                    ));
                    tracing::warn!("上游拒绝历史思考签名，移除 history reasoningContent 后重试一次");
                    continue;
                }
                Self::emit_attempt(
                    sink,
                    attempt,
                    ctx.id,
                    endpoint_name,
                    Some(400),
                    outcome::BAD_REQUEST,
                    Some(&body),
                    attempt_start,
                );
                anyhow::bail!("{} API 请求失败: {} {}", api_type, status, body);
            }

            // 账号封禁（suspended）：不限状态码，优先于 401/403/429 分支。
            // 以 Suspended 原因禁用并持久化，不参与自愈，切换其它凭据。
            if self.is_suspended_response(endpoint.as_ref(), &body) {
                tracing::error!(
                    "API 请求失败（账号被封禁，禁用凭据 #{} 并切换，尝试 {}/{}）: {} {}",
                    ctx.id,
                    attempt + 1,
                    max_retries,
                    status,
                    body
                );
                Self::emit_attempt(
                    sink, attempt, ctx.id, endpoint_name, Some(status.as_u16()),
                    outcome::ACCOUNT_SUSPENDED, Some(&body), attempt_start,
                );
                if !self
                    .token_manager
                    .report_suspended(ctx.id, model.as_deref(), group)
                {
                    anyhow::bail!(
                        "{} API 请求失败（所有凭据已用尽）: {} {}",
                        api_type,
                        status,
                        body
                    );
                }
                last_error = Some(anyhow::anyhow!(
                    "{} API 请求失败（账号封禁）: {} {}",
                    api_type,
                    status,
                    body
                ));
                continue;
            }

            // 401/403 - 更可能是凭据/权限问题：计入失败并允许故障转移
            if matches!(status.as_u16(), 401 | 403) {
                tracing::warn!(
                    "API 请求失败（可能为凭据错误，尝试 {}/{}）: {} {}",
                    attempt + 1,
                    max_retries,
                    status,
                    body
                );
                Self::emit_attempt(
                    sink,
                    attempt,
                    ctx.id,
                    endpoint_name,
                    Some(status.as_u16()),
                    outcome::AUTH_FAILED,
                    Some(&body),
                    attempt_start,
                );

                // token 被上游失效：先尝试 force-refresh，每凭据仅一次机会
                if endpoint.is_bearer_token_invalid(&body) && !force_refreshed.contains(&ctx.id) {
                    force_refreshed.insert(ctx.id);
                    tracing::info!("凭据 #{} token 疑似被上游失效，尝试强制刷新", ctx.id);
                    if Self::handle_force_refresh_result(
                        self.token_manager.force_refresh_token_for(ctx.id).await,
                    )? {
                        tracing::info!("凭据 #{} token 强制刷新成功，重试请求", ctx.id);
                        continue;
                    }
                    tracing::warn!("凭据 #{} token 强制刷新失败，计入失败", ctx.id);
                }

                let has_available = self.token_manager.report_failure(ctx.id);
                if !has_available {
                    anyhow::bail!(
                        "{} API 请求失败（所有凭据已用尽）: {} {}",
                        api_type,
                        status,
                        body
                    );
                }

                last_error = Some(anyhow::anyhow!(
                    "{} API 请求失败: {} {}",
                    api_type,
                    status,
                    body
                ));
                continue;
            }

            // 客户端请求格式错误（messages 数组违反协议）：根因在调用方，重试无意义。
            // 上游常以 5xx 返回，必须在下方「多端点降级链」「瞬态重试」之前拦截，否则会被
            // 当作上游故障在多个端点/多次重试里放大成 503 风暴。直接终止，不重试、不换端点、
            // 不切换凭据、不计入凭据失败。
            if endpoint.is_client_validation_error(&body) {
                tracing::warn!(
                    "API 请求失败（客户端请求格式错误，不重试）: {} {}",
                    status,
                    body
                );
                Self::emit_attempt(
                    sink, attempt, ctx.id, endpoint_name, Some(status.as_u16()),
                    outcome::BAD_REQUEST, Some(&body), attempt_start,
                );
                anyhow::bail!("{} API 请求失败: {} {}", api_type, status, body);
            }

            // 524 / gateway timeout：上游边缘层超时，继续在本次请求内重试（含换端点）通常只会
            // 放大客户端等待时间和 Claude 端 Retrying 轮数；快速返回，让客户端下一次调用重新建连。
            // 同样必须在多端点降级链之前拦截。
            if status.as_u16() == 524 || endpoint.is_gateway_timeout(&body) {
                tracing::warn!(
                    "API 请求失败（上游网关超时，不重试）: {} {}",
                    status,
                    body
                );
                Self::emit_attempt(
                    sink, attempt, ctx.id, endpoint_name, Some(status.as_u16()),
                    outcome::TRANSIENT, Some(&body), attempt_start,
                );
                anyhow::bail!("{} API 请求失败: {} {}", api_type, status, body);
            }

            // 多端点降级链（换桶不换号）：q / runtime.kiro.dev / codewhisperer 等是相互独立
            // 的限流桶，一个不可用时另一个仍可 200。对齐 demo 的多端点重试——在 429/408/5xx
            // 等「换端点可能有用」的瞬态错误上，用**同一张凭据**沿 fallback_chain() 依次重发。
            //
            // 关键：本块必须在下方「账号级风控」「瞬态重试」两个分支**之前**执行。
            // 否则含 "suspicious activity" 的账号级 429 会被风控分支先行拦截、冷却当前凭据并
            // 换号重试——始终停留在同一端点，永远轮不到备用桶，表现为「主端点连续重试几次才切」。
            // 前置后：任何可换端点的错误都先用同一张凭据沿链重发（不计 attempt、不退避、不切凭据）。
            // - 链中某桶成功 → 直接返回（trace 记为该桶 success，可见完整降级链路）。
            // - 整条链都失败 → 落回下方按原始（主端点）响应体分类：账号级风控走冷却换号，
            //   普通瞬态走退避重试；下一轮迭代再以主端点起手，形成桶间来回。
            // 429 分类：账号级限流（换号）/ 容量类（原号重试）/ 其它普通 429（按 retryMode）。
            let is_429 = status.as_u16() == 429;
            let throttle_kind = if is_429 {
                endpoint.account_throttle_kind(&body)
            } else {
                None
            };
            let account_rate_limited = throttle_kind.is_some();
            // 仅在账号风控转移开启时为 Some；下方冷却分支按类型取冷却时长。
            let account_throttled =
                throttle_kind.filter(|_| self.token_manager.get_account_throttle_failover());
            let capacity_limited =
                is_429 && !account_rate_limited && is_model_capacity_limited(&body);

            if matches!(status.as_u16(), 408 | 429) || status.is_server_error() {
                // 先对主端点这一跳分类并**立即**发射 trace——必须在备用桶降级之前发射，保证链路里
                // 主端点行排在备用桶行之前，顺序与真实调用一致。下方「账号级风控」「瞬态重试」两个
                // 分支因此不再重复发射本跳，仅保留控制流。
                Self::emit_attempt(
                    sink, attempt, ctx.id, endpoint_name, Some(status.as_u16()),
                    if account_throttled.is_some() {
                        outcome::ACCOUNT_THROTTLED
                    } else {
                        outcome::TRANSIENT
                    },
                    Some(&body),
                    attempt_start,
                );

                // 沿降级链依次尝试每个备用桶（换桶不换号），命中第一个 2xx 即返回；
                // 整条链都失败才落回下方的账号风控/瞬态重试逻辑。参考 demo 的多端点重试。
                for fb_name in endpoint.fallback_chain() {
                    let Some(fb_endpoint) = self.endpoints.get(*fb_name).cloned() else {
                        continue;
                    };
                    tracing::info!(
                        "端点 [{}] 返回 {}（瞬态），凭据 #{} 降级到备用端点 [{}] 重试（换桶不换号）",
                        endpoint_name,
                        status.as_u16(),
                        ctx.id,
                        fb_name
                    );
                    let fb_start = Instant::now();
                    match self
                        .execute_api_request(
                            &fb_endpoint,
                            &ctx,
                            &machine_id,
                            config,
                            &effective_body,
                            selected_proxy.clone(),
                        )
                        .await
                    {
                        Ok(fb_resp) if fb_resp.status().is_success() => {
                            let fb_status = fb_resp.status();
                            Self::emit_attempt(
                                sink, attempt, ctx.id, fb_name, Some(fb_status.as_u16()),
                                outcome::SUCCESS, None, fb_start,
                            );
                            self.token_manager.report_success(ctx.id);
                            if let Some(session) = session.as_deref() {
                                self.token_manager.bind_session(session, ctx.id);
                            }
                            tracing::info!(
                                "凭据 #{} 在备用端点 [{}] 成功（主端点 [{}] 此前 429）",
                                ctx.id,
                                fb_name,
                                endpoint_name
                            );
                            return Ok(KiroCallResult {
                                response: fb_resp,
                                credential_id: ctx.id,
                            });
                        }
                        Ok(fb_resp) => {
                            let fb_status = fb_resp.status();
                            let fb_body = fb_resp.text().await.unwrap_or_default();
                            Self::emit_attempt(
                                sink, attempt, ctx.id, fb_name, Some(fb_status.as_u16()),
                                outcome::TRANSIENT, Some(&fb_body), fb_start,
                            );
                            tracing::warn!(
                                "备用端点 [{}] 也失败（{}），尝试链中下一个桶",
                                fb_name,
                                fb_status
                            );
                        }
                        Err(e) => {
                            Self::emit_attempt(
                                sink, attempt, ctx.id, fb_name, None,
                                outcome::NETWORK_ERROR, Some(&e.to_string()), fb_start,
                            );
                            if is_upstream_timeout(&e) {
                                return Err(e);
                            }
                            tracing::warn!(
                                "备用端点 [{}] 请求发送失败（{}），尝试链中下一个桶",
                                fb_name,
                                e
                            );
                        }
                    }
                }
                // 整条降级链都失败。模型暂时不可用：只让本次请求失败并返回 503，
                // 不重试、不换号，也不做跨请求的模型冷却。
                if is_model_temporarily_unavailable(&body)
                    && let Some(error) = model_unavailable_error
                {
                    tracing::warn!(
                        "API 请求失败（上游模型暂时不可用，返回 503）: {} {}",
                        status,
                        body
                    );
                    return Err(error.into());
                }
                // 非账号级 429 的网关内重试已关闭：直接交给客户端退避。
                if is_429 && account_throttled.is_none() && !self.token_manager.model_api_429_retry_enabled() {
                    tracing::warn!(
                        "API 请求失败（普通 429 自动重试已关闭，直接返回客户端）: {}",
                        body
                    );
                    return Err(rate_limit_error
                        .unwrap_or_else(|| UpstreamRateLimitError::new(None))
                        .into());
                }
                // 落回主端点 429 分类处理。
                if status.as_u16() == 429
                    && account_throttled.is_none()
                    && rate_limit_error
                        .as_ref()
                        .is_some_and(|error| !error.should_retry_locally())
                {
                    return Err(rate_limit_error.expect("429 rate limit error").into());
                }
                let switch_on_ordinary_429 =
                    retry_mode == RetryMode::Failover || retry_policy.credential_switch_on_429;
                // 容量类 429 换号无意义，跳过切号，落入下方原号退避重试。
                if is_429 && account_throttled.is_none() && !capacity_limited && switch_on_ordinary_429 {
                    request_throttled_ids.insert(ctx.id);
                    if self.token_manager.has_available_excluding(
                        model.as_deref(),
                        group,
                        &request_throttled_ids,
                    ) {
                        if retry_mode != RetryMode::Failover {
                            let cooldown = retry_after.unwrap_or_else(|| {
                                Duration::from_millis(retry_policy.rate_limit_cooldown_ms)
                            });
                            self.token_manager.report_rate_limited(ctx.id, cooldown);
                        }
                        last_error = Some(anyhow::anyhow!(
                            "{} API 请求失败（凭据 #{} 429，备用端点也失败，已切换其它凭据重试）: {} {}",
                            api_type,
                            ctx.id,
                            status,
                            body
                        ));
                        tracing::info!(
                            "凭据 #{} 主/备用端点均返回普通 429，按 {} 策略切换其它凭据",
                            ctx.id,
                            retry_mode
                        );
                        continue;
                    }
                    if retry_mode == RetryMode::Failover && !request_throttled_ids.is_empty() {
                        let keep_excluded = Some(ctx.id);
                        request_throttled_ids.clear();
                        if let Some(id) = keep_excluded {
                            request_throttled_ids.insert(id);
                        }
                        tracing::info!(
                            "本轮可用凭据主/备用端点均返回普通 429，开启下一轮并暂避凭据 #{}。",
                            ctx.id
                        );
                    } else if retry_mode != RetryMode::Failover {
                        request_throttled_ids.clear();
                    }
                }
            }

            // 账号级限流：仅当前凭据被针对，故障转移到其它凭据可立即恢复（受配置开关控制）。
            if let Some(kind) = account_throttled {
                // 命中次数未达 accountThrottleMinHits：原号退避后重试，不冷却。
                let (hits, should_cool) = self.token_manager.record_account_throttle_hit(ctx.id);
                if !should_cool {
                    let delay_ms = self.token_manager.get_account_throttle_retry_delay_ms();
                    tracing::warn!(
                        "API 请求失败（账号级限流，凭据 #{} 第 {}/{} 次命中，未达冷却阈值，退避 {}ms 后重试，尝试 {}/{}）: {}",
                        ctx.id,
                        hits,
                        self.token_manager.get_account_throttle_min_hits(),
                        delay_ms,
                        attempt + 1,
                        max_retries,
                        body
                    );
                    let rate_limit = rate_limit_error.unwrap_or_else(|| UpstreamRateLimitError::new(None));
                    if !rate_limit.should_retry_locally() {
                        return Err(rate_limit.into());
                    }
                    last_error = Some(rate_limit.into());
                    if delay_ms > 0 && attempt + 1 < max_retries {
                        sleep(Duration::from_millis(delay_ms)).await;
                    }
                    continue;
                }

                // 风控按 accountThrottleCooldownSecs 长冷却；速率类限流通常几秒内恢复，
                // 按 accountRateLimitCooldownSecs 短冷却，避免一次上游抖动冷却掉整个号池。
                let cooldown = self.token_manager.account_throttle_cooldown(kind);
                let cooldown_secs = cooldown.as_secs();
                tracing::warn!(
                    "API 请求失败（账号级 429 {:?}，凭据 #{} 冷却 {}s 并切换，尝试 {}/{}）: {}",
                    kind,
                    ctx.id,
                    cooldown_secs,
                    attempt + 1,
                    max_retries,
                    body
                );

                let remaining = self
                    .token_manager
                    .report_account_throttled_for_request(
                        ctx.id,
                        kind,
                        cooldown,
                        model.as_deref(),
                        group,
                    );
                // 本跳 trace 已在上方降级链入口发射，此处只处理冷却与错误传播。
                // 账号级 429 通常不返回 Retry-After；此时使用本地实际冷却时间，
                // 让下游网关在同一时段内也停止调度该虚拟账号。
                let (rate_limit_error, must_wait_for_upstream) =
                    account_rate_limit_with_fallback(rate_limit_error, cooldown_secs);

                // 上游给出明确等待时间时必须立即交给客户端遵守，不能在同一请求中
                // 提前换号重试。无有效 Retry-After 时仍允许按既有策略故障转移。
                if must_wait_for_upstream {
                    return Err(rate_limit_error.into());
                }

                if remaining == 0 {
                    return Err(rate_limit_error.into());
                }
                last_error = Some(rate_limit_error.into());
                continue;
            }

            // 账号级限流，但账号风控转移**已关闭**：打日志说明，让开关效果可见。
            // 不冷却，按普通 429 策略处理。
            if account_rate_limited && account_throttled.is_none() {
                tracing::warn!(
                    "检测到账号级限流（凭据 #{}），但账号风控转移已关闭 \
                     (account_throttle_failover=false)，按普通 429 策略处理（不冷却）",
                    ctx.id
                );
            }

            // 429/408/5xx - 瞬态上游错误：重试但不禁用或切换凭据
            // （避免 429 high traffic / 502 high load 等瞬态错误把所有凭据锁死）
            // 注：这些状态的多端点降级已在上方「账号级风控」分支之前沿链统一处理过；
            // 走到这里说明主端点失败且整条降级链也失败，按瞬态错误退避重试。
            if matches!(status.as_u16(), 408 | 429) || status.is_server_error() {
                tracing::warn!(
                    "API 请求失败（上游瞬态错误，尝试 {}/{}）: {} {}",
                    attempt + 1,
                    max_retries,
                    status,
                    body
                );
                // 本跳 trace 已在上方多端点降级块（408|429|5xx 全部覆盖）统一发射，此处不再重发，
                // 避免重复行。
                last_error = if let Some(rate_limit) = rate_limit_error {
                    if !rate_limit.should_retry_locally() {
                        return Err(rate_limit.into());
                    }
                    Some(rate_limit.into())
                } else {
                    Some(anyhow::anyhow!(
                        "{} API 请求失败: {} {}",
                        api_type,
                        status,
                        body
                    ))
                };
                if attempt + 1 < max_retries {
                    let delay = Self::retry_delay_for_status(
                        status,
                        attempt,
                        retry_mode,
                        &retry_policy,
                        retry_after,
                    );
                    sleep(delay).await;
                }
                continue;
            }

            // 其他 4xx - 通常为请求/配置问题：直接返回，不计入凭据失败
            if status.is_client_error() {
                Self::emit_attempt(
                    sink,
                    attempt,
                    ctx.id,
                    endpoint_name,
                    Some(status.as_u16()),
                    outcome::BAD_REQUEST,
                    Some(&body),
                    attempt_start,
                );
                anyhow::bail!("{} API 请求失败: {} {}", api_type, status, body);
            }

            // 兜底：当作可重试的瞬态错误处理（不切换凭据）
            tracing::warn!(
                "API 请求失败（未知错误，尝试 {}/{}）: {} {}",
                attempt + 1,
                max_retries,
                status,
                body
            );
            Self::emit_attempt(
                sink,
                attempt,
                ctx.id,
                endpoint_name,
                Some(status.as_u16()),
                outcome::UNKNOWN,
                Some(&body),
                attempt_start,
            );
            last_error = Some(anyhow::anyhow!(
                "{} API 请求失败: {} {}",
                api_type,
                status,
                body
            ));
            if attempt + 1 < max_retries {
                sleep(Self::retry_delay(attempt)).await;
            }
        }

        // 所有重试都失败
        Err(last_error.unwrap_or_else(|| {
            anyhow::anyhow!(
                "{} API 请求失败：已达到最大重试次数（{}次）",
                api_type,
                max_retries
            )
        }))
    }

    /// 向 trace sink 上报一跳结果（sink 为 None 时无开销）
    #[allow(clippy::too_many_arguments)]
    fn emit_attempt(
        sink: Option<&dyn TraceSink>,
        attempt: usize,
        credential_id: u64,
        endpoint: &str,
        http_status: Option<u16>,
        outcome: &str,
        error_body: Option<&str>,
        started: Instant,
    ) {
        let Some(sink) = sink else { return };
        sink.on_attempt(TraceAttempt {
            attempt: attempt as u32,
            credential_id,
            endpoint: endpoint.to_string(),
            http_status,
            outcome: outcome.to_string(),
            error_snippet: error_body.and_then(truncate_snippet),
            duration_ms: started.elapsed().as_millis() as u64,
        });
    }

    /// 向 trace sink 上报一个阶段耗时（sink 为 None 时无开销）。
    /// 用于把首字前的耗时拆到 acquire(选凭据+刷 token) / profile_arn(解析 ARN) /
    /// execute(上游首字) 等细粒度阶段，便于分析延迟来源。
    fn emit_stage(sink: Option<&dyn TraceSink>, name: &str, elapsed: std::time::Duration) {
        let Some(sink) = sink else { return };
        sink.on_stage(TraceStage {
            name: name.to_string(),
            duration_ms: elapsed.as_millis() as u64,
        });
    }

    /// 从请求体中提取模型信息
    ///
    /// 尝试解析 JSON 请求体，提取 conversationState.currentMessage.userInputMessage.modelId
    fn extract_model_from_request(request_body: &str) -> Option<String> {
        use serde_json::Value;

        let json: Value = serde_json::from_str(request_body).ok()?;

        json.get("conversationState")?
            .get("currentMessage")?
            .get("userInputMessage")?
            .get("modelId")?
            .as_str()
            .map(|s| s.to_string())
    }

    /// 从请求体中提取会话标识 `conversationState.conversationId`
    fn extract_session_from_request(request_body: &str) -> Option<String> {
        use serde_json::Value;

        let json: Value = serde_json::from_str(request_body).ok()?;
        json.get("conversationState")?
            .get("conversationId")?
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
    }

    fn effective_retry_policy(&self) -> anyhow::Result<(RetryMode, RetryPolicy)> {
        let (mode, _, effective) = self.token_manager.get_retry_policy()?;
        Ok((mode, effective))
    }

    fn max_retries(total_credentials: usize, mode: RetryMode, policy: &RetryPolicy) -> usize {
        if mode == RetryMode::Failover {
            (total_credentials.max(1) * MAX_RETRIES_PER_CREDENTIAL).min(MAX_TOTAL_RETRIES)
        } else {
            (total_credentials.max(1) * policy.max_request_retries).min(MAX_POLICY_TOTAL_RETRIES)
        }
    }

    fn retry_after_delay(headers: &header::HeaderMap, policy: &RetryPolicy) -> Option<Duration> {
        if !policy.respect_retry_after {
            return None;
        }

        let value = headers.get(header::RETRY_AFTER)?.to_str().ok()?.trim();
        if let Ok(seconds) = value.parse::<u64>() {
            return Some(Duration::from_secs(seconds));
        }

        if let Ok(date) = httpdate::parse_http_date(value) {
            if let Ok(duration) = date.duration_since(std::time::SystemTime::now()) {
                return Some(duration);
            }
        }

        None
    }

    fn retry_delay(attempt: usize) -> Duration {
        // 指数退避 + 少量抖动，避免上游抖动时放大故障
        const BASE_MS: u64 = 200;
        const MAX_MS: u64 = 2_000;
        let exp = BASE_MS.saturating_mul(2u64.saturating_pow(attempt.min(6) as u32));
        let backoff = exp.min(MAX_MS);
        let jitter_max = (backoff / 4).max(1);
        let jitter = fastrand::u64(0..=jitter_max);
        Duration::from_millis(backoff.saturating_add(jitter))
    }

    fn retry_delay_policy(attempt: usize, policy: &RetryPolicy) -> Duration {
        let exp = policy
            .base_backoff_ms
            .saturating_mul(2u64.saturating_pow(attempt.min(6) as u32));
        let backoff = exp.min(policy.max_backoff_ms);
        let jitter_max = (backoff / 4).max(1);
        let jitter = fastrand::u64(0..=jitter_max);
        Duration::from_millis(backoff.saturating_add(jitter))
    }

    fn retry_delay_for_status(
        status: reqwest::StatusCode,
        attempt: usize,
        mode: RetryMode,
        policy: &RetryPolicy,
        retry_after: Option<Duration>,
    ) -> Duration {
        if mode == RetryMode::Failover {
            if status.as_u16() == 429 {
                Self::retry_delay_throttle(attempt)
            } else {
                Self::retry_delay(attempt)
            }
        } else if status.as_u16() == 429 {
            retry_after.unwrap_or_else(|| Self::retry_delay_policy(attempt, policy))
        } else {
            Self::retry_delay_policy(attempt, policy)
        }
    }

    /// 429 限流专用退避：比通用退避更长。
    ///
    /// 上游 429（SERVICE_REQUEST_RATE_EXCEEDED）是账号级速率配额耗尽，需要更长
    /// 时间恢复；用通用的 ≤2s 快速退避只会让请求在配额恢复前反复撞墙、持续触顶。
    /// 这里 base 1s、封顶 8s，给账号配额留出恢复窗口。
    fn retry_delay_throttle(attempt: usize) -> Duration {
        const BASE_MS: u64 = 1_000;
        const MAX_MS: u64 = 8_000;
        let exp = BASE_MS.saturating_mul(2u64.saturating_pow(attempt.min(6) as u32));
        let backoff = exp.min(MAX_MS);
        let jitter_max = (backoff / 4).max(1);
        let jitter = fastrand::u64(0..=jitter_max);
        Duration::from_millis(backoff.saturating_add(jitter))
    }

    /// 返回是否刷新成功；类型化刷新 429 原样传播，其他刷新失败交回调用方按认证失败处理。
    fn handle_force_refresh_result(result: anyhow::Result<()>) -> anyhow::Result<bool> {
        match result {
            Ok(()) => Ok(true),
            Err(error) if is_rate_limit_error(&error) => Err(error),
            Err(_) => Ok(false),
        }
    }
}

/// 只匹配明确的上游错误码，不匹配错误消息里的任意词。
///
/// 泛化的「签名无效」可能指认证问题，不能据此改写历史。
fn is_thinking_signature_invalid(body: &str) -> bool {
    const CODE: &str = "THINKING_SIGNATURE_INVALID";
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return body.trim() == CODE;
    };
    ["reason", "code", "__type"]
        .iter()
        .any(|key| value.get(key).and_then(|v| v.as_str()) == Some(CODE))
}

/// 只移除历史 **assistant** 消息的原生 reasoning。
///
/// 当前输入、effort、工具、路由字段与其它历史字段全部原样保留；
/// `userInputMessage` 下的同名键不碰。无可移除内容时返回 `None`，避免无效重试。
fn strip_history_reasoning_content(request_body: &str) -> Option<String> {
    let mut value: serde_json::Value = serde_json::from_str(request_body).ok()?;
    let history = value
        .get_mut("conversationState")?
        .get_mut("history")?
        .as_array_mut()?;
    let mut changed = false;
    for message in history {
        if let Some(assistant) = message
            .get_mut("assistantResponseMessage")
            .and_then(|v| v.as_object_mut())
        {
            changed |= assistant.remove("reasoningContent").is_some();
        }
    }
    changed.then(|| serde_json::to_string(&value).ok()).flatten()
}

fn is_rate_limit_error(error: &anyhow::Error) -> bool {
    error.downcast_ref::<UpstreamRateLimitError>().is_some()
}

fn is_local_rate_limit(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<UpstreamRateLimitError>()
        .is_some_and(UpstreamRateLimitError::is_local)
}

fn take_rate_limit_error(last_error: &mut Option<anyhow::Error>) -> Option<anyhow::Error> {
    if last_error
        .as_ref()
        .is_some_and(|error| error.downcast_ref::<UpstreamRateLimitError>().is_some())
    {
        last_error.take()
    } else {
        None
    }
}

/// 为账号风控 429 补齐本地冷却时间，并区分上游是否明确要求等待。
fn account_rate_limit_with_fallback(
    rate_limit: Option<UpstreamRateLimitError>,
    cooldown_secs: u64,
) -> (UpstreamRateLimitError, bool) {
    let must_wait_for_upstream = rate_limit
        .as_ref()
        .is_some_and(|error| !error.should_retry_locally());
    let error = match rate_limit {
        Some(error) if error.retry_after().is_some() => error,
        _ => UpstreamRateLimitError::new(Some(cooldown_secs.to_string())),
    };
    (error, must_wait_for_upstream)
}

#[cfg(test)]
mod rate_limit_tests {
    use super::*;

    #[test]
    fn preserves_typed_rate_limit_when_later_credential_selection_fails() {
        let mut last_error = Some(anyhow::Error::new(UpstreamRateLimitError::new(Some(
            "45".to_string(),
        ))));

        // A concurrent request may cool the final credential before the next acquisition.
        // The earlier upstream 429 must win over the later generic selection failure.
        let returned = take_rate_limit_error(&mut last_error)
            .unwrap_or_else(|| anyhow::anyhow!("所有凭据均已禁用"));

        let rate_limit = returned
            .downcast_ref::<UpstreamRateLimitError>()
            .expect("应保留最初的类型化 429");
        assert_eq!(rate_limit.retry_after(), Some("45"));
        assert!(last_error.is_none());
    }

    #[test]
    fn does_not_relabel_generic_error_as_rate_limit() {
        let mut last_error = Some(anyhow::anyhow!("所有凭据均已禁用"));
        assert!(take_rate_limit_error(&mut last_error).is_none());
        assert!(last_error.is_some());
    }

    #[test]
    fn account_rate_limit_uses_cooldown_when_retry_after_is_missing() {
        let (error, must_wait) = account_rate_limit_with_fallback(
            Some(UpstreamRateLimitError::new(None)),
            300,
        );

        assert_eq!(error.retry_after(), Some("300"));
        assert!(!must_wait, "无上游等待值时仍可按账号冷却策略故障转移");
    }

    #[test]
    fn account_rate_limit_honors_explicit_upstream_retry_after() {
        let (error, must_wait) = account_rate_limit_with_fallback(
            Some(UpstreamRateLimitError::new(Some("90".to_string()))),
            300,
        );

        assert_eq!(error.retry_after(), Some("90"));
        assert!(must_wait, "上游明确要求等待时不得在内部提前重试");
    }

    #[test]
    fn force_refresh_rate_limit_is_propagated_instead_of_counted_as_auth_failure() {
        let error = anyhow::Error::new(UpstreamRateLimitError::new(Some("60".to_string())));
        let returned = KiroProvider::handle_force_refresh_result(Err(error))
            .expect_err("强制刷新 429 应立即传播");

        let rate_limit = returned
            .downcast_ref::<UpstreamRateLimitError>()
            .expect("应保留类型化 429");
        assert_eq!(rate_limit.retry_after(), Some("60"));
    }

    #[test]
    fn generic_force_refresh_failure_remains_an_auth_failure() {
        let outcome = KiroProvider::handle_force_refresh_result(Err(anyhow::anyhow!(
            "invalid refresh token",
        )))
        .unwrap();
        assert!(!outcome);
    }

    #[test]
    fn current_acquire_rate_limit_is_detected_before_outer_retry() {
        let error = anyhow::Error::new(UpstreamRateLimitError::new(Some("30".to_string())));
        assert!(is_rate_limit_error(&error));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kiro::parser::crc::crc32;

    fn string_header(name: &str, value: &str) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
        out.push(7);
        out.extend_from_slice(&(value.len() as u16).to_be_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    fn event_stream_frame(event_type: &str, payload: &str) -> Vec<u8> {
        let mut headers = Vec::new();
        headers.extend(string_header(":event-type", event_type));
        headers.extend(string_header(":content-type", "application/json"));
        headers.extend(string_header(":message-type", "event"));

        let total_len = 12 + headers.len() + payload.len() + 4;
        let mut frame = Vec::new();
        frame.extend_from_slice(&(total_len as u32).to_be_bytes());
        frame.extend_from_slice(&(headers.len() as u32).to_be_bytes());
        frame.extend_from_slice(&crc32(&frame).to_be_bytes());
        frame.extend(headers);
        frame.extend_from_slice(payload.as_bytes());
        let checksum = crc32(&frame);
        frame.extend_from_slice(&checksum.to_be_bytes());
        frame
    }

    #[test]
    fn readable_response_snippet_decodes_event_stream_assistant_text() {
        let mut body = Vec::new();
        body.extend(event_stream_frame(
            "assistantResponseEvent",
            r#"{"content":"Hello ","modelId":"glm-5"}"#,
        ));
        body.extend(event_stream_frame(
            "assistantResponseEvent",
            r#"{"content":"world","modelId":"glm-5"}"#,
        ));
        body.extend(event_stream_frame(
            "meteringEvent",
            r#"{"unit":"credit","usage":0.1}"#,
        ));

        assert_eq!(
            readable_response_snippet_from_bytes(&body).as_deref(),
            Some("Hello world")
        );
    }

    #[test]
    fn readable_response_snippet_falls_back_to_plain_text() {
        assert_eq!(
            readable_response_snippet_from_bytes(b"{\"message\":\"bad request\"}").as_deref(),
            Some("{\"message\":\"bad request\"}")
        );
    }

    #[test]
    fn plain_json_error_body_skips_event_stream_decoding() {
        // 上游 400 的 JSON 错误体必须被识别为纯文本，避免 prelude 容错逐字节跳过
        let body = br#"{"message":"Invalid model ID.","reason":"INVALID_MODEL_ID"}"#;
        assert!(is_plain_text_body(body));
        assert_eq!(
            readable_response_snippet_from_bytes(body).as_deref(),
            Some(r#"{"message":"Invalid model ID.","reason":"INVALID_MODEL_ID"}"#)
        );
    }

    #[test]
    fn event_stream_body_is_not_treated_as_plain_text() {
        let body = event_stream_frame("assistantResponseEvent", r#"{"content":"hi"}"#);
        assert!(!is_plain_text_body(&body));
        assert_eq!(
            readable_response_snippet_from_bytes(&body).as_deref(),
            Some("hi")
        );
    }
}

#[cfg(test)]
mod history_reasoning_strip_tests {
    use super::*;
    use serde_json::{Value, json};

    fn request_body() -> Value {
        json!({
            "conversationState": {
                "conversationId": "test-reasoning-session",
                "currentMessage": {
                    "userInputMessage": {"content": "continue", "modelId": "claude-opus-5.5"}
                },
                "history": [
                    {"userInputMessage": {"content": "hello", "reasoningContent": "untouched"}},
                    {"assistantResponseMessage": {
                        "content": "answer",
                        "toolUses": [{"toolUseId": "tool-1"}],
                        "reasoningContent": {"reasoningText": {"text": "private", "signature": "old"}}
                    }},
                    {"assistantResponseMessage": {
                        "content": " ",
                        "reasoningContent": {"redactedContent": "sealed"}
                    }}
                ]
            },
            "additionalModelRequestFields": {"output_config": {"effort": "high"}},
            "profileArn": "original-profile"
        })
    }

    #[test]
    fn detection_requires_explicit_thinking_signature_code() {
        for body in [
            r#"{"reason":"THINKING_SIGNATURE_INVALID"}"#,
            r#"{"code":"THINKING_SIGNATURE_INVALID"}"#,
            r#"{"__type":"THINKING_SIGNATURE_INVALID"}"#,
            "THINKING_SIGNATURE_INVALID",
        ] {
            assert!(is_thinking_signature_invalid(body), "{body}");
        }
        // 泛化的签名/认证错误不得触发历史改写
        for body in [
            r#"{"reason":"INVALID_SIGNATURE"}"#,
            r#"{"message":"Invalid signature while thinking"}"#,
            r#"{"reason":"NOT_THINKING_SIGNATURE_INVALID"}"#,
            r#"{"reason":"CONTENT_LENGTH_EXCEEDS_THRESHOLD"}"#,
            "malformed THINKING_SIGNATURE_INVALID body",
            "{}",
        ] {
            assert!(!is_thinking_signature_invalid(body), "{body}");
        }
    }

    #[test]
    fn stripping_removes_only_assistant_history_reasoning() {
        let original = request_body();
        let stripped: Value =
            serde_json::from_str(&strip_history_reasoning_content(&original.to_string()).unwrap())
                .unwrap();

        let history = stripped["conversationState"]["history"].as_array().unwrap();
        // userInputMessage 下的同名键不碰
        assert_eq!(history[0]["userInputMessage"]["reasoningContent"], "untouched");
        // assistant 的 reasoningContent 被移除，正文与工具保留
        assert!(history[1]["assistantResponseMessage"].get("reasoningContent").is_none());
        assert_eq!(history[1]["assistantResponseMessage"]["content"], "answer");
        assert_eq!(
            history[1]["assistantResponseMessage"]["toolUses"][0]["toolUseId"],
            "tool-1"
        );
        assert!(history[2]["assistantResponseMessage"].get("reasoningContent").is_none());
        // 当前输入、effort、路由字段原样保留
        assert_eq!(stripped["additionalModelRequestFields"], original["additionalModelRequestFields"]);
        assert_eq!(stripped["profileArn"], "original-profile");
        assert_eq!(
            stripped["conversationState"]["currentMessage"],
            original["conversationState"]["currentMessage"]
        );
    }

    #[test]
    fn stripping_is_idempotent_and_reports_no_change() {
        let once = strip_history_reasoning_content(&request_body().to_string()).unwrap();
        // 已无可移除内容时返回 None，避免触发无意义的重试
        assert!(strip_history_reasoning_content(&once).is_none());
    }

    #[test]
    fn stripping_rejects_malformed_or_unrelated_bodies() {
        assert!(strip_history_reasoning_content("not json").is_none());
        assert!(strip_history_reasoning_content("{}").is_none());
        assert!(
            strip_history_reasoning_content(&json!({"conversationState": {"history": []}}).to_string())
                .is_none()
        );
    }
}

#[cfg(test)]
mod upstream_connection_tests {
    use super::*;
    use crate::model::config::Config;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// 把请求发到本地测试服务的端点，不附加任何端点特有头。
    struct LocalEndpoint {
        url: String,
    }

    impl KiroEndpoint for LocalEndpoint {
        fn name(&self) -> &'static str {
            "local"
        }
        fn api_url(&self, _ctx: &RequestContext<'_>) -> String {
            self.url.clone()
        }
        fn mcp_url(&self, _ctx: &RequestContext<'_>) -> String {
            self.url.clone()
        }
        fn decorate_api(&self, req: reqwest::RequestBuilder, _ctx: &RequestContext<'_>) -> reqwest::RequestBuilder {
            req
        }
        fn decorate_mcp(&self, req: reqwest::RequestBuilder, _ctx: &RequestContext<'_>) -> reqwest::RequestBuilder {
            req
        }
        fn transform_api_body(&self, body: &str, _ctx: &RequestContext<'_>) -> String {
            body.to_string()
        }
    }

    fn provider_for(addr: std::net::SocketAddr, read_timeout_secs: u64) -> KiroProvider {
        // Config 含私有字段，不能用结构体更新语法，经反序列化构造。
        let config: Config = serde_json::from_value(serde_json::json!({
            "upstreamReadTimeoutSecs": read_timeout_secs,
        }))
        .unwrap();
        let credential = KiroCredentials {
            kiro_api_key: Some("ksk_test_key".to_string()),
            ..KiroCredentials::default()
        };
        let manager = MultiTokenManager::new(config, vec![credential], None, None, false).unwrap();

        let mut endpoints: HashMap<String, Arc<dyn KiroEndpoint>> = HashMap::new();
        endpoints.insert(
            "local".to_string(),
            Arc::new(LocalEndpoint {
                url: format!("http://{addr}/"),
            }),
        );
        KiroProvider::with_proxy(Arc::new(manager), None, endpoints, "local".to_string(), None)
    }

    /// 读完一个带 Content-Length 的请求，返回请求头文本；连接关闭时返回 None。
    async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<String> {
        let mut buf = Vec::new();
        let header_end = loop {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            let mut chunk = [0u8; 2048];
            let n = socket.read(&mut chunk).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
        let content_length: usize = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let mut remaining = (header_end + content_length).saturating_sub(buf.len());
        while remaining > 0 {
            let mut chunk = [0u8; 2048];
            let n = socket.read(&mut chunk).await.ok()?;
            if n == 0 {
                return None;
            }
            remaining = remaining.saturating_sub(n);
        }
        Some(head)
    }

    /// 上游连接要在请求之间复用：两次调用只建立一条连接，且不再发送 `Connection: close`。
    #[tokio::test]
    async fn upstream_connection_is_reused_across_requests() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let heads = Arc::new(Mutex::new(Vec::<String>::new()));
        {
            let accepted = accepted.clone();
            let heads = heads.clone();
            tokio::spawn(async move {
                while let Ok((mut socket, _)) = listener.accept().await {
                    accepted.fetch_add(1, Ordering::SeqCst);
                    let heads = heads.clone();
                    tokio::spawn(async move {
                        while let Some(head) = read_request(&mut socket).await {
                            heads.lock().push(head);
                            if socket
                                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                    });
                }
            });
        }

        let provider = provider_for(addr, 5);
        for _ in 0..2 {
            let result = provider.call_api("{}", None, None).await.unwrap();
            assert_eq!(result.response.text().await.unwrap(), "ok");
        }

        assert_eq!(accepted.load(Ordering::SeqCst), 1, "第二次请求应复用已有连接");
        let heads = heads.lock();
        assert_eq!(heads.len(), 2);
        for head in heads.iter() {
            assert!(!head.contains("connection: close"), "不应再强制关闭连接: {head}");
        }
    }

    /// 上游接受连接后不返回响应：读超时到期后立即以 `UpstreamTimeoutError` 结束，
    /// 不在同一次调用里重试（否则客户端要多等好几轮读超时）。
    #[tokio::test]
    async fn silent_upstream_fails_fast_with_timeout_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        {
            let accepted = accepted.clone();
            tokio::spawn(async move {
                let mut held = Vec::new();
                while let Ok((socket, _)) = listener.accept().await {
                    accepted.fetch_add(1, Ordering::SeqCst);
                    held.push(socket);
                }
            });
        }

        let provider = provider_for(addr, 1);
        let started = Instant::now();
        let error = match provider.call_api("{}", None, None).await {
            Ok(_) => panic!("静默的上游不应返回成功"),
            Err(error) => error,
        };

        assert!(
            error.downcast_ref::<UpstreamTimeoutError>().is_some(),
            "应为类型化的上游超时，实际: {error:?}"
        );
        assert_eq!(accepted.load(Ordering::SeqCst), 1, "超时后不应重试");
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "应在一个读超时周期内返回，实际耗时 {:?}",
            started.elapsed()
        );
    }

    /// 上游直接拒绝连接属于普通网络错误：保留原有的重试行为，不映射为超时。
    #[tokio::test]
    async fn refused_connection_is_not_reported_as_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let provider = provider_for(addr, 1);
        let error = match provider.call_api("{}", None, None).await {
            Ok(_) => panic!("连接被拒绝时不应返回成功"),
            Err(error) => error,
        };
        assert!(
            error.downcast_ref::<UpstreamTimeoutError>().is_none(),
            "连接失败不应被当成上游响应超时: {error:?}"
        );
    }
}

#[cfg(test)]
mod rate_limit_classification_tests {
    use super::*;
    use crate::model::config::Config;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// 在请求头中标出凭据 ID，便于测试服务按凭据返回不同响应。
    struct TaggingEndpoint {
        url: String,
    }

    impl KiroEndpoint for TaggingEndpoint {
        fn name(&self) -> &'static str {
            "local"
        }
        fn api_url(&self, _ctx: &RequestContext<'_>) -> String {
            self.url.clone()
        }
        fn mcp_url(&self, _ctx: &RequestContext<'_>) -> String {
            self.url.clone()
        }
        fn decorate_api(&self, req: reqwest::RequestBuilder, ctx: &RequestContext<'_>) -> reqwest::RequestBuilder {
            req.header("x-cred", ctx.credentials.id.unwrap_or(0).to_string())
        }
        fn decorate_mcp(&self, req: reqwest::RequestBuilder, ctx: &RequestContext<'_>) -> reqwest::RequestBuilder {
            req.header("x-cred", ctx.credentials.id.unwrap_or(0).to_string())
        }
        fn transform_api_body(&self, body: &str, _ctx: &RequestContext<'_>) -> String {
            body.to_string()
        }
    }

    type Script = Arc<dyn Fn(u64, usize) -> (u16, String) + Send + Sync>;

    /// 启动测试服务。`script(凭据 ID, 该凭据第几次请求)` 返回 (状态码, 响应体)。
    /// 返回地址与按顺序记录的凭据 ID。
    async fn serve(script: Script) -> (std::net::SocketAddr, Arc<Mutex<Vec<u64>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::<u64>::new()));
        let seen_task = seen.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let seen = seen_task.clone();
                let script = script.clone();
                tokio::spawn(async move {
                    loop {
                        let mut buf = Vec::new();
                        let header_end = loop {
                            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break pos + 4;
                            }
                            let mut chunk = [0u8; 4096];
                            match socket.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
                        let field = |name: &str| {
                            head.lines()
                                .find_map(|line| line.strip_prefix(name))
                                .map(|v| v.trim().to_string())
                        };
                        let length: usize =
                            field("content-length:").and_then(|v| v.parse().ok()).unwrap_or(0);
                        let mut remaining = (header_end + length).saturating_sub(buf.len());
                        while remaining > 0 {
                            let mut chunk = [0u8; 4096];
                            match socket.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => remaining = remaining.saturating_sub(n),
                            }
                        }
                        let cred: u64 = field("x-cred:").and_then(|v| v.parse().ok()).unwrap_or(0);
                        let nth = {
                            let mut seen = seen.lock();
                            seen.push(cred);
                            seen.iter().filter(|id| **id == cred).count()
                        };
                        let (status, body) = script(cred, nth);
                        let response = format!(
                            "HTTP/1.1 {status} X\r\nContent-Length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        if socket.write_all(response.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (addr, seen)
    }

    fn provider(addr: std::net::SocketAddr, config: serde_json::Value, ids: &[u64]) -> KiroProvider {
        let config: Config = serde_json::from_value(config).unwrap();
        let creds = ids
            .iter()
            .map(|id| KiroCredentials {
                id: Some(*id),
                priority: *id as u32,
                kiro_api_key: Some(format!("ksk_test_{id}")),
                ..KiroCredentials::default()
            })
            .collect();
        let manager = MultiTokenManager::new(config, creds, None, None, false).unwrap();
        let mut endpoints: HashMap<String, Arc<dyn KiroEndpoint>> = HashMap::new();
        endpoints.insert(
            "local".to_string(),
            Arc::new(TaggingEndpoint {
                url: format!("http://{addr}/"),
            }),
        );
        KiroProvider::with_proxy(Arc::new(manager), None, endpoints, "local".to_string(), None)
    }

    fn priority_config(extra: serde_json::Value) -> serde_json::Value {
        let mut config = serde_json::json!({"loadBalancingMode": "priority"});
        config
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        config
    }

    const ACCOUNT_429: &str = r#"{"message":"slow down","reason":"USER_REQUEST_RATE_EXCEEDED"}"#;
    const SUSPICIOUS_429: &str = r#"{"message":"Due to suspicious activity, we are imposing temporary limits on how frequently your account can send a request to Kiro while we investigate.","reason":null}"#;
    const CAPACITY_429: &str =
        r#"{"message":"I am experiencing high traffic","reason":"INSUFFICIENT_MODEL_CAPACITY"}"#;
    const SUSPENDED_403: &str = r#"{"message":"Your User ID is temporarily suspended.","reason":"TEMPORARILY_SUSPENDED"}"#;

    /// 会话粘性：会话在 #2 成功后被绑定，#1 恢复后同会话仍落在 #2，新会话按负载均衡选 #1。
    #[tokio::test]
    async fn session_sticks_to_credential_that_served_it() {
        let first_hit = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let flag = first_hit.clone();
        let (addr, seen) = serve(Arc::new(move |cred, _| {
            // #1 第一次返回账号级 429，让会话切到 #2 并绑定；之后 #1 正常
            if cred == 1 && flag.swap(false, std::sync::atomic::Ordering::SeqCst) {
                (429, ACCOUNT_429.into())
            } else {
                (200, "ok".into())
            }
        }))
        .await;
        // least_conn 每次重新选号（空闲时按优先级），可区分粘性与 priority 模式的 current_id 惯性
        let provider = provider(addr, serde_json::json!({"loadBalancingMode": "least_conn"}), &[1, 2]);
        let body_a = r#"{"conversationState":{"conversationId":"sess-A"}}"#;
        let body_b = r#"{"conversationState":{"conversationId":"sess-B"}}"#;

        assert_eq!(provider.call_api(body_a, None, None).await.unwrap().credential_id, 2);
        // #1 的账号级冷却仍在，先解除，确认粘性而非冷却决定了选号
        provider.token_manager.set_disabled(1, false).unwrap();
        assert_eq!(provider.call_api(body_a, None, None).await.unwrap().credential_id, 2);
        assert_eq!(provider.call_api(body_b, None, None).await.unwrap().credential_id, 1);
        assert_eq!(*seen.lock(), vec![1, 2, 2, 1]);

        let stats = provider.token_manager.session_affinity().stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 2, "两个会话各有一次首轮 miss");
        assert_eq!(stats.active_bindings, 2);
    }

    #[test]
    fn extract_session_reads_conversation_id() {
        assert_eq!(
            KiroProvider::extract_session_from_request(
                r#"{"conversationState":{"conversationId":" c1 "}}"#
            )
            .as_deref(),
            Some("c1")
        );
        assert_eq!(
            KiroProvider::extract_session_from_request(r#"{"conversationState":{"conversationId":""}}"#),
            None
        );
        assert_eq!(KiroProvider::extract_session_from_request("{}"), None);
    }

    #[tokio::test]
    async fn account_429_by_reason_switches_credential() {
        let (addr, seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (429, ACCOUNT_429.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(addr, priority_config(serde_json::json!({})), &[1, 2]);

        let result = provider.call_api("{}", None, None).await.unwrap();
        assert_eq!(result.credential_id, 2);
        assert_eq!(*seen.lock(), vec![1, 2]);
    }

    /// 回归：速率类账号 429 只做短冷却（rate_limited），不得按 suspicious activity 风控长冷却。
    #[tokio::test]
    async fn rate_limit_429_gets_short_cooldown_not_risk_control_cooldown() {
        let (addr, _seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (429, ACCOUNT_429.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({
                "accountThrottleCooldownSecs": 1800,
                "accountRateLimitCooldownSecs": 20
            })),
            &[1, 2],
        );

        assert_eq!(provider.call_api("{}", None, None).await.unwrap().credential_id, 2);
        let snapshot = provider.token_manager.snapshot();
        let first = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        assert_eq!(first.throttled_remaining_secs, None, "速率类 429 不应进入风控冷却");
        let remaining_ms = first.rate_limited_remaining_ms.expect("应进入 429 短冷却");
        assert!(remaining_ms <= 20_000, "冷却时长应取 accountRateLimitCooldownSecs: {remaining_ms}");
    }

    /// 号池内所有账号同时被速率限流时，返回带短 Retry-After 的 429，而不是把号池冷却 30 分钟。
    #[tokio::test]
    async fn rate_limit_429_on_every_credential_returns_short_retry_after() {
        let (addr, seen) = serve(Arc::new(|_, _| (429, ACCOUNT_429.into()))).await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({"accountRateLimitCooldownSecs": 20})),
            &[1, 2],
        );

        let error = provider.call_api("{}", None, None).await.err().unwrap();
        let rate_limit = error
            .downcast_ref::<UpstreamRateLimitError>()
            .expect("应返回类型化 429");
        assert_eq!(rate_limit.retry_after(), Some("20"));
        assert_eq!(*seen.lock(), vec![1, 2]);
        for entry in provider.token_manager.snapshot().entries {
            assert_eq!(entry.throttled_remaining_secs, None, "凭据 #{}", entry.id);
            assert!(entry.rate_limited_remaining_ms.is_some(), "凭据 #{}", entry.id);
        }
    }

    #[tokio::test]
    async fn suspicious_activity_429_keeps_risk_control_cooldown() {
        let (addr, _seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (429, SUSPICIOUS_429.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({
                "accountThrottleCooldownSecs": 1800,
                "accountRateLimitCooldownSecs": 20
            })),
            &[1, 2],
        );

        assert_eq!(provider.call_api("{}", None, None).await.unwrap().credential_id, 2);
        let snapshot = provider.token_manager.snapshot();
        let first = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        let remaining = first.throttled_remaining_secs.expect("风控应进入长冷却");
        assert!(remaining > 20, "风控冷却应取 accountThrottleCooldownSecs: {remaining}");
        assert_eq!(first.rate_limited_remaining_ms, None);
    }

    #[tokio::test]
    async fn capacity_429_retries_on_same_credential() {
        let (addr, seen) = serve(Arc::new(|cred, nth| {
            if cred == 1 && nth == 1 { (429, CAPACITY_429.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(addr, priority_config(serde_json::json!({})), &[1, 2]);

        let result = provider.call_api("{}", None, None).await.unwrap();
        assert_eq!(result.credential_id, 1, "容量类 429 应原号重试");
        assert_eq!(*seen.lock(), vec![1, 1]);
    }

    #[tokio::test]
    async fn ordinary_429_is_returned_when_model_api_retry_disabled() {
        let (addr, seen) = serve(Arc::new(|_, _| (429, CAPACITY_429.into()))).await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({"modelApi429RetryEnabled": false})),
            &[1, 2],
        );

        let error = provider.call_api("{}", None, None).await.err().unwrap();
        assert!(error.downcast_ref::<UpstreamRateLimitError>().is_some());
        assert_eq!(*seen.lock(), vec![1]);
    }

    #[tokio::test]
    async fn account_429_below_min_hits_retries_same_credential() {
        let (addr, seen) = serve(Arc::new(|cred, nth| {
            if cred == 1 && nth == 1 { (429, ACCOUNT_429.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({
                "accountThrottleMinHits": 2,
                "accountThrottleRetryDelayMs": 0
            })),
            &[1, 2],
        );

        let result = provider.call_api("{}", None, None).await.unwrap();
        assert_eq!(result.credential_id, 1);
        assert_eq!(*seen.lock(), vec![1, 1]);
    }

    #[tokio::test]
    async fn model_temporarily_unavailable_returns_typed_503_without_retry() {
        let (addr, seen) = serve(Arc::new(|_, _| {
            (500, r#"{"message":"busy","reason":"MODEL_TEMPORARILY_UNAVAILABLE"}"#.into())
        }))
        .await;
        let provider = provider(addr, priority_config(serde_json::json!({})), &[1, 2]);

        let error = provider.call_api("{}", None, None).await.err().unwrap();
        let unavailable = error
            .downcast_ref::<UpstreamModelUnavailableError>()
            .expect("应返回类型化的模型不可用错误");
        assert_eq!(unavailable.retry_after(), "5");
        assert_eq!(*seen.lock(), vec![1]);
    }

    #[tokio::test]
    async fn suspended_credential_is_disabled_and_request_fails_over() {
        let (addr, seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (403, SUSPENDED_403.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(addr, priority_config(serde_json::json!({})), &[1, 2]);

        let result = provider.call_api("{}", None, None).await.unwrap();
        assert_eq!(result.credential_id, 2);
        assert_eq!(*seen.lock(), vec![1, 2]);
        let snapshot = provider.token_manager.snapshot();
        let first = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        assert!(first.disabled);
        assert_eq!(first.disabled_reason.as_deref(), Some("Suspended"));
    }

    #[tokio::test]
    async fn suspended_detection_can_be_disabled() {
        let (addr, _seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (403, SUSPENDED_403.into()) } else { (200, "ok".into()) }
        }))
        .await;
        let provider = provider(
            addr,
            priority_config(serde_json::json!({"suspendedDetectionEnabled": false})),
            &[1, 2],
        );

        provider.call_api("{}", None, None).await.unwrap();
        let snapshot = provider.token_manager.snapshot();
        let first = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        assert_ne!(first.disabled_reason.as_deref(), Some("Suspended"));
    }

    #[tokio::test]
    async fn mcp_account_429_switches_credential() {
        let (addr, seen) = serve(Arc::new(|cred, _| {
            if cred == 1 { (429, ACCOUNT_429.into()) } else { (200, "{}".into()) }
        }))
        .await;
        let provider = provider(addr, priority_config(serde_json::json!({})), &[1, 2]);

        provider.call_mcp("{}", None).await.unwrap();
        assert_eq!(*seen.lock(), vec![1, 2]);
    }
}
