//! 图片 URL 解析
//!
//! Anthropic 协议的图片块支持 `{"type": "url", "url": "https://..."}`，而 Kiro 上游只接受
//! 内联的图片字节。这里在请求进入转换器之前，把 URL 图片下载下来并原地改写成
//! `{"type": "base64", "media_type": ..., "data": ...}`，之后的图片压缩、历史去重、
//! 缓存计量都按 base64 图片的既有流程走。
//!
//! 下载的是客户端给出的任意地址，因此默认做 SSRF 防护：
//! - 只允许 http / https
//! - 域名解析结果里的非公网地址一律丢弃（在 DNS 解析器里过滤，连接用的就是过滤后的地址，
//!   不存在「先校验、再解析」之间被 DNS rebinding 换掉的窗口）
//! - IP 字面量主机直接校验；重定向的每一跳重新校验
//! - 不走任何代理（走代理时域名由代理解析，上面的过滤会失效）
//! - 响应体大小、总耗时、重定向次数都有上限
//!
//! 全部由 `KIRO_RS_IMAGE_URL_*` 环境变量控制，进程内首次用到时读取一次。

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use futures::{StreamExt, stream};
use image::ImageFormat;
use reqwest::Url;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect::Policy;
use serde_json::{Value, json};

use super::types::Message;

/// 单张图片的默认大小上限（原始字节）
const DEFAULT_MAX_BYTES: usize = 10 * 1024 * 1024;
/// 单张图片的默认下载总超时
const DEFAULT_TIMEOUT_SECS: u64 = 15;
const CONNECT_TIMEOUT_SECS: u64 = 5;
const MAX_REDIRECTS: usize = 5;
/// 一次请求里最多允许的不同图片 URL 数
const MAX_URLS_PER_REQUEST: usize = 20;
/// 同时进行的下载数
const FETCH_CONCURRENCY: usize = 4;
/// 错误信息里展示的 URL 最大字符数
const URL_DISPLAY_MAX_CHARS: usize = 200;

/// 图片 URL 下载配置
#[derive(Debug, Clone, Copy)]
pub(crate) struct ImageUrlConfig {
    pub enabled: bool,
    pub max_bytes: usize,
    pub timeout_secs: u64,
    /// 允许访问内网 / 回环等非公网地址。默认关闭，仅适合网关与图片源同在可信内网的部署。
    pub allow_private: bool,
}

impl Default for ImageUrlConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_bytes: DEFAULT_MAX_BYTES,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            allow_private: false,
        }
    }
}

impl ImageUrlConfig {
    /// 从 `KIRO_RS_IMAGE_URL_*` 环境变量读取，未设置或无法解析时用默认值
    pub fn from_env() -> Self {
        let flag = |name: &str, default: bool| match std::env::var(name) {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => false,
                "1" | "true" | "yes" | "on" => true,
                _ => default,
            },
            Err(_) => default,
        };
        let defaults = Self::default();
        Self {
            enabled: flag("KIRO_RS_IMAGE_URL_FETCH", defaults.enabled),
            max_bytes: std::env::var("KIRO_RS_IMAGE_URL_MAX_BYTES")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(defaults.max_bytes),
            timeout_secs: std::env::var("KIRO_RS_IMAGE_URL_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(defaults.timeout_secs),
            allow_private: flag("KIRO_RS_IMAGE_URL_ALLOW_PRIVATE", defaults.allow_private),
        }
    }
}

/// 图片 URL 无法解析成图片数据。`Display` 的内容会原样返回给客户端（400）。
#[derive(Debug)]
pub(crate) struct ImageUrlError(String);

impl std::fmt::Display for ImageUrlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ImageUrlError {}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    !(ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        || o[0] == 0
        // 100.64.0.0/10 运营商级 NAT
        || (o[0] == 100 && (o[1] & 0xc0) == 64)
        // 192.0.0.0/24 IETF 协议分配
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        // 198.18.0.0/15 基准测试
        || (o[0] == 198 && (o[1] & 0xfe) == 18)
        // 240.0.0.0/4 保留
        || o[0] >= 240)
}

/// 是否为可以放心访问的公网地址。回环、私网、链路本地、保留段等一律视为非公网；
/// 内嵌 IPv4 的 IPv6 地址（IPv4-mapped、NAT64、6to4）按内嵌的 IPv4 判断。
fn is_public_ip(ip: IpAddr) -> bool {
    let v6 = match ip {
        IpAddr::V4(v4) => return is_public_v4(v4),
        IpAddr::V6(v6) => v6,
    };
    if let Some(v4) = v6.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    let seg = v6.segments();
    let embedded_v4 = |hi: u16, lo: u16| {
        Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8)
    };
    // 64:ff9b::/96 NAT64
    if seg[0] == 0x64 && seg[1] == 0xff9b && seg[2..6] == [0; 4] {
        return is_public_v4(embedded_v4(seg[6], seg[7]));
    }
    // 2002::/16 6to4
    if seg[0] == 0x2002 {
        return is_public_v4(embedded_v4(seg[1], seg[2]));
    }
    !(v6.is_multicast()
        // ::/96：未指定地址、回环 ::1、已废弃的 IPv4-compatible 地址
        || seg[..6] == [0; 6]
        // fc00::/7 唯一本地地址
        || (seg[0] & 0xfe00) == 0xfc00
        // fe80::/10 链路本地
        || (seg[0] & 0xffc0) == 0xfe80
        // 2001:db8::/32 文档示例
        || (seg[0] == 0x2001 && seg[1] == 0x0db8))
}

/// 校验一个将要访问的地址（初始 URL 和重定向的每一跳都要过）。
///
/// 域名主机在这里放行，解析出的地址由 [`PublicOnlyResolver`] 过滤；
/// IP 字面量不经过 DNS 解析器，必须在这里拦。
fn check_target(url: &Url, allow_private: bool) -> Result<(), ImageUrlError> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(ImageUrlError("仅支持 http / https 地址".to_string()));
    }
    let host = url
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| ImageUrlError("地址缺少主机名".to_string()))?;
    if allow_private {
        return Ok(());
    }
    // host_str 对 IPv6 字面量带方括号；IPv4 的各种写法（十进制、十六进制）已被归一化成点分形式
    let literal = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = literal.parse::<IpAddr>()
        && !is_public_ip(ip)
    {
        return Err(blocked_address_error());
    }
    Ok(())
}

fn blocked_address_error() -> ImageUrlError {
    ImageUrlError("目标不是公网地址，已拒绝访问".to_string())
}

/// 只返回公网地址的 DNS 解析器。reqwest 用它返回的地址建立连接，
/// 因此域名即使解析到内网（含 DNS rebinding）也连不上。
struct PublicOnlyResolver;

impl Resolve for PublicOnlyResolver {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            let resolved = tokio::net::lookup_host((name.as_str(), 0)).await?;
            let public: Vec<SocketAddr> = resolved.filter(|addr| is_public_ip(addr.ip())).collect();
            if public.is_empty() {
                return Err(blocked_address_error().into());
            }
            Ok(Box::new(public.into_iter()) as Addrs)
        })
    }
}

/// 构建下载图片用的 HTTP Client。
fn build_client(cfg: &ImageUrlConfig) -> reqwest::Result<reqwest::Client> {
    let allow_private = cfg.allow_private;
    let redirect_policy = Policy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECTS {
            return attempt.error(ImageUrlError("重定向次数过多".to_string()));
        }
        match check_target(attempt.url(), allow_private) {
            Ok(()) => attempt.follow(),
            Err(e) => attempt.error(e),
        }
    });
    let mut builder = reqwest::Client::builder()
        .use_rustls_tls()
        // 代理会代替本机做域名解析，绕过 PublicOnlyResolver，所以这里固定直连
        .no_proxy()
        .redirect(redirect_policy)
        .connect_timeout(Duration::from_secs(CONNECT_TIMEOUT_SECS))
        .timeout(Duration::from_secs(cfg.timeout_secs))
        .user_agent(concat!("kiro-rs/", env!("CARGO_PKG_VERSION")));
    if !allow_private {
        builder = builder.dns_resolver(Arc::new(PublicOnlyResolver));
    }
    builder.build()
}

/// 下载成功的图片
#[derive(Debug, Clone)]
struct FetchedImage {
    media_type: &'static str,
    data_base64: String,
}

/// 把 reqwest 错误翻译成可以返回给客户端的原因。
/// 重定向校验和 DNS 过滤产生的 [`ImageUrlError`] 藏在 source 链里，优先取它。
fn describe_fetch_error(err: &reqwest::Error) -> ImageUrlError {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = source {
        if let Some(own) = e.downcast_ref::<ImageUrlError>() {
            return ImageUrlError(own.0.clone());
        }
        source = e.source();
    }
    let reason = if err.is_timeout() {
        "下载超时"
    } else if err.is_connect() {
        "无法连接到图片服务器"
    } else if err.is_redirect() {
        "重定向失败"
    } else {
        "下载失败"
    };
    ImageUrlError(reason.to_string())
}

/// 按文件头识别图片格式。不信任响应的 Content-Type：对象存储经常返回
/// `application/octet-stream`，也可能和实际内容不一致。
fn sniff_media_type(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        ImageFormat::Png => Some("image/png"),
        ImageFormat::Jpeg => Some("image/jpeg"),
        ImageFormat::Gif => Some("image/gif"),
        ImageFormat::WebP => Some("image/webp"),
        _ => None,
    }
}

async fn fetch_image(
    client: &reqwest::Client,
    cfg: &ImageUrlConfig,
    raw_url: &str,
) -> Result<FetchedImage, ImageUrlError> {
    let url = Url::parse(raw_url).map_err(|_| ImageUrlError("地址无效".to_string()))?;
    check_target(&url, cfg.allow_private)?;

    let too_large = || ImageUrlError(format!("图片超过大小上限（{} 字节）", cfg.max_bytes));

    let mut resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| describe_fetch_error(&e))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(ImageUrlError(format!(
            "图片服务器返回 HTTP {}",
            status.as_u16()
        )));
    }
    if resp
        .content_length()
        .is_some_and(|len| len > cfg.max_bytes as u64)
    {
        return Err(too_large());
    }

    // 边读边检查上限：Content-Length 可能缺失或不实
    let mut bytes: Vec<u8> = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| describe_fetch_error(&e))? {
        if bytes.len() + chunk.len() > cfg.max_bytes {
            return Err(too_large());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Err(ImageUrlError("图片内容为空".to_string()));
    }

    let media_type = sniff_media_type(&bytes).ok_or_else(|| {
        ImageUrlError("内容不是支持的图片格式（PNG / JPEG / GIF / WebP）".to_string())
    })?;
    Ok(FetchedImage {
        media_type,
        data_base64: BASE64.encode(&bytes),
    })
}

/// 是否为 URL 形式的图片块：`{"type":"image","source":{"type":"url",...}}`
fn is_url_image(block: &Value) -> bool {
    block.get("type").and_then(Value::as_str) == Some("image")
        && block
            .get("source")
            .and_then(|s| s.get("type"))
            .and_then(Value::as_str)
            == Some("url")
}

/// URL 图片块里的地址；缺失或不是字符串时返回空串，后续按「地址无效」处理。
fn image_url_of(block: &Value) -> &str {
    block
        .get("source")
        .and_then(|s| s.get("url"))
        .and_then(Value::as_str)
        .unwrap_or("")
}

/// 依次访问一条消息里的所有 URL 图片块：顶层的，以及 tool_result.content 数组里的。
fn visit_url_images(content: &Value, visit: &mut impl FnMut(&Value)) {
    let Value::Array(blocks) = content else {
        return;
    };
    for block in blocks {
        if is_url_image(block) {
            visit(block);
        } else if block.get("type").and_then(Value::as_str) == Some("tool_result")
            && let Some(Value::Array(inner)) = block.get("content")
        {
            inner.iter().filter(|b| is_url_image(b)).for_each(&mut *visit);
        }
    }
}

/// [`visit_url_images`] 的可变版本。
fn visit_url_images_mut(content: &mut Value, visit: &mut impl FnMut(&mut Value)) {
    let Value::Array(blocks) = content else {
        return;
    };
    for block in blocks {
        if is_url_image(block) {
            visit(block);
        } else if block.get("type").and_then(Value::as_str) == Some("tool_result")
            && let Some(Value::Array(inner)) = block.get_mut("content")
        {
            inner
                .iter_mut()
                .filter(|b| is_url_image(b))
                .for_each(&mut *visit);
        }
    }
}

/// 截断过长的 URL，避免错误信息和占位文本被撑大。
fn display_url(url: &str) -> String {
    if url.chars().count() <= URL_DISPLAY_MAX_CHARS {
        return url.to_string();
    }
    let head: String = url.chars().take(URL_DISPLAY_MAX_CHARS).collect();
    format!("{head}...")
}

/// 日志里用的 URL：去掉 query 和 fragment（预签名 URL 的签名在 query 里）。
fn url_for_log(url: &str) -> String {
    let end = url.find(['?', '#']).unwrap_or(url.len());
    display_url(&url[..end])
}

/// 下载结果缓存的总大小上限（按 base64 字符数记账）
const CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// 缓存条目的有效期
const CACHE_TTL: Duration = Duration::from_secs(3600);

/// 按 URL 缓存下载结果。
///
/// 多轮对话每一轮都会带上完整历史，没有缓存的话历史里的每张 URL 图片每轮都要重新下载；
/// 而且同一个 URL 两次下载到的内容一旦不同，上游的提示词缓存前缀也会跟着失效。
#[derive(Default)]
struct FetchCache {
    entries: HashMap<String, (Instant, Arc<FetchedImage>)>,
    total_bytes: usize,
}

impl FetchCache {
    fn get(&mut self, url: &str) -> Option<Arc<FetchedImage>> {
        match self.entries.get(url) {
            Some((at, image)) if at.elapsed() < CACHE_TTL => Some(image.clone()),
            Some(_) => {
                self.remove(url);
                None
            }
            None => None,
        }
    }

    fn insert(&mut self, url: &str, image: Arc<FetchedImage>) {
        let size = image.data_base64.len();
        if size > CACHE_MAX_BYTES {
            return;
        }
        self.remove(url);
        // 超出预算时从最旧的条目开始淘汰
        while self.total_bytes + size > CACHE_MAX_BYTES {
            let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, (at, _))| *at)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            self.remove(&oldest);
        }
        self.total_bytes += size;
        self.entries.insert(url.to_string(), (Instant::now(), image));
    }

    fn remove(&mut self, url: &str) {
        if let Some((_, image)) = self.entries.remove(url) {
            self.total_bytes -= image.data_base64.len();
        }
    }
}

/// 一次请求里图片 URL 的处理结果，用于日志
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolveStats {
    /// 改写成 base64 的图片块数
    pub resolved: usize,
    /// 实际发起的下载数
    pub downloaded: usize,
    /// 历史消息里无法获取、已替换成占位文本的图片块数
    pub unavailable: usize,
}

/// 把 `messages` 里所有 URL 图片块原地改写成 base64 图片块。
///
/// 失败时的处理按图片所在位置区分：
/// - 本轮用户消息（最后一条 assistant 之后的消息）里的图片失败 → 返回错误，由调用方回 400。
///   静默丢图会让模型在看不到图的情况下照常回答，比直接报错更难排查。
/// - 历史消息里的图片失败 → 替换成占位文本。历史里的 URL（尤其是带有效期的预签名 URL）
///   迟早会失效，不能因此让整段对话再也发不出去。
pub(crate) async fn resolve_image_urls(
    messages: &mut [Message],
) -> Result<ResolveStats, ImageUrlError> {
    static CONFIG: OnceLock<ImageUrlConfig> = OnceLock::new();
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    static CACHE: OnceLock<parking_lot::Mutex<FetchCache>> = OnceLock::new();

    // 绝大多数请求不带 URL 图片：不初始化 Client，直接返回
    if !messages.iter().any(|m| has_url_image(&m.content)) {
        return Ok(ResolveStats::default());
    }
    let cfg = CONFIG.get_or_init(ImageUrlConfig::from_env);
    let client = CLIENT
        .get_or_init(|| build_client(cfg).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| {
            tracing::error!(error = %e, "构建图片下载 Client 失败");
            ImageUrlError("图片下载服务不可用".to_string())
        })?;
    let cache = CACHE.get_or_init(Default::default);
    resolve_with(messages, cfg, client, cache).await
}

fn has_url_image(content: &Value) -> bool {
    let mut found = false;
    visit_url_images(content, &mut |_| found = true);
    found
}

async fn resolve_with(
    messages: &mut [Message],
    cfg: &ImageUrlConfig,
    client: &reqwest::Client,
    cache: &parking_lot::Mutex<FetchCache>,
) -> Result<ResolveStats, ImageUrlError> {
    // 最后一条 assistant 之后的消息属于本轮输入
    let current_start = messages
        .iter()
        .rposition(|m| m.role == "assistant")
        .map_or(0, |idx| idx + 1);

    // 去重后的 URL 列表：本轮的在前，历史的由新到旧。下载名额不够时先保证靠前的。
    let mut urls: Vec<String> = Vec::new();
    {
        let mut collect = |block: &Value| {
            let url = image_url_of(block);
            if !urls.iter().any(|seen| seen == url) {
                urls.push(url.to_string());
            }
        };
        for msg in &messages[current_start..] {
            visit_url_images(&msg.content, &mut collect);
        }
        for msg in messages[..current_start].iter().rev() {
            visit_url_images(&msg.content, &mut collect);
        }
    }
    if urls.is_empty() {
        return Ok(ResolveStats::default());
    }

    let mut results: HashMap<String, Result<Arc<FetchedImage>, ImageUrlError>> = HashMap::new();
    let mut to_fetch: Vec<String> = Vec::new();
    for url in urls {
        if !cfg.enabled {
            let reason = "服务端未开启图片 URL 下载，请改用 base64 传图";
            results.insert(url, Err(ImageUrlError(reason.to_string())));
        } else if let Some(hit) = cache.lock().get(&url) {
            results.insert(url, Ok(hit));
        } else if to_fetch.len() < MAX_URLS_PER_REQUEST {
            to_fetch.push(url);
        } else {
            let reason = format!("单次请求最多下载 {MAX_URLS_PER_REQUEST} 个图片 URL");
            results.insert(url, Err(ImageUrlError(reason)));
        }
    }

    let downloaded = to_fetch.len();
    let started = Instant::now();
    let fetched: Vec<(String, Result<FetchedImage, ImageUrlError>)> = stream::iter(to_fetch)
        .map(|url| async move {
            let result = fetch_image(client, cfg, &url).await;
            (url, result)
        })
        .buffer_unordered(FETCH_CONCURRENCY)
        .collect()
        .await;
    for (url, result) in fetched {
        let result = result.map(Arc::new);
        match &result {
            Ok(image) => cache.lock().insert(&url, image.clone()),
            Err(e) => tracing::warn!(url = %url_for_log(&url), error = %e, "图片 URL 下载失败"),
        }
        results.insert(url, result);
    }

    let mut stats = ResolveStats {
        downloaded,
        ..Default::default()
    };
    let mut first_error: Option<ImageUrlError> = None;
    for (idx, msg) in messages.iter_mut().enumerate() {
        let is_current = idx >= current_start;
        visit_url_images_mut(&mut msg.content, &mut |block| {
            let url = image_url_of(block).to_string();
            match &results[&url] {
                Ok(image) => {
                    block["source"] = json!({
                        "type": "base64",
                        "media_type": image.media_type,
                        "data": image.data_base64,
                    });
                    stats.resolved += 1;
                }
                Err(e) if is_current => {
                    first_error.get_or_insert_with(|| {
                        ImageUrlError(format!("无法获取图片 {}：{}", display_url(&url), e))
                    });
                }
                Err(_) => {
                    let mut placeholder = json!({
                        "type": "text",
                        "text": format!("[image unavailable: {}]", display_url(&url)),
                    });
                    if let Some(cache_control) = block.get("cache_control") {
                        placeholder["cache_control"] = cache_control.clone();
                    }
                    *block = placeholder;
                    stats.unavailable += 1;
                }
            }
        });
    }
    if let Some(e) = first_error {
        return Err(e);
    }

    tracing::info!(
        resolved = stats.resolved,
        downloaded = stats.downloaded,
        unavailable = stats.unavailable,
        elapsed_ms = started.elapsed().as_millis() as u64,
        "图片 URL 已转换为内联图片"
    );
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        http::{StatusCode, header},
        response::Redirect,
        routing::get,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// 1x1 PNG
    const TINY_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    fn tiny_png() -> Vec<u8> {
        BASE64.decode(TINY_PNG_B64).unwrap()
    }

    /// 本地图片服务器，返回 (基础地址, /ok.png 的命中次数)
    async fn spawn_server() -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_for_route = hits.clone();
        let app = Router::new()
            .route(
                "/ok.png",
                get(move || {
                    let hits = hits_for_route.clone();
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        // 故意给错误的 Content-Type：格式应当按文件头识别
                        ([(header::CONTENT_TYPE, "application/octet-stream")], tiny_png())
                    }
                }),
            )
            .route("/redirect", get(|| async { Redirect::temporary("/ok.png") }))
            .route(
                "/to-metadata",
                get(|| async { Redirect::temporary("http://169.254.169.254/latest/meta-data") }),
            )
            .route("/missing", get(|| async { StatusCode::NOT_FOUND }))
            .route("/html", get(|| async { "<html>not an image</html>" }))
            .route("/big", get(|| async { vec![0u8; 4096] }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), hits)
    }

    /// 测试服务器在回环地址上，需要放开内网访问
    fn local_cfg() -> ImageUrlConfig {
        ImageUrlConfig {
            allow_private: true,
            timeout_secs: 5,
            ..Default::default()
        }
    }

    fn msg(role: &str, content: Value) -> Message {
        serde_json::from_value(json!({"role": role, "content": content})).unwrap()
    }

    fn url_image(url: &str) -> Value {
        json!({"type": "image", "source": {"type": "url", "url": url}})
    }

    async fn resolve(
        messages: &mut [Message],
        cfg: &ImageUrlConfig,
    ) -> Result<ResolveStats, ImageUrlError> {
        let client = build_client(cfg).unwrap();
        resolve_with(messages, cfg, &client, &Default::default()).await
    }

    #[test]
    fn public_ip_classification() {
        for blocked in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "fd12:3456::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "::127.0.0.1",
            "64:ff9b::7f00:1",
            "2002:7f00:1::1",
            "2001:db8::1",
        ] {
            let ip: IpAddr = blocked.parse().unwrap();
            assert!(!is_public_ip(ip), "{blocked} 应被判为非公网地址");
        }
        for allowed in [
            "8.8.8.8",
            "1.1.1.1",
            "100.63.255.255",
            "172.32.0.1",
            "2606:4700:4700::1111",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
        ] {
            let ip: IpAddr = allowed.parse().unwrap();
            assert!(is_public_ip(ip), "{allowed} 应被判为公网地址");
        }
    }

    #[test]
    fn check_target_rejects_unsafe_urls() {
        for url in [
            "file:///etc/passwd",
            "ftp://example.com/a.png",
            "data:image/png;base64,AAAA",
            "http://127.0.0.1/a.png",
            "http://localhost.:80/",
            "http://[::1]/a.png",
            "http://[::ffff:10.0.0.1]/a.png",
            "http://169.254.169.254/latest/meta-data",
            // IPv4 的十进制 / 十六进制写法会被 URL 解析归一化，同样要拦住
            "http://2130706433/",
            "http://0x7f.0.0.1/",
        ] {
            let parsed = Url::parse(url).unwrap();
            let blocked = check_target(&parsed, false).is_err();
            // localhost 是域名，放行到 DNS 解析器那一层去拦
            assert_eq!(blocked, !url.contains("localhost"), "{url}");
        }
        let public = Url::parse("https://example.com/a.png").unwrap();
        assert!(check_target(&public, false).is_ok());
        let loopback = Url::parse("http://127.0.0.1/a.png").unwrap();
        assert!(check_target(&loopback, true).is_ok());
    }

    #[tokio::test]
    async fn resolver_drops_private_addresses() {
        let name: Name = "localhost".parse().unwrap();
        let err = PublicOnlyResolver.resolve(name).await.err().unwrap();
        assert!(err.to_string().contains("公网"), "{err}");
    }

    #[tokio::test]
    async fn loopback_is_rejected_by_default() {
        let (base, hits) = spawn_server().await;
        let mut messages = vec![msg("user", json!([url_image(&format!("{base}/ok.png"))]))];
        let err = resolve(&mut messages, &ImageUrlConfig::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("公网"), "{err}");
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn domain_resolving_to_loopback_is_rejected() {
        let (base, hits) = spawn_server().await;
        let url = base.replace("127.0.0.1", "localhost") + "/ok.png";
        let mut messages = vec![msg("user", json!([url_image(&url)]))];
        let err = resolve(&mut messages, &ImageUrlConfig::default())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("公网"), "{err}");
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn rewrites_url_image_to_base64() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg(
            "user",
            json!([
                {"type": "image", "source": {"type": "url", "url": format!("{base}/ok.png")},
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "描述一下这个图片"}
            ]),
        )];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(
            stats,
            ResolveStats {
                resolved: 1,
                downloaded: 1,
                unavailable: 0
            }
        );
        let block = &messages[0].content[0];
        assert_eq!(
            block["source"],
            json!({"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64})
        );
        // 图片块上的其他字段保持不动
        assert_eq!(block["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(messages[0].content[1]["text"], "描述一下这个图片");
    }

    #[tokio::test]
    async fn rewrites_image_inside_tool_result() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg(
            "user",
            json!([{
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [
                    {"type": "text", "text": "screenshot"},
                    url_image(&format!("{base}/ok.png"))
                ]
            }]),
        )];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.resolved, 1);
        let source = &messages[0].content[0]["content"][1]["source"];
        assert_eq!(source["type"], "base64");
        assert_eq!(source["data"], TINY_PNG_B64);
    }

    #[tokio::test]
    async fn same_url_is_downloaded_once_and_cached() {
        let (base, hits) = spawn_server().await;
        let url = format!("{base}/ok.png");
        let cfg = local_cfg();
        let client = build_client(&cfg).unwrap();
        let cache = Default::default();

        let mut messages = vec![
            msg("user", json!([url_image(&url)])),
            msg("assistant", json!("ok")),
            msg("user", json!([url_image(&url), url_image(&url)])),
        ];
        let stats = resolve_with(&mut messages, &cfg, &client, &cache)
            .await
            .unwrap();
        assert_eq!(stats.resolved, 3);
        assert_eq!(stats.downloaded, 1);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        // 下一轮请求带着同一个 URL：走缓存，不再下载
        let mut next_turn = vec![msg("user", json!([url_image(&url)]))];
        let stats = resolve_with(&mut next_turn, &cfg, &client, &cache)
            .await
            .unwrap();
        assert_eq!(stats.resolved, 1);
        assert_eq!(stats.downloaded, 0);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn follows_redirect_to_allowed_target() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg("user", json!([url_image(&format!("{base}/redirect"))]))];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.resolved, 1);
    }

    #[tokio::test]
    async fn redirect_to_private_address_is_rejected() {
        let (base, _) = spawn_server().await;
        let cfg = ImageUrlConfig::default();
        // 起点是回环地址，直接走 fetch_image 之下的 Client 才能测到重定向这一跳的校验
        let client = build_client(&cfg).unwrap();
        let err = client
            .get(format!("{base}/to-metadata"))
            .send()
            .await
            .unwrap_err();
        let err = describe_fetch_error(&err);
        assert!(err.to_string().contains("公网"), "{err}");
    }

    #[tokio::test]
    async fn current_turn_failures_are_reported() {
        let (base, _) = spawn_server().await;
        let cases = [
            (format!("{base}/missing"), "HTTP 404"),
            (format!("{base}/html"), "不是支持的图片格式"),
            ("not a url".to_string(), "地址无效"),
            ("file:///etc/passwd".to_string(), "仅支持 http / https"),
        ];
        for (url, expected) in cases {
            let mut messages = vec![msg("user", json!([url_image(&url)]))];
            let err = resolve(&mut messages, &local_cfg()).await.unwrap_err();
            assert!(err.to_string().contains(expected), "{url}: {err}");
        }

        // source 里没有 url 字段
        let mut messages = vec![msg(
            "user",
            json!([{"type": "image", "source": {"type": "url"}}]),
        )];
        let err = resolve(&mut messages, &local_cfg()).await.unwrap_err();
        assert!(err.to_string().contains("地址无效"), "{err}");
    }

    #[tokio::test]
    async fn oversized_image_is_rejected() {
        let (base, _) = spawn_server().await;
        let cfg = ImageUrlConfig {
            max_bytes: 1024,
            ..local_cfg()
        };
        let mut messages = vec![msg("user", json!([url_image(&format!("{base}/big"))]))];
        let err = resolve(&mut messages, &cfg).await.unwrap_err();
        assert!(err.to_string().contains("大小上限"), "{err}");
    }

    #[tokio::test]
    async fn history_failure_becomes_placeholder() {
        let (base, _) = spawn_server().await;
        let dead = format!("{base}/missing");
        let mut messages = vec![
            msg(
                "user",
                json!([
                    {"type": "image", "source": {"type": "url", "url": dead},
                     "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "看这张图"}
                ]),
            ),
            msg("assistant", json!("好的")),
            msg("user", json!([url_image(&format!("{base}/ok.png"))])),
        ];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.resolved, 1);
        assert_eq!(stats.unavailable, 1);
        assert_eq!(
            messages[0].content[0],
            json!({
                "type": "text",
                "text": format!("[image unavailable: {dead}]"),
                "cache_control": {"type": "ephemeral"}
            })
        );
        assert_eq!(messages[2].content[0]["source"]["type"], "base64");
    }

    #[tokio::test]
    async fn disabled_fetch_rejects_current_turn() {
        let (base, hits) = spawn_server().await;
        let cfg = ImageUrlConfig {
            enabled: false,
            ..local_cfg()
        };
        let mut messages = vec![msg("user", json!([url_image(&format!("{base}/ok.png"))]))];
        let err = resolve(&mut messages, &cfg).await.unwrap_err();
        assert!(err.to_string().contains("未开启"), "{err}");
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn messages_without_url_images_are_untouched() {
        let original = json!([
            {"type": "text", "text": "hi"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_PNG_B64}}
        ]);
        let mut messages = vec![
            msg("user", original.clone()),
            msg("assistant", json!("plain string content")),
        ];
        let stats = resolve_image_urls(&mut messages).await.unwrap();
        assert_eq!(stats, ResolveStats::default());
        assert_eq!(messages[0].content, original);
    }

    #[test]
    fn log_url_drops_query() {
        assert_eq!(
            url_for_log("https://bucket.example.com/a.png?X-Amz-Signature=secret#frag"),
            "https://bucket.example.com/a.png"
        );
    }
}
