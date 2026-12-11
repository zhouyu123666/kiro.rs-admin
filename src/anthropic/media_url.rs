//! 图片 / PDF 文档来源解析
//!
//! Anthropic 协议的图片块支持 `{"type": "url", "url": "https://..."}`，而 Kiro 上游只接受
//! 内联的图片字节。这里在请求进入转换器之前，把 URL 图片下载下来并原地改写成
//! `{"type": "base64", "media_type": ..., "data": ...}`，之后的图片压缩、历史去重、
//! 缓存计量都按 base64 图片的既有流程走。
//!
//! 文档块（`{"type": "document", "source": {...}}`）同样在这里处理。Kiro 上游没有文档
//! 输入通道，所以 PDF 改写成文本块（有文字层的页提取文字）加图片块（没有文字层的
//! 扫描页渲染成图片）：
//! - `{"type": "url", "url": "https://..."}`：下载后提取文字
//! - `{"type": "base64", "media_type": "application/pdf", "data": ...}`：直接提取文字
//! - `{"type": "text", "media_type": "text/plain", "data": ...}`：原样作为文本
//!
//! 下载的是客户端给出的任意地址，因此默认做 SSRF 防护：
//! - 只允许 http / https
//! - 域名解析结果里的非公网地址一律丢弃（在 DNS 解析器里过滤，连接用的就是过滤后的地址，
//!   不存在「先校验、再解析」之间被 DNS rebinding 换掉的窗口）
//! - IP 字面量主机直接校验；重定向的每一跳重新校验
//! - 不走任何代理（走代理时域名由代理解析，上面的过滤会失效）
//! - 响应体大小、总耗时、重定向次数都有上限
//!
//! 由 `KIRO_RS_IMAGE_URL_*` 环境变量控制（图片和文档共用；文档的大小上限、下载超时、
//! 扫描页数上限单独由 `KIRO_RS_DOCUMENT_*` 控制），进程内首次用到时读取一次。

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
use sha2::{Digest, Sha256};

use super::types::Message;

/// 单张图片的默认大小上限（原始字节）
const DEFAULT_MAX_BYTES: usize = 10 * 1024 * 1024;
/// 单个 URL 文档的默认大小上限（原始字节）
const DEFAULT_DOCUMENT_MAX_BYTES: usize = 32 * 1024 * 1024;
/// 单张图片的默认下载总超时
const DEFAULT_TIMEOUT_SECS: u64 = 15;
/// 单个 URL 文档的默认下载总超时
const DEFAULT_DOCUMENT_TIMEOUT_SECS: u64 = 30;
/// 一个 PDF 里最多转成图片的扫描页数
const DEFAULT_DOCUMENT_MAX_IMAGE_PAGES: usize = 10;
const CONNECT_TIMEOUT_SECS: u64 = 5;
const MAX_REDIRECTS: usize = 5;
/// 一次请求里最多允许的不同 URL 数（图片和文档合计）
const MAX_URLS_PER_REQUEST: usize = 20;
/// 同时进行的下载数
const FETCH_CONCURRENCY: usize = 4;
/// 错误信息里展示的 URL 最大字符数
const URL_DISPLAY_MAX_CHARS: usize = 200;

/// 图片 URL 下载配置
#[derive(Debug, Clone, Copy)]
pub(crate) struct MediaFetchConfig {
    pub enabled: bool,
    pub max_bytes: usize,
    /// URL 文档（PDF）的大小上限
    pub document_max_bytes: usize,
    /// 单张图片的下载总超时
    pub timeout_secs: u64,
    /// 单个 URL 文档的下载总超时
    pub document_timeout_secs: u64,
    /// 一个 PDF 里最多转成图片的页数；0 表示不转图片
    pub document_max_image_pages: usize,
    /// 所有页都附整页图片（保留版式），而不只是扫描页和带图表的页
    pub document_all_page_images: bool,
    /// 允许访问内网 / 回环等非公网地址。默认关闭，仅适合网关与图片源同在可信内网的部署。
    pub allow_private: bool,
}

impl Default for MediaFetchConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_bytes: DEFAULT_MAX_BYTES,
            document_max_bytes: DEFAULT_DOCUMENT_MAX_BYTES,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            document_timeout_secs: DEFAULT_DOCUMENT_TIMEOUT_SECS,
            document_max_image_pages: DEFAULT_DOCUMENT_MAX_IMAGE_PAGES,
            document_all_page_images: false,
            allow_private: false,
        }
    }
}

impl MediaFetchConfig {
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
            document_max_bytes: std::env::var("KIRO_RS_DOCUMENT_URL_MAX_BYTES")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(defaults.document_max_bytes),
            timeout_secs: std::env::var("KIRO_RS_IMAGE_URL_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(defaults.timeout_secs),
            document_timeout_secs: std::env::var("KIRO_RS_DOCUMENT_URL_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(defaults.document_timeout_secs),
            document_max_image_pages: std::env::var("KIRO_RS_DOCUMENT_MAX_IMAGE_PAGES")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(defaults.document_max_image_pages),
            document_all_page_images: flag(
                "KIRO_RS_DOCUMENT_ALL_PAGE_IMAGES",
                defaults.document_all_page_images,
            ),
            allow_private: flag("KIRO_RS_IMAGE_URL_ALLOW_PRIVATE", defaults.allow_private),
        }
    }
}

/// 图片 / 文档来源无法解析成可用内容。`Display` 的内容会原样返回给客户端（400）。
#[derive(Debug, Clone)]
pub(crate) struct MediaError(String);

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MediaError {}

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
fn check_target(url: &Url, allow_private: bool) -> Result<(), MediaError> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(MediaError("仅支持 http / https 地址".to_string()));
    }
    let host = url
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| MediaError("地址缺少主机名".to_string()))?;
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

fn blocked_address_error() -> MediaError {
    MediaError("目标不是公网地址，已拒绝访问".to_string())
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
fn build_client(cfg: &MediaFetchConfig) -> reqwest::Result<reqwest::Client> {
    let allow_private = cfg.allow_private;
    let redirect_policy = Policy::custom(move |attempt| {
        if attempt.previous().len() >= MAX_REDIRECTS {
            return attempt.error(MediaError("重定向次数过多".to_string()));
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

/// 媒体块的种类
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum MediaKind {
    Image,
    Document,
}

impl MediaKind {
    /// 错误信息里的中文称呼
    fn label(self) -> &'static str {
        match self {
            Self::Image => "图片",
            Self::Document => "文档",
        }
    }

    /// 占位文本里的英文称呼
    fn tag(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Document => "document",
        }
    }

    fn max_bytes(self, cfg: &MediaFetchConfig) -> usize {
        match self {
            Self::Image => cfg.max_bytes,
            Self::Document => cfg.document_max_bytes,
        }
    }

    fn timeout_secs(self, cfg: &MediaFetchConfig) -> u64 {
        match self {
            Self::Image => cfg.timeout_secs,
            Self::Document => cfg.document_timeout_secs,
        }
    }
}

/// 解析完成的媒体内容
#[derive(Debug)]
enum Fetched {
    Image {
        media_type: &'static str,
        data_base64: String,
    },
    /// PDF 里提取出的文字，以及扫描页渲染出的 JPEG（base64）
    Document {
        text: String,
        page_images: Vec<String>,
    },
}

impl Fetched {
    /// 缓存记账用的大小
    fn size(&self) -> usize {
        match self {
            Self::Image { data_base64, .. } => data_base64.len(),
            Self::Document { text, page_images } => {
                text.len() + page_images.iter().map(String::len).sum::<usize>()
            }
        }
    }
}

/// 把 reqwest 错误翻译成可以返回给客户端的原因。
/// 重定向校验和 DNS 过滤产生的 [`MediaError`] 藏在 source 链里，优先取它。
fn describe_fetch_error(err: &reqwest::Error) -> MediaError {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = source {
        if let Some(own) = e.downcast_ref::<MediaError>() {
            return MediaError(own.0.clone());
        }
        source = e.source();
    }
    let reason = if err.is_timeout() {
        "下载超时"
    } else if err.is_connect() {
        "无法连接到目标服务器"
    } else if err.is_redirect() {
        "重定向失败"
    } else {
        "下载失败"
    };
    MediaError(reason.to_string())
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

/// 下载一个 URL 的全部内容，大小不超过该种类的上限。
async fn download(
    client: &reqwest::Client,
    cfg: &MediaFetchConfig,
    raw_url: &str,
    kind: MediaKind,
) -> Result<Vec<u8>, MediaError> {
    let url = Url::parse(raw_url).map_err(|_| MediaError("地址无效".to_string()))?;
    check_target(&url, cfg.allow_private)?;

    let label = kind.label();
    let max_bytes = kind.max_bytes(cfg);
    let too_large = || MediaError(format!("{label}超过大小上限（{max_bytes} 字节）"));

    let mut resp = client
        .get(url)
        // 覆盖 Client 上的默认超时：文档比图片大，超时单独配置
        .timeout(Duration::from_secs(kind.timeout_secs(cfg)))
        .send()
        .await
        .map_err(|e| describe_fetch_error(&e))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(MediaError(format!(
            "目标服务器返回 HTTP {}",
            status.as_u16()
        )));
    }
    if resp
        .content_length()
        .is_some_and(|len| len > max_bytes as u64)
    {
        return Err(too_large());
    }

    // 边读边检查上限：Content-Length 可能缺失或不实
    let mut bytes: Vec<u8> = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| describe_fetch_error(&e))? {
        if bytes.len() + chunk.len() > max_bytes {
            return Err(too_large());
        }
        bytes.extend_from_slice(&chunk);
    }
    if bytes.is_empty() {
        return Err(MediaError(format!("{label}内容为空")));
    }
    Ok(bytes)
}

/// 下载 URL 并转换成可以内联进请求的内容。
async fn fetch_url(
    client: &reqwest::Client,
    cfg: &MediaFetchConfig,
    raw_url: &str,
    kind: MediaKind,
) -> Result<Fetched, MediaError> {
    let bytes = download(client, cfg, raw_url, kind).await?;
    match kind {
        MediaKind::Image => {
            let media_type = sniff_media_type(&bytes).ok_or_else(|| {
                MediaError("内容不是支持的图片格式（PNG / JPEG / GIF / WebP）".to_string())
            })?;
            Ok(Fetched::Image {
                media_type,
                data_base64: BASE64.encode(&bytes),
            })
        }
        MediaKind::Document => parse_pdf(bytes, cfg).await,
    }
}

/// PDF 解析（文字提取 + 扫描页渲染）的时间预算。解析在阻塞线程池里跑：到时间后不再渲染
/// 剩下的扫描页，已经得到的内容照常返回。
const PDF_PARSE_BUDGET_SECS: u64 = 30;
/// 等待解析线程的上限，比时间预算多留一点余量给正在处理的那一页
const PDF_PARSE_TIMEOUT_SECS: u64 = PDF_PARSE_BUDGET_SECS + 15;
/// 扫描页渲染成图片时的长边像素，与图片压缩的默认长边上限一致
const PAGE_IMAGE_LONG_SIDE: f32 = 1568.0;
const PAGE_IMAGE_JPEG_QUALITY: u8 = 80;

/// PDF 解析出的内容
#[derive(Debug, Default, PartialEq, Eq)]
struct PdfContent {
    /// 各页文字，按页拼接；扫描页的位置是一行说明，带图表的文字页末尾多一行说明
    text: String,
    /// 扫描页和带图表的文字页渲染出的 JPEG（base64），按页码顺序
    page_images: Vec<String>,
}

/// 文件头附近是否有 `%PDF-` 标记（规范允许标记前有少量杂字节）
fn is_pdf(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(1024)]
        .windows(5)
        .any(|window| window == b"%PDF-")
}

/// 把 RGBA 位图编码成 JPEG 并转 base64。整页只有一种颜色（空白页）时返回 `None`。
fn encode_page_jpeg(width: u32, height: u32, rgba: &[u8]) -> Option<String> {
    let first = rgba.get(..3)?;
    if rgba.chunks_exact(4).all(|pixel| &pixel[..3] == first) {
        return None;
    }
    let rgb: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
        .collect();
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, PAGE_IMAGE_JPEG_QUALITY)
        .encode(&rgb, width, height, image::ExtendedColorType::Rgb8)
        .ok()?;
    Some(BASE64.encode(jpeg))
}

/// 页面渲染结果
enum PageRender {
    Image(String),
    Blank,
    Failed,
}

/// 把 PDF 的页面渲染成图片。渲染库加载失败时所有页都算渲染失败。
struct PageRenderer {
    pdf: Option<hayro::hayro_syntax::Pdf>,
}

impl PageRenderer {
    fn new(bytes: &Arc<Vec<u8>>) -> Self {
        use std::panic::catch_unwind;
        let data = bytes.clone();
        let pdf = catch_unwind(move || hayro::hayro_syntax::Pdf::new(data).ok())
            .ok()
            .flatten();
        Self { pdf }
    }

    /// 渲染第 `index` 页（从 0 开始）。
    fn render(&self, index: usize) -> PageRender {
        use hayro::vello_cpu::color::palette::css::WHITE;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let Some(pdf) = &self.pdf else {
            return PageRender::Failed;
        };
        let rendered = catch_unwind(AssertUnwindSafe(|| {
            let page = pdf.pages().get(index)?;
            let (width, height) = page.render_dimensions();
            let scale = (PAGE_IMAGE_LONG_SIDE / width.max(height)).clamp(0.05, 4.0);
            // 缓存里是 RefCell，渲染中途 panic 会留下不一致的状态，所以每页单独建
            let pixmap = hayro::render(
                page,
                &hayro::RenderCache::new(),
                &hayro::hayro_interpret::InterpreterSettings::default(),
                &hayro::RenderSettings::default(),
                &hayro::PixmapSettings {
                    x_scale: scale,
                    y_scale: scale,
                    bg_color: WHITE,
                },
            );
            // 背景是不透明的白色，预乘 alpha 与普通 RGBA 等价
            Some(encode_page_jpeg(
                pixmap.width() as u32,
                pixmap.height() as u32,
                pixmap.data_as_u8_slice(),
            ))
        }));
        match rendered {
            Ok(Some(Some(image))) => PageRender::Image(image),
            Ok(Some(None)) => PageRender::Blank,
            Ok(None) | Err(_) => PageRender::Failed,
        }
    }

    /// 第 `index` 页（从 0 开始）是否带图片或矢量图表。只解释绘制指令、不出图，
    /// 比渲染快一到两个数量级；判断不了时按「不带」处理。
    fn has_figures(&self, index: usize) -> bool {
        use hayro::hayro_interpret::util::TransformExt;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let Some(pdf) = &self.pdf else {
            return false;
        };
        catch_unwind(AssertUnwindSafe(|| {
            let Some(page) = pdf.pages().get(index) else {
                return false;
            };
            let (width, height) = page.render_dimensions();
            let bounds = hayro::kurbo::Rect::new(0.0, 0.0, width as f64, height as f64);
            let cache = hayro::hayro_interpret::InterpreterCache::new();
            let mut context = hayro::hayro_interpret::Context::new(
                page.initial_transform(true).to_kurbo(),
                bounds,
                &cache,
                page.xref(),
                hayro::hayro_interpret::InterpreterSettings::default(),
            );
            let mut probe = FigureProbe {
                bounds,
                image_area: 0.0,
                paths: 0,
                large_paths: 0,
            };
            hayro::hayro_interpret::interpret_page(page, &mut context, &mut probe);
            probe.has_figures()
        }))
        .unwrap_or(false)
    }
}

/// 图片合计占页面面积达到这个比例，就认为该页带图
const FIGURE_IMAGE_AREA_RATIO: f64 = 0.03;
/// 矢量图表的判定：路径总数和「大路径」数都达到下限。表格线又细又少、背景框只有一两个，
/// 都达不到。
const FIGURE_MIN_PATHS: usize = 30;
const FIGURE_MIN_LARGE_PATHS: usize = 5;
/// 宽和高都超过这个值（单位：点）的路径算「大路径」
const FIGURE_LARGE_PATH_SIDE: f64 = 20.0;

/// 只统计绘制指令、不出图的设备，用来判断页面是否带图片 / 图表
struct FigureProbe {
    bounds: hayro::kurbo::Rect,
    /// 各图片落在页面内的面积之和
    image_area: f64,
    paths: usize,
    large_paths: usize,
}

impl FigureProbe {
    fn has_figures(&self) -> bool {
        let page_area = self.bounds.area();
        (page_area > 0.0 && self.image_area / page_area >= FIGURE_IMAGE_AREA_RATIO)
            || (self.paths >= FIGURE_MIN_PATHS && self.large_paths >= FIGURE_MIN_LARGE_PATHS)
    }
}

impl<'a> hayro::hayro_interpret::Device<'a> for FigureProbe {
    fn draw_path(
        &mut self,
        path: &hayro::kurbo::BezPath,
        props: hayro::hayro_interpret::DrawProps<'a>,
        _: &hayro::hayro_interpret::DrawMode,
    ) {
        use hayro::kurbo::Shape;
        let bbox = props
            .transform
            .transform_rect_bbox(path.bounding_box())
            .intersect(self.bounds);
        self.paths += 1;
        if bbox.width() > FIGURE_LARGE_PATH_SIDE && bbox.height() > FIGURE_LARGE_PATH_SIDE {
            self.large_paths += 1;
        }
    }

    fn draw_image(
        &mut self,
        image: hayro::hayro_interpret::Image<'a, '_>,
        props: hayro::hayro_interpret::ImageDrawProps<'a>,
    ) {
        // 图片的变换矩阵把「像素尺寸的矩形」映射到页面上
        let source =
            hayro::kurbo::Rect::new(0.0, 0.0, image.width() as f64, image.height() as f64);
        let bbox = props
            .transform
            .transform_rect_bbox(source)
            .intersect(self.bounds);
        self.image_area += bbox.area();
    }

    fn draw_glyph_run(
        &mut self,
        _: &hayro::hayro_interpret::font::GlyphRun<'_, 'a>,
        _: hayro::hayro_interpret::DrawProps<'a>,
        _: &hayro::hayro_interpret::DrawMode,
    ) {
    }
    fn push_clip_path(&mut self, _: &hayro::hayro_interpret::ClipPath) {}
    fn push_transparency_group(
        &mut self,
        _: f32,
        _: Option<hayro::hayro_interpret::SoftMask<'a>>,
        _: hayro::hayro_interpret::BlendMode,
        _: bool,
        _: bool,
    ) {
    }
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}
}

/// 解析过程中的一页
struct PdfPage {
    number: u32,
    /// 提取到的文字（已去掉首尾空白）；没有文字或提取失败时为 `None`
    text: Option<String>,
    extract_ok: bool,
    /// 整页渲染出的 JPEG（base64）
    image: Option<String>,
    /// 有文字层、同时带图片 / 图表
    has_figures: bool,
}

/// 解析 PDF：有文字层的页提取文字；没有文字层的页（扫描件）渲染成图片；有文字层但带
/// 图片 / 图表的页，文字之外再附一张整页图片。
///
/// `pdf-extract` 遇到不认识的字体 / 编码会直接 panic，所以逐页 `catch_unwind`；
/// 文字提取失败的页同样按扫描页处理。最多渲染 `max_image_pages` 页（扫描页优先），超过
/// `deadline` 后也不再渲染，被省略的页在文字末尾注明。`all_pages` 为真时，剩下的额度
/// 再按页码顺序分给普通文字页，让模型看到版式。
fn parse_pdf_blocking(
    bytes: Vec<u8>,
    max_image_pages: usize,
    all_pages: bool,
    deadline: Instant,
) -> Result<PdfContent, MediaError> {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    if !is_pdf(&bytes) {
        return Err(MediaError("内容不是 PDF 文件".to_string()));
    }
    let bytes = Arc::new(bytes);
    let parse_failed = || MediaError("PDF 解析失败".to_string());
    let mut doc = catch_unwind(|| pdf_extract::Document::load_mem(&bytes))
        .map_err(|_| parse_failed())?
        .map_err(|_| parse_failed())?;
    if doc.is_encrypted() {
        // 只有所有者密码的 PDF 用空密码就能解开；需要打开密码的无法读取
        let decrypted = catch_unwind(AssertUnwindSafe(|| doc.decrypt("").is_ok()));
        if !matches!(decrypted, Ok(true)) {
            return Err(MediaError("PDF 已加密，无法读取".to_string()));
        }
    }

    let page_numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
    let total = page_numbers.len();

    // 第一遍：逐页提取文字
    let mut pages: Vec<PdfPage> = page_numbers
        .into_iter()
        .map(|number| {
            let extracted = catch_unwind(AssertUnwindSafe(|| {
                let mut text = String::new();
                let result = {
                    let mut output = pdf_extract::PlainTextOutput::new(&mut text);
                    pdf_extract::output_doc_page(&doc, &mut output, number)
                };
                result.map(|_| text)
            }));
            let (text, extract_ok) = match extracted {
                Ok(Ok(text)) => {
                    let text = text.trim();
                    ((!text.is_empty()).then(|| text.to_string()), true)
                }
                _ => (None, false),
            };
            PdfPage {
                number,
                text,
                extract_ok,
                image: None,
                has_figures: false,
            }
        })
        .collect();

    let mut renderer: Option<PageRenderer> = None;
    let mut attached = 0usize;
    // 渲染失败的页数；因为页数上限或超时而没有附图的扫描页数、带图表的文字页数
    let (mut failed, mut omitted, mut figures_omitted) = (0usize, 0usize, 0usize);

    // 第二遍：没有文字层（或提取失败）的页渲染成图片。这些页不渲染就什么都没有，
    // 所以先于带图表的文字页占用页数额度。
    for (index, page) in pages.iter_mut().enumerate() {
        if page.text.is_some() {
            continue;
        }
        if attached >= max_image_pages || Instant::now() >= deadline {
            omitted += 1;
            continue;
        }
        let renderer = renderer.get_or_insert_with(|| PageRenderer::new(&bytes));
        match renderer.render(index) {
            PageRender::Image(image) => {
                page.image = Some(image);
                attached += 1;
            }
            // 文字提取成功但没有内容、渲染出来也是空白：确实是空白页
            PageRender::Blank if page.extract_ok => {}
            PageRender::Blank | PageRender::Failed => failed += 1,
        }
    }

    // 第三遍：有文字层的页如果带图片 / 图表，用剩下的额度把整页也渲染成图片
    if max_image_pages > 0 {
        for (index, page) in pages.iter_mut().enumerate() {
            if page.text.is_none() {
                continue;
            }
            if Instant::now() >= deadline {
                break;
            }
            let renderer = renderer.get_or_insert_with(|| PageRenderer::new(&bytes));
            if !renderer.has_figures(index) {
                continue;
            }
            page.has_figures = true;
            if attached >= max_image_pages {
                figures_omitted += 1;
                continue;
            }
            if let PageRender::Image(image) = renderer.render(index) {
                page.image = Some(image);
                attached += 1;
            }
        }
    }

    // 第四遍（可选）：其余文字页也附整页图片，保留版式
    let mut layout_omitted = 0usize;
    if all_pages && max_image_pages > 0 {
        for (index, page) in pages.iter_mut().enumerate() {
            if page.text.is_none() || page.image.is_some() || page.has_figures {
                continue;
            }
            if attached >= max_image_pages || Instant::now() >= deadline {
                layout_omitted += 1;
                continue;
            }
            let renderer = renderer.get_or_insert_with(|| PageRenderer::new(&bytes));
            if let PageRender::Image(image) = renderer.render(index) {
                page.image = Some(image);
                attached += 1;
            }
        }
    }

    // 按页码顺序拼接文字，图片按出现顺序编号
    let mut content = PdfContent::default();
    let mut has_text = false;
    for page in pages {
        let body = match (page.text, page.image) {
            (Some(text), None) => {
                has_text = true;
                text
            }
            (Some(text), Some(image)) => {
                has_text = true;
                content.page_images.push(image);
                let prefix = if page.has_figures {
                    "this page contains figures: "
                } else {
                    ""
                };
                format!(
                    "{text}\n[{prefix}the full page is attached as image {} after this document]",
                    content.page_images.len()
                )
            }
            (None, Some(image)) => {
                content.page_images.push(image);
                format!(
                    "[scanned page: attached as image {} after this document]",
                    content.page_images.len()
                )
            }
            (None, None) => continue,
        };
        if !content.text.is_empty() {
            content.text.push_str("\n\n");
        }
        if total > 1 {
            content.text.push_str(&format!("[page {}]\n", page.number));
        }
        content.text.push_str(&body);
    }

    if !has_text && content.page_images.is_empty() {
        return Err(MediaError(
            if omitted > 0 && max_image_pages == 0 {
                "PDF 中没有可提取的文字（可能是扫描件），服务端未开启扫描页转图片"
            } else if omitted > 0 {
                "PDF 解析超时"
            } else if failed > 0 {
                "PDF 文字提取和页面渲染均失败"
            } else {
                "PDF 中没有任何内容"
            }
            .to_string(),
        ));
    }
    if failed > 0 {
        content.text.push_str(&format!(
            "\n\n[{failed} of {total} pages could not be read]"
        ));
    }
    if omitted > 0 {
        content.text.push_str(&format!(
            "\n\n[{omitted} scanned pages omitted: only {} scanned pages are attached as images]",
            content.page_images.len()
        ));
    }
    if figures_omitted > 0 {
        content.text.push_str(&format!(
            "\n\n[{figures_omitted} more pages contain figures that are not attached as images]"
        ));
    }
    if layout_omitted > 0 {
        content.text.push_str(&format!(
            "\n\n[{layout_omitted} more text pages are not attached as images]"
        ));
    }
    Ok(content)
}

async fn parse_pdf(bytes: Vec<u8>, cfg: &MediaFetchConfig) -> Result<Fetched, MediaError> {
    let max_image_pages = cfg.document_max_image_pages;
    let deadline = Instant::now() + Duration::from_secs(PDF_PARSE_BUDGET_SECS);
    let all_pages = cfg.document_all_page_images;
    let task = tokio::task::spawn_blocking(move || {
        parse_pdf_blocking(bytes, max_image_pages, all_pages, deadline)
    });
    let content = match tokio::time::timeout(Duration::from_secs(PDF_PARSE_TIMEOUT_SECS), task).await
    {
        Ok(Ok(result)) => result?,
        Ok(Err(_)) => return Err(MediaError("PDF 解析失败".to_string())),
        Err(_) => return Err(MediaError("PDF 解析超时".to_string())),
    };
    Ok(Fetched::Document {
        text: content.text,
        page_images: content.page_images,
    })
}

/// 一个需要下载或解析的媒体来源。同一个来源在一次请求里只处理一次，也是缓存的键。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Job {
    ImageUrl(String),
    DocumentUrl(String),
    /// base64 内联的 PDF，用数据的 SHA256 标识
    InlinePdf(String),
}

impl Job {
    fn kind(&self) -> MediaKind {
        match self {
            Self::ImageUrl(_) => MediaKind::Image,
            Self::DocumentUrl(_) | Self::InlinePdf(_) => MediaKind::Document,
        }
    }

    fn url(&self) -> Option<&str> {
        match self {
            Self::ImageUrl(url) | Self::DocumentUrl(url) => Some(url),
            Self::InlinePdf(_) => None,
        }
    }

    fn cache_key(&self) -> String {
        match self {
            Self::ImageUrl(url) => format!("image:{url}"),
            Self::DocumentUrl(url) => format!("document:{url}"),
            Self::InlinePdf(digest) => format!("pdf:{digest}"),
        }
    }

    /// 错误信息和占位文本里对这个来源的称呼
    fn describe(&self) -> String {
        match self.url() {
            Some(url) => display_url(url),
            None => "inline PDF".to_string(),
        }
    }

    /// 日志里对这个来源的称呼
    fn describe_for_log(&self) -> String {
        match self.url() {
            Some(url) => url_for_log(url),
            None => "inline PDF".to_string(),
        }
    }
}

fn block_type(block: &Value) -> Option<&str> {
    block.get("type").and_then(Value::as_str)
}

fn source_field<'a>(block: &'a Value, field: &str) -> Option<&'a str> {
    block.get("source")?.get(field)?.as_str()
}

/// 是否为这里要改写的块：URL 图片，或来源为 url / base64 / text 的文档。
fn is_target(block: &Value) -> bool {
    matches!(
        (block_type(block), source_field(block, "type")),
        (Some("image"), Some("url")) | (Some("document"), Some("url" | "base64" | "text"))
    )
}

/// 块对应的下载 / 解析任务。纯文本文档不需要任务，返回 `None`。
/// 地址缺失或不是字符串时按空串处理，后续报「地址无效」。
fn job_of(block: &Value) -> Option<Job> {
    let url = || source_field(block, "url").unwrap_or("").to_string();
    match (block_type(block)?, source_field(block, "type")?) {
        ("image", "url") => Some(Job::ImageUrl(url())),
        ("document", "url") => Some(Job::DocumentUrl(url())),
        ("document", "base64") => {
            let data = source_field(block, "data").unwrap_or("");
            Some(Job::InlinePdf(hex::encode(Sha256::digest(data.as_bytes()))))
        }
        _ => None,
    }
}

/// 依次访问一条消息里所有要改写的块：顶层的，以及 tool_result.content 数组里的。
fn visit_targets(content: &Value, visit: &mut impl FnMut(&Value)) {
    let Value::Array(blocks) = content else {
        return;
    };
    for block in blocks {
        if is_target(block) {
            visit(block);
        } else if block_type(block) == Some("tool_result")
            && let Some(Value::Array(inner)) = block.get("content")
        {
            inner.iter().filter(|b| is_target(b)).for_each(&mut *visit);
        }
    }
}

/// 用 `rewrite` 的返回值替换数组里每个要改写的块（一个块可以换成多个，例如文档换成
/// 文本 + 扫描页图片）；返回 `None` 时保留原块。`nested` 为 false 时不再进入 tool_result。
fn rewrite_blocks(
    blocks: &mut Vec<Value>,
    nested: bool,
    rewrite: &mut impl FnMut(&Value) -> Option<Vec<Value>>,
) {
    let mut out = Vec::with_capacity(blocks.len());
    for mut block in std::mem::take(blocks) {
        if is_target(&block) {
            match rewrite(&block) {
                Some(replacement) => out.extend(replacement),
                None => out.push(block),
            }
            continue;
        }
        if nested
            && block_type(&block) == Some("tool_result")
            && let Some(Value::Array(inner)) = block.get_mut("content")
        {
            rewrite_blocks(inner, false, rewrite);
        }
        out.push(block);
    }
    *blocks = out;
}

/// 改写一条消息里所有要改写的块：顶层的，以及 tool_result.content 数组里的。
fn rewrite_targets(content: &mut Value, rewrite: &mut impl FnMut(&Value) -> Option<Vec<Value>>) {
    if let Value::Array(blocks) = content {
        rewrite_blocks(blocks, true, rewrite);
    }
}

/// 把文档块改写成文本块，扫描页的图片作为图片块跟在后面。Kiro 上游没有文档通道，
/// 文档内容只能作为文本和图片进入对话；标题、来源地址、说明一并带上，方便模型引用。
/// 原块上的 `cache_control` 放到最后一个块上，缓存断点覆盖的范围不变。
fn document_blocks(block: &Value, text: &str, page_images: &[String]) -> Vec<Value> {
    let field = |name: &str| {
        block
            .get(name)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
    };
    let mut out = String::from("<document>\n");
    if let Some(title) = field("title") {
        out.push_str(&format!("<title>{title}</title>\n"));
    }
    if source_field(block, "type") == Some("url")
        && let Some(url) = source_field(block, "url")
    {
        out.push_str(&format!("<source>{}</source>\n", display_url(url)));
    }
    if let Some(context) = field("context") {
        out.push_str(&format!("<context>{context}</context>\n"));
    }
    out.push_str(&format!(
        "<document_content>\n{text}\n</document_content>\n</document>"
    ));

    let mut blocks = vec![json!({"type": "text", "text": out})];
    blocks.extend(page_images.iter().map(|data| {
        json!({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
        })
    }));
    if let Some(last) = blocks.pop() {
        blocks.push(with_cache_control(last, block));
    }
    blocks
}

/// 把原块上的 `cache_control` 带到替换后的块上，缓存断点的位置不变。
fn with_cache_control(mut replacement: Value, original: &Value) -> Value {
    if let Some(cache_control) = original.get("cache_control") {
        replacement["cache_control"] = cache_control.clone();
    }
    replacement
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

/// 结果缓存的总大小上限（图片按 base64 字符数、文档按提取出的文本字节数记账）
const CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// 缓存条目的有效期
const CACHE_TTL: Duration = Duration::from_secs(3600);

/// 按来源缓存下载 / 解析结果。
///
/// 多轮对话每一轮都会带上完整历史，没有缓存的话历史里的每个 URL 每轮都要重新下载、
/// 每个 PDF 每轮都要重新解析；而且同一个 URL 两次下载到的内容一旦不同，上游的提示词
/// 缓存前缀也会跟着失效。
#[derive(Default)]
struct FetchCache {
    entries: HashMap<String, (Instant, Arc<Fetched>)>,
    total_bytes: usize,
}

impl FetchCache {
    fn get(&mut self, key: &str) -> Option<Arc<Fetched>> {
        match self.entries.get(key) {
            Some((at, fetched)) if at.elapsed() < CACHE_TTL => Some(fetched.clone()),
            Some(_) => {
                self.remove(key);
                None
            }
            None => None,
        }
    }

    fn insert(&mut self, key: &str, fetched: Arc<Fetched>) {
        let size = fetched.size();
        if size > CACHE_MAX_BYTES {
            return;
        }
        self.remove(key);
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
        self.entries
            .insert(key.to_string(), (Instant::now(), fetched));
    }

    fn remove(&mut self, key: &str) {
        if let Some((_, fetched)) = self.entries.remove(key) {
            self.total_bytes -= fetched.size();
        }
    }
}

/// 一次请求里图片 / 文档来源的处理结果，用于日志
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ResolveStats {
    /// 改写成内联内容的块数（图片改成 base64，文档改成文本）
    pub resolved: usize,
    /// 实际发起的下载数
    pub downloaded: usize,
    /// 历史消息里无法获取、已替换成占位文本的块数
    pub unavailable: usize,
}

/// 把 `messages` 里的 URL 图片块原地改写成 base64 图片块，文档块原地改写成文本块。
///
/// 失败时的处理按块所在位置区分：
/// - 本轮用户消息（最后一条 assistant 之后的消息）里的失败 → 返回错误，由调用方回 400。
///   静默丢弃会让模型在看不到图片 / 文档的情况下照常回答，比直接报错更难排查。
/// - 历史消息里的失败 → 替换成占位文本。历史里的 URL（尤其是带有效期的预签名 URL）
///   迟早会失效，不能因此让整段对话再也发不出去。
pub(crate) async fn resolve_media_sources(
    messages: &mut [Message],
) -> Result<ResolveStats, MediaError> {
    static CONFIG: OnceLock<MediaFetchConfig> = OnceLock::new();
    static CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();
    static CACHE: OnceLock<parking_lot::Mutex<FetchCache>> = OnceLock::new();

    // 绝大多数请求不带 URL 图片和文档：不初始化 Client，直接返回
    if !messages.iter().any(|m| has_target(&m.content)) {
        return Ok(ResolveStats::default());
    }
    let cfg = CONFIG.get_or_init(MediaFetchConfig::from_env);
    let client = CLIENT
        .get_or_init(|| build_client(cfg).map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| {
            tracing::error!(error = %e, "构建媒体下载 Client 失败");
            MediaError("图片 / 文档下载服务不可用".to_string())
        })?;
    let cache = CACHE.get_or_init(Default::default);
    resolve_with(messages, cfg, client, cache).await
}

fn has_target(content: &Value) -> bool {
    let mut found = false;
    visit_targets(content, &mut |_| found = true);
    found
}

/// 执行一个任务。`inline_data` 是内联 PDF 的 base64 数据，URL 任务不用。
async fn run_job(
    client: &reqwest::Client,
    cfg: &MediaFetchConfig,
    job: &Job,
    inline_data: Option<String>,
) -> Result<Fetched, MediaError> {
    if let Some(url) = job.url() {
        return fetch_url(client, cfg, url, job.kind()).await;
    }
    // base64 数据里可能带换行
    let compact: String = inline_data
        .unwrap_or_default()
        .split_ascii_whitespace()
        .collect();
    let bytes = BASE64
        .decode(compact)
        .map_err(|_| MediaError("base64 数据无效".to_string()))?;
    parse_pdf(bytes, cfg).await
}

async fn resolve_with(
    messages: &mut [Message],
    cfg: &MediaFetchConfig,
    client: &reqwest::Client,
    cache: &parking_lot::Mutex<FetchCache>,
) -> Result<ResolveStats, MediaError> {
    // 最后一条 assistant 之后的消息属于本轮输入
    let current_start = messages
        .iter()
        .rposition(|m| m.role == "assistant")
        .map_or(0, |idx| idx + 1);

    // 去重后的任务列表：本轮的在前，历史的由新到旧。下载名额不够时先保证靠前的。
    // 内联 PDF 的数据只在首次见到时拷贝一份，留给解析用。
    let mut jobs: Vec<(Job, Option<String>)> = Vec::new();
    {
        let mut collect = |block: &Value| {
            let Some(job) = job_of(block) else {
                return;
            };
            if jobs.iter().any(|(seen, _)| *seen == job) {
                return;
            }
            let inline_data = matches!(job, Job::InlinePdf(_))
                .then(|| source_field(block, "data").unwrap_or("").to_string());
            jobs.push((job, inline_data));
        };
        for msg in &messages[current_start..] {
            visit_targets(&msg.content, &mut collect);
        }
        for msg in messages[..current_start].iter().rev() {
            visit_targets(&msg.content, &mut collect);
        }
    }

    let mut results: HashMap<Job, Result<Arc<Fetched>, MediaError>> = HashMap::new();
    let mut to_run: Vec<(Job, Option<String>)> = Vec::new();
    let mut downloaded = 0usize;
    for (job, inline_data) in jobs {
        let is_url = job.url().is_some();
        if let Some(hit) = cache.lock().get(&job.cache_key()) {
            results.insert(job, Ok(hit));
        } else if !is_url {
            to_run.push((job, inline_data));
        } else if !cfg.enabled {
            let reason = "服务端未开启 URL 下载，请改用 base64 传入";
            results.insert(job, Err(MediaError(reason.to_string())));
        } else if downloaded < MAX_URLS_PER_REQUEST {
            downloaded += 1;
            to_run.push((job, inline_data));
        } else {
            let reason = format!("单次请求最多下载 {MAX_URLS_PER_REQUEST} 个 URL");
            results.insert(job, Err(MediaError(reason)));
        }
    }

    let started = Instant::now();
    let finished: Vec<(Job, Result<Fetched, MediaError>)> = stream::iter(to_run)
        .map(|(job, inline_data)| async move {
            let result = run_job(client, cfg, &job, inline_data).await;
            (job, result)
        })
        .buffer_unordered(FETCH_CONCURRENCY)
        .collect()
        .await;
    for (job, result) in finished {
        let result = result.map(Arc::new);
        match &result {
            Ok(fetched) => cache.lock().insert(&job.cache_key(), fetched.clone()),
            Err(e) => tracing::warn!(
                source = %job.describe_for_log(),
                kind = job.kind().tag(),
                error = %e,
                "图片 / 文档来源解析失败"
            ),
        }
        results.insert(job, result);
    }

    let mut stats = ResolveStats {
        downloaded,
        ..Default::default()
    };
    let mut first_error: Option<MediaError> = None;
    for (idx, msg) in messages.iter_mut().enumerate() {
        let is_current = idx >= current_start;
        rewrite_targets(&mut msg.content, &mut |block| {
            let Some(job) = job_of(block) else {
                // 纯文本文档：内容已经在请求里，直接改写
                let text = source_field(block, "data").unwrap_or("");
                stats.resolved += 1;
                return Some(document_blocks(block, text, &[]));
            };
            match &results[&job] {
                Ok(fetched) => {
                    stats.resolved += 1;
                    Some(match fetched.as_ref() {
                        Fetched::Image {
                            media_type,
                            data_base64,
                        } => {
                            let mut image = block.clone();
                            image["source"] = json!({
                                "type": "base64",
                                "media_type": media_type,
                                "data": data_base64,
                            });
                            vec![image]
                        }
                        Fetched::Document { text, page_images } => {
                            document_blocks(block, text, page_images)
                        }
                    })
                }
                Err(e) if is_current => {
                    first_error.get_or_insert_with(|| {
                        let label = job.kind().label();
                        MediaError(format!("无法获取{label} {}：{}", job.describe(), e))
                    });
                    None
                }
                Err(_) => {
                    stats.unavailable += 1;
                    let text = format!("[{} unavailable: {}]", job.kind().tag(), job.describe());
                    Some(vec![with_cache_control(
                        json!({"type": "text", "text": text}),
                        block,
                    )])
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
        "图片 / 文档来源已转换为内联内容"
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

    /// 本地文件服务器，返回 (基础地址, /ok.png 的命中次数)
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
            .route("/big", get(|| async { vec![0u8; 4096] }))
            .route("/doc.pdf", get(|| async { build_pdf(&["Hello PDF"]) }))
            .route("/blank.pdf", get(|| async { build_pdf(&[""]) }))
            .route(
                "/scan.pdf",
                get(|| async { build_pdf(&["Cover text", SCANNED_PAGE]) }),
            )
            .route(
                "/slow.pdf",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                    build_pdf(&["Slow PDF"])
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{addr}"), hits)
    }

    /// 测试服务器在回环地址上，需要放开内网访问
    fn local_cfg() -> MediaFetchConfig {
        MediaFetchConfig {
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
        cfg: &MediaFetchConfig,
    ) -> Result<ResolveStats, MediaError> {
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
        let err = resolve(&mut messages, &MediaFetchConfig::default())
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
        let err = resolve(&mut messages, &MediaFetchConfig::default())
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
        let cfg = MediaFetchConfig::default();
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
        let cfg = MediaFetchConfig {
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
        let cfg = MediaFetchConfig {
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
        let stats = resolve_media_sources(&mut messages).await.unwrap();
        assert_eq!(stats, ResolveStats::default());
        assert_eq!(messages[0].content, original);
    }

    /// [`build_pdf`] 里表示「扫描页」的页内容
    const SCANNED_PAGE: &str = "@scanned";
    /// 有文字、同时带矢量图表的页
    const FIGURE_PAGE: &str = "@figure";
    /// 有文字、只带背景框和表格线的页
    const TABLE_PAGE: &str = "@table";

    /// 手工拼一个单字体的 PDF，每个元素是一页的文字；空串表示空白页，
    /// [`SCANNED_PAGE`]、[`FIGURE_PAGE`]、[`TABLE_PAGE`] 是几种带图形的页。
    fn build_pdf(pages: &[&str]) -> Vec<u8> {
        let page_count = pages.len();
        let kids: Vec<String> = (0..page_count)
            .map(|i| format!("{} 0 R", 4 + i * 2))
            .collect();
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!(
                "<< /Type /Pages /Kids [{}] /Count {page_count} >>",
                kids.join(" ")
            ),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_string(),
        ];
        for (i, text) in pages.iter().enumerate() {
            let stream = if text.is_empty() {
                String::new()
            } else if *text == SCANNED_PAGE {
                // 只有图形、没有文字的页，相当于扫描件
                "0 0 0 rg 100 100 200 200 re f".to_string()
            } else if *text == FIGURE_PAGE {
                // 文字 + 一组色块（矢量图表）
                let mut stream = "BT /F1 12 Tf 72 720 Td (Figure text) Tj ET".to_string();
                for i in 0..40 {
                    let (x, y) = (72 + (i % 8) * 40, 300 + (i / 8) * 40);
                    stream.push_str(&format!(" 0.2 0.4 0.8 rg {x} {y} 30 30 re f"));
                }
                stream
            } else if *text == TABLE_PAGE {
                // 文字 + 一个背景框 + 几条表格线
                let mut stream = "0.95 0.95 0.95 rg 50 50 500 700 re f".to_string();
                for i in 0..12 {
                    stream.push_str(&format!(" 0 0 0 rg 72 {} 400 1 re f", 400 + i * 20));
                }
                stream.push_str(" BT /F1 12 Tf 72 720 Td (Table text) Tj ET");
                stream
            } else {
                format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET")
            };
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                5 + i * 2
            ));
            objects.push(format!(
                "<< /Length {} >>\nstream\n{stream}\nendstream",
                stream.len()
            ));
        }

        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
        }
        let xref_at = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for offset in offsets {
            out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    fn url_document(url: &str) -> Value {
        json!({"type": "document", "source": {"type": "url", "url": url}})
    }

    fn text_of(block: &Value) -> &str {
        assert_eq!(block["type"], "text", "{block}");
        block["text"].as_str().unwrap()
    }

    fn parse(bytes: Vec<u8>, max_image_pages: usize) -> Result<PdfContent, MediaError> {
        parse_pdf_blocking(
            bytes,
            max_image_pages,
            false,
            Instant::now() + Duration::from_secs(60),
        )
    }

    fn assert_jpeg(data_base64: &str) {
        let bytes = BASE64.decode(data_base64).unwrap();
        assert_eq!(sniff_media_type(&bytes), Some("image/jpeg"));
        let decoded = image::load_from_memory(&bytes).unwrap();
        // 612x792 的页面按长边 1568 渲染
        assert_eq!(decoded.height(), 1568);
    }

    #[test]
    fn extracts_text_from_pdf_pages() {
        let single = parse(build_pdf(&["Hello PDF"]), 10).unwrap();
        assert_eq!(single.text, "Hello PDF");
        assert!(single.page_images.is_empty());

        let multi = parse(build_pdf(&["First page", "", "Third page"]), 10).unwrap();
        assert_eq!(multi.text, "[page 1]\nFirst page\n\n[page 3]\nThird page");
        assert!(multi.page_images.is_empty());
    }

    #[test]
    fn scanned_pages_are_rendered_to_images() {
        // 纯扫描件
        let scanned = parse(build_pdf(&[SCANNED_PAGE]), 10).unwrap();
        assert_eq!(
            scanned.text,
            "[scanned page: attached as image 1 after this document]"
        );
        assert_eq!(scanned.page_images.len(), 1);
        assert_jpeg(&scanned.page_images[0]);

        // 文字页和扫描页混排
        let mixed = parse(build_pdf(&["Cover text", SCANNED_PAGE, SCANNED_PAGE]), 10).unwrap();
        assert_eq!(
            mixed.text,
            "[page 1]\nCover text\n\n\
             [page 2]\n[scanned page: attached as image 1 after this document]\n\n\
             [page 3]\n[scanned page: attached as image 2 after this document]"
        );
        assert_eq!(mixed.page_images.len(), 2);
    }

    #[test]
    fn scanned_page_limit_is_enforced() {
        let pdf = build_pdf(&["Cover text", SCANNED_PAGE, SCANNED_PAGE, SCANNED_PAGE]);
        let limited = parse(pdf.clone(), 1).unwrap();
        assert_eq!(limited.page_images.len(), 1);
        assert!(
            limited
                .text
                .ends_with("[2 scanned pages omitted: only 1 scanned pages are attached as images]"),
            "{}",
            limited.text
        );

        // 关闭扫描页转图片：有文字的页照常返回，纯扫描件报错
        let text_only = parse(pdf, 0).unwrap();
        assert!(text_only.page_images.is_empty());
        assert!(text_only.text.starts_with("[page 1]\nCover text"));
        let err = parse(build_pdf(&[SCANNED_PAGE]), 0).unwrap_err();
        assert!(err.to_string().contains("未开启扫描页转图片"), "{err}");

        // 时间预算用完后不再渲染
        let expired = parse_pdf_blocking(build_pdf(&[SCANNED_PAGE]), 10, false, Instant::now());
        assert!(expired.unwrap_err().to_string().contains("PDF 解析超时"));
    }

    #[test]
    fn rejects_unreadable_pdfs() {
        let err = parse(b"<html>not a pdf</html>".to_vec(), 10).unwrap_err();
        assert!(err.to_string().contains("不是 PDF"), "{err}");

        let err = parse(build_pdf(&["", ""]), 10).unwrap_err();
        assert!(err.to_string().contains("没有任何内容"), "{err}");

        let err = parse(b"%PDF-1.4\ngarbage".to_vec(), 10).unwrap_err();
        assert!(err.to_string().contains("PDF 解析失败"), "{err}");
    }

    #[tokio::test]
    async fn rewrites_url_document_to_text() {
        let (base, _) = spawn_server().await;
        let url = format!("{base}/doc.pdf");
        let mut messages = vec![msg(
            "user",
            json!([
                {"type": "document", "source": {"type": "url", "url": url},
                 "title": "季度报告", "context": "内部资料",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "总结这份文档"}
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
            text_of(block),
            format!(
                "<document>\n<title>季度报告</title>\n<source>{url}</source>\n\
                 <context>内部资料</context>\n<document_content>\nHello PDF\n\
                 </document_content>\n</document>"
            )
        );
        assert_eq!(block["cache_control"], json!({"type": "ephemeral"}));
        assert!(block.get("source").is_none());
        assert_eq!(messages[0].content[1]["text"], "总结这份文档");
    }

    #[tokio::test]
    async fn rewrites_inline_documents_without_downloading() {
        let pdf_b64 = BASE64.encode(build_pdf(&["Inline PDF"]));
        let mut messages = vec![msg(
            "user",
            json!([
                {"type": "document",
                 "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}},
                {"type": "document",
                 "source": {"type": "text", "media_type": "text/plain", "data": "plain notes"}}
            ]),
        )];
        // 内联文档不受 URL 下载开关影响
        let cfg = MediaFetchConfig {
            enabled: false,
            ..local_cfg()
        };
        let stats = resolve(&mut messages, &cfg).await.unwrap();
        assert_eq!(stats.resolved, 2);
        assert_eq!(stats.downloaded, 0);
        assert!(text_of(&messages[0].content[0]).contains("Inline PDF"));
        assert!(text_of(&messages[0].content[1]).contains("plain notes"));
    }

    #[tokio::test]
    async fn rewrites_document_inside_tool_result() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg(
            "user",
            json!([{
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [url_document(&format!("{base}/doc.pdf"))]
            }]),
        )];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.resolved, 1);
        assert!(text_of(&messages[0].content[0]["content"][0]).contains("Hello PDF"));
    }

    #[tokio::test]
    async fn url_document_is_cached_across_turns() {
        let (base, _) = spawn_server().await;
        let url = format!("{base}/doc.pdf");
        let cfg = local_cfg();
        let client = build_client(&cfg).unwrap();
        let cache = Default::default();
        for expected_downloads in [1, 0] {
            let mut messages = vec![msg("user", json!([url_document(&url)]))];
            let stats = resolve_with(&mut messages, &cfg, &client, &cache)
                .await
                .unwrap();
            assert_eq!(stats.resolved, 1);
            assert_eq!(stats.downloaded, expected_downloads);
        }
    }

    #[tokio::test]
    async fn document_failures_follow_message_position() {
        let (base, _) = spawn_server().await;
        // 本轮：报错
        let cases = [
            (format!("{base}/html"), "不是 PDF"),
            (format!("{base}/ok.png"), "不是 PDF"),
            (format!("{base}/blank.pdf"), "没有任何内容"),
            (format!("{base}/missing"), "HTTP 404"),
        ];
        for (url, expected) in cases {
            let mut messages = vec![msg("user", json!([url_document(&url)]))];
            let err = resolve(&mut messages, &local_cfg()).await.unwrap_err();
            assert!(err.to_string().contains("无法获取文档"), "{url}: {err}");
            assert!(err.to_string().contains(expected), "{url}: {err}");
        }

        let mut messages = vec![msg(
            "user",
            json!([{"type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": "!!"}}]),
        )];
        let err = resolve(&mut messages, &local_cfg()).await.unwrap_err();
        assert!(err.to_string().contains("base64 数据无效"), "{err}");

        // 历史：替换成占位文本
        let dead = format!("{base}/missing");
        let mut messages = vec![
            msg("user", json!([url_document(&dead)])),
            msg("assistant", json!("好的")),
            msg("user", json!("继续")),
        ];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.unavailable, 1);
        assert_eq!(
            messages[0].content[0],
            json!({"type": "text", "text": format!("[document unavailable: {dead}]")})
        );
    }

    #[tokio::test]
    async fn scanned_document_becomes_text_and_images() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg(
            "user",
            json!([
                {"type": "text", "text": "before"},
                {"type": "document",
                 "source": {"type": "url", "url": format!("{base}/scan.pdf")},
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "after"}
            ]),
        )];
        let stats = resolve(&mut messages, &local_cfg()).await.unwrap();
        assert_eq!(stats.resolved, 1);

        let content = messages[0].content.as_array().unwrap();
        assert_eq!(content.len(), 4);
        assert_eq!(content[0]["text"], "before");
        let text = text_of(&content[1]);
        assert!(text.contains("[page 1]\nCover text"), "{text}");
        assert!(
            text.contains("[page 2]\n[scanned page: attached as image 1 after this document]"),
            "{text}"
        );
        // 缓存断点跟着最后一个块走
        assert!(content[1].get("cache_control").is_none());
        assert_eq!(content[2]["type"], "image");
        assert_eq!(content[2]["source"]["media_type"], "image/jpeg");
        assert_jpeg(content[2]["source"]["data"].as_str().unwrap());
        assert_eq!(content[2]["cache_control"], json!({"type": "ephemeral"}));
        assert_eq!(content[3]["text"], "after");
    }

    #[tokio::test]
    async fn scanned_document_inside_tool_result_keeps_order() {
        let (base, _) = spawn_server().await;
        let mut messages = vec![msg(
            "user",
            json!([{
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": [
                    url_document(&format!("{base}/scan.pdf")),
                    {"type": "text", "text": "tail"}
                ]
            }]),
        )];
        resolve(&mut messages, &local_cfg()).await.unwrap();
        let inner = messages[0].content[0]["content"].as_array().unwrap();
        assert_eq!(inner.len(), 3);
        assert_eq!(inner[0]["type"], "text");
        assert_eq!(inner[1]["type"], "image");
        assert_eq!(inner[2]["text"], "tail");
    }

    #[tokio::test]
    async fn document_download_timeout_is_separate_from_images() {
        let (base, _) = spawn_server().await;
        let url = format!("{base}/slow.pdf");
        // 图片超时 1 秒，文档超时沿用默认的 30 秒：1.5 秒才返回的 PDF 能下载下来
        let cfg = MediaFetchConfig {
            timeout_secs: 1,
            ..MediaFetchConfig {
                allow_private: true,
                ..Default::default()
            }
        };
        assert_eq!(cfg.document_timeout_secs, 30);
        let mut messages = vec![msg("user", json!([url_document(&url)]))];
        assert_eq!(resolve(&mut messages, &cfg).await.unwrap().resolved, 1);

        let cfg = MediaFetchConfig {
            document_timeout_secs: 1,
            ..local_cfg()
        };
        let mut messages = vec![msg("user", json!([url_document(&url)]))];
        let err = resolve(&mut messages, &cfg).await.unwrap_err();
        assert!(err.to_string().contains("下载超时"), "{err}");
    }

    #[tokio::test]
    async fn document_size_limit_is_separate_from_images() {
        let (base, _) = spawn_server().await;
        let cfg = MediaFetchConfig {
            max_bytes: 16,
            ..local_cfg()
        };
        // 图片上限很小也不影响文档
        let mut messages = vec![msg("user", json!([url_document(&format!("{base}/doc.pdf"))]))];
        assert_eq!(resolve(&mut messages, &cfg).await.unwrap().resolved, 1);

        let cfg = MediaFetchConfig {
            document_max_bytes: 16,
            ..local_cfg()
        };
        let mut messages = vec![msg("user", json!([url_document(&format!("{base}/doc.pdf"))]))];
        let err = resolve(&mut messages, &cfg).await.unwrap_err();
        assert!(err.to_string().contains("文档超过大小上限"), "{err}");
    }

    #[test]
    fn text_pages_with_figures_also_get_page_images() {
        let figure_note =
            "\n[this page contains figures: the full page is attached as image 1 after this document]";

        // 表格线和单个背景框不算图表
        let plain = parse(build_pdf(&[TABLE_PAGE]), 10).unwrap();
        assert_eq!(plain.text, "Table text");
        assert!(plain.page_images.is_empty());

        let figure = parse(build_pdf(&[FIGURE_PAGE]), 10).unwrap();
        assert_eq!(figure.text, format!("Figure text{figure_note}"));
        assert_eq!(figure.page_images.len(), 1);
        assert_jpeg(&figure.page_images[0]);

        // 图片按页码顺序编号
        let mixed = parse(build_pdf(&["Cover text", FIGURE_PAGE, SCANNED_PAGE]), 10).unwrap();
        assert_eq!(
            mixed.text,
            format!(
                "[page 1]\nCover text\n\n[page 2]\nFigure text{figure_note}\n\n\
                 [page 3]\n[scanned page: attached as image 2 after this document]"
            )
        );
        assert_eq!(mixed.page_images.len(), 2);

        // 额度不够时扫描页优先，带图表的文字页只保留文字
        let limited = parse(build_pdf(&[FIGURE_PAGE, SCANNED_PAGE]), 1).unwrap();
        assert_eq!(
            limited.text,
            "[page 1]\nFigure text\n\n\
             [page 2]\n[scanned page: attached as image 1 after this document]\n\n\
             [1 more pages contain figures that are not attached as images]"
        );
        assert_eq!(limited.page_images.len(), 1);

        // 关闭页面转图片、或时间预算用完：只有文字
        for content in [
            parse(build_pdf(&[FIGURE_PAGE]), 0).unwrap(),
            parse_pdf_blocking(build_pdf(&[FIGURE_PAGE]), 10, false, Instant::now()).unwrap(),
        ] {
            assert_eq!(content.text, "Figure text");
            assert!(content.page_images.is_empty());
        }
    }

    #[test]
    fn all_page_images_mode_attaches_plain_text_pages() {
        let far = || Instant::now() + Duration::from_secs(60);
        let pdf = build_pdf(&["Cover text", FIGURE_PAGE, "Tail text"]);

        let all = parse_pdf_blocking(pdf.clone(), 10, true, far()).unwrap();
        assert_eq!(
            all.text,
            "[page 1]\nCover text\n[the full page is attached as image 1 after this document]\n\n\
             [page 2]\nFigure text\n[this page contains figures: the full page is attached as image 2 after this document]\n\n\
             [page 3]\nTail text\n[the full page is attached as image 3 after this document]"
        );
        assert_eq!(all.page_images.len(), 3);
        assert_jpeg(&all.page_images[0]);

        // 额度不够：带图表的页优先，普通文字页按页码顺序
        let limited = parse_pdf_blocking(pdf.clone(), 2, true, far()).unwrap();
        assert_eq!(
            limited.text,
            "[page 1]\nCover text\n[the full page is attached as image 1 after this document]\n\n\
             [page 2]\nFigure text\n[this page contains figures: the full page is attached as image 2 after this document]\n\n\
             [page 3]\nTail text\n\n\
             [1 more text pages are not attached as images]"
        );

        // 页数上限为 0 时整个功能关闭
        let off = parse_pdf_blocking(pdf, 0, true, far()).unwrap();
        assert!(off.page_images.is_empty());
        assert!(!off.text.contains("attached"), "{}", off.text);
    }

    #[test]
    fn log_url_drops_query() {
        assert_eq!(
            url_for_log("https://bucket.example.com/a.png?X-Amz-Signature=secret#frag"),
            "https://bucket.example.com/a.png"
        );
    }
}
