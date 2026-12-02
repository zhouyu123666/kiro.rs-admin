//! HTTP Client 构建模块
//!
//! 提供统一的 HTTP Client 构建功能，支持代理配置

use reqwest::{Client, Proxy, redirect::Policy};
use std::time::Duration;

use crate::model::config::TlsBackend;

/// 代理配置
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ProxyConfig {
    /// 代理地址，支持 http/https/socks5
    pub url: String,
    /// 代理认证用户名
    pub username: Option<String>,
    /// 代理认证密码
    pub password: Option<String>,
}

impl ProxyConfig {
    /// 从 url 创建代理配置
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            username: None,
            password: None,
        }
    }

    pub(crate) fn first_proxy_url(&self) -> Option<String> {
        Self::split_candidates(&self.url)
            .into_iter()
            .next()
            .filter(|candidate| !Self::is_direct(candidate))
    }

    /// `direct` 表示显式直连。代理列表里也允许把它作为兜底候选。
    pub fn is_direct(value: &str) -> bool {
        value.trim().eq_ignore_ascii_case("direct")
    }

    /// 将逗号/空白/换行分隔的代理字符串拆成候选项，保留 `direct`。
    pub fn split_candidates(raw: &str) -> Vec<String> {
        raw.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .fold(Vec::new(), |mut acc, item| {
                if !acc
                    .iter()
                    .any(|existing| existing.eq_ignore_ascii_case(item))
                {
                    acc.push(item.to_string());
                }
                acc
            })
    }

    /// 单个配置是否是合法代理 URL 或 direct。
    pub fn is_supported_entry(value: &str) -> bool {
        let value = value.trim();
        Self::is_direct(value)
            || value.starts_with("http://")
            || value.starts_with("https://")
            || value.starts_with("socks5://")
            || value.starts_with("socks4://")
    }

    pub fn from_url_with_auth(
        url: impl Into<String>,
        username: Option<&str>,
        password: Option<&str>,
    ) -> Option<Self> {
        let url = url.into();
        if Self::is_direct(&url) {
            return None;
        }
        let mut proxy = Self::new(url);
        if let (Some(username), Some(password)) = (username, password) {
            if !username.is_empty() || !password.is_empty() {
                proxy = proxy.with_auth(username, password);
            }
        }
        Some(proxy)
    }

    /// 设置认证信息
    pub fn with_auth(mut self, username: impl Into<String>, password: impl Into<String>) -> Self {
        self.username = Some(username.into());
        self.password = Some(password.into());
        self
    }
}

/// 构建 HTTP Client
///
/// # Arguments
/// * `proxy` - 可选的代理配置
/// * `timeout_secs` - 超时时间（秒）
///
/// # Returns
/// 配置好的 reqwest::Client
pub fn build_client(
    proxy: Option<&ProxyConfig>,
    timeout_secs: u64,
    tls_backend: TlsBackend,
) -> anyhow::Result<Client> {
    build_client_with_redirect_policy(proxy, timeout_secs, tls_backend, None)
}

pub fn build_client_no_redirect(
    proxy: Option<&ProxyConfig>,
    timeout_secs: u64,
    tls_backend: TlsBackend,
) -> anyhow::Result<Client> {
    build_client_with_redirect_policy(proxy, timeout_secs, tls_backend, Some(Policy::none()))
}

/// 构建上游 API 专用的 HTTP Client，连接 / 读 / 总超时分开设置。
///
/// * `connect_secs` - 建立连接的截止时间，至少 1 秒
/// * `read_secs` - 等待响应头或下一次 body 读取的最长静默时间，至少 1 秒
/// * `total_secs` - 整个请求（含 body）的截止时间；0 表示不设，
///   仍在输出的流不会被切断，卡死的上游由 `read_secs` 负责切断
pub fn build_client_with_timeouts(
    proxy: Option<&ProxyConfig>,
    total_secs: u64,
    tls_backend: TlsBackend,
    connect_secs: u64,
    read_secs: u64,
) -> anyhow::Result<Client> {
    let mut builder = client_builder(proxy, tls_backend)?
        .connect_timeout(Duration::from_secs(connect_secs.max(1)))
        .read_timeout(Duration::from_secs(read_secs.max(1)));
    if total_secs > 0 {
        builder = builder.timeout(Duration::from_secs(total_secs));
    }
    Ok(builder.build()?)
}

fn build_client_with_redirect_policy(
    proxy: Option<&ProxyConfig>,
    timeout_secs: u64,
    tls_backend: TlsBackend,
    redirect_policy: Option<Policy>,
) -> anyhow::Result<Client> {
    let mut builder =
        client_builder(proxy, tls_backend)?.timeout(Duration::from_secs(timeout_secs));
    if let Some(policy) = redirect_policy {
        builder = builder.redirect(policy);
    }
    Ok(builder.build()?)
}

/// 所有 Client 共用的基础配置：保活、连接池、TLS 后端和代理。
fn client_builder(
    proxy: Option<&ProxyConfig>,
    tls_backend: TlsBackend,
) -> anyhow::Result<reqwest::ClientBuilder> {
    // 让 HTTP/2 + TCP 连接在 AWS prompt cache 的 5 分钟窗口内保持可复用，
    // 后续轮次不必重复 SOCKS5 / TLS 握手。
    let mut builder = Client::builder()
        .tcp_nodelay(true)
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .pool_idle_timeout(Some(Duration::from_secs(300)))
        .pool_max_idle_per_host(8)
        .http2_keep_alive_interval(Some(Duration::from_secs(20)))
        .http2_keep_alive_timeout(Duration::from_secs(10))
        .http2_keep_alive_while_idle(true)
        .http2_adaptive_window(true);

    match tls_backend {
        TlsBackend::Rustls => {
            builder = builder.use_rustls_tls();
        }
        TlsBackend::NativeTls => {
            #[cfg(feature = "native-tls")]
            {
                builder = builder.use_native_tls();
            }
            #[cfg(not(feature = "native-tls"))]
            {
                anyhow::bail!("此构建版本未包含 native-tls 后端，请在配置中改用 rustls");
            }
        }
    }

    if let Some(proxy_config) = proxy
        && let Some(proxy) = build_proxy(proxy_config)?
    {
        builder = builder.proxy(proxy);
    }

    Ok(builder)
}

/// 按配置构建 reqwest 代理：取第一个非 direct 候选，并附带转义后的认证信息。
/// 返回 `None` 表示直连。
pub(crate) fn build_proxy(proxy_config: &ProxyConfig) -> anyhow::Result<Option<Proxy>> {
    let Some(proxy_url) = proxy_config.first_proxy_url() else {
        return Ok(None);
    };
    let mut proxy = Proxy::all(&proxy_url)?;

    // 设置代理认证
    if let (Some(username), Some(password)) = (&proxy_config.username, &proxy_config.password) {
        proxy = proxy.basic_auth(&escape_percent(username), &escape_percent(password));
    }

    tracing::debug!("HTTP Client 使用代理: {}", proxy_url);
    Ok(Some(proxy))
}

/// reqwest 0.12 把 `basic_auth` 的凭据存进代理 URL 的 userinfo，`%` 不会被转义，
/// 连接时又会做一次百分号解码。先把 `%` 转成 `%25`，字面量 "p%40ss" 才不会变成 "p@ss"。
pub(crate) fn escape_percent(value: &str) -> String {
    value.replace('%', "%25")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// 发一个分块响应：先一块，停 `gap`，再发最后一块。静默时间不超过 `gap`。
    async fn serve_one_slow_stream(gap: Duration) -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut discard = [0u8; 1024];
            let _ = socket.read(&mut discard).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                      Transfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n",
                )
                .await
                .unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(gap).await;
            socket.write_all(b"2\r\nho\r\n0\r\n\r\n").await.unwrap();
            socket.flush().await.unwrap();
        });
        addr
    }

    /// 发响应头和一块数据后保持连接但不再写入，模拟上游卡死。
    async fn serve_one_stalled_stream() -> std::net::SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut discard = [0u8; 1024];
            let _ = socket.read(&mut discard).await;
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                      Transfer-Encoding: chunked\r\n\r\n2\r\nhi\r\n",
                )
                .await
                .unwrap();
            socket.flush().await.unwrap();
            tokio::time::sleep(Duration::from_secs(60)).await;
        });
        addr
    }

    /// 总超时为 0 时，持续有数据的流不会被切断。
    #[tokio::test]
    async fn active_stream_outlives_disabled_total_timeout() {
        let addr = serve_one_slow_stream(Duration::from_secs(2)).await;
        let client = build_client_with_timeouts(None, 0, TlsBackend::Rustls, 15, 120).unwrap();

        let body = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .expect("active stream must not be cut short");
        assert_eq!(body, "hiho");
    }

    /// 关闭总超时不等于关闭卡死检测：读超时仍会切断静默的上游。
    #[tokio::test]
    async fn stalled_stream_is_cut_by_read_timeout_without_total_timeout() {
        let addr = serve_one_stalled_stream().await;
        let client = build_client_with_timeouts(None, 0, TlsBackend::Rustls, 15, 1).unwrap();

        let err = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .expect_err("a silent upstream must still be cut by the idle deadline");
        assert!(err.is_timeout(), "expected a timeout, got: {err}");
    }

    /// 显式设置的总超时仍然生效。
    #[tokio::test]
    async fn total_timeout_still_applies_when_set() {
        let addr = serve_one_slow_stream(Duration::from_secs(2)).await;
        let client = build_client_with_timeouts(None, 1, TlsBackend::Rustls, 15, 120).unwrap();

        let err = client
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .expect_err("overall deadline must still cut the stream");
        assert!(err.is_timeout(), "expected a timeout, got: {err}");
    }

    const FIXTURE_DEADLINE: Duration = Duration::from_secs(5);

    /// Captures the CONNECT request headers, then refuses the tunnel so no TLS
    /// or external traffic follows.
    async fn capture_connect(proxy: impl FnOnce(std::net::SocketAddr) -> ProxyConfig) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(tokio::time::timeout(FIXTURE_DEADLINE, async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let mut buf = [0; 1024];
                let count = socket.read(&mut buf).await.unwrap();
                assert!(count > 0, "connection closed before complete headers");
                request.extend_from_slice(&buf[..count]);
            }
            socket
                .write_all(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
            String::from_utf8(request).unwrap()
        }));
        let client = build_client(Some(&proxy(addr)), 5, TlsBackend::Rustls).unwrap();
        client
            .get("https://example.invalid/")
            .send()
            .await
            .expect_err("fixture refuses the tunnel");
        server.await.unwrap().expect("proxy fixture timed out")
    }

    /// Decoded `user:pass` from the Basic Proxy-Authorization header.
    fn proxy_authorization(request: &str) -> Option<String> {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let value = request.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("proxy-authorization").then(|| value.trim())
        })?;
        let decoded = STANDARD.decode(value.strip_prefix("Basic ")?).unwrap();
        Some(String::from_utf8(decoded).unwrap())
    }

    #[tokio::test]
    async fn separate_proxy_credentials_keep_literal_percent_sequences() {
        let request = capture_connect(|addr| {
            ProxyConfig::new(format!("http://{addr}")).with_auth("u%3Aser", "p%40ss%25")
        })
        .await;
        assert_eq!(proxy_authorization(&request).as_deref(), Some("u%3Aser:p%40ss%25"));
    }

    #[tokio::test]
    async fn separate_proxy_credentials_keep_reserved_characters() {
        let request = capture_connect(|addr| {
            ProxyConfig::new(format!("http://{addr}")).with_auth("user@name", "p@ss:/#? 密码")
        })
        .await;
        assert_eq!(
            proxy_authorization(&request).as_deref(),
            Some("user@name:p@ss:/#? 密码")
        );
    }

    #[tokio::test]
    async fn url_embedded_proxy_credentials_are_decoded_once() {
        let request =
            capture_connect(|addr| ProxyConfig::new(format!("http://url-user:p%2540ss@{addr}")))
                .await;
        assert_eq!(proxy_authorization(&request).as_deref(), Some("url-user:p%40ss"));
    }

    #[tokio::test]
    async fn separate_socks5_credentials_keep_literal_percent_sequences() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(tokio::time::timeout(FIXTURE_DEADLINE, async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut greeting = [0; 2];
            socket.read_exact(&mut greeting).await.unwrap();
            let mut methods = vec![0; greeting[1] as usize];
            socket.read_exact(&mut methods).await.unwrap();
            assert!(methods.contains(&2), "must offer username/password auth");
            socket.write_all(&[5, 2]).await.unwrap();
            let mut header = [0; 2];
            socket.read_exact(&mut header).await.unwrap();
            let mut username = vec![0; header[1] as usize];
            socket.read_exact(&mut username).await.unwrap();
            let mut password = vec![0; socket.read_u8().await.unwrap() as usize];
            socket.read_exact(&mut password).await.unwrap();
            // Reject authentication so nothing is forwarded.
            socket.write_all(&[1, 1]).await.unwrap();
            (username, password)
        }));
        let proxy = ProxyConfig::new(format!("socks5h://{addr}")).with_auth("s%40user", "s%3Apass");
        build_client(Some(&proxy), 5, TlsBackend::Rustls)
            .unwrap()
            .get("https://example.invalid/")
            .send()
            .await
            .expect_err("fixture rejects SOCKS authentication");
        let (username, password) = server.await.unwrap().expect("SOCKS fixture timed out");
        assert_eq!(username, b"s%40user");
        assert_eq!(password, b"s%3Apass");
    }

    #[test]
    fn test_proxy_config_new() {
        let config = ProxyConfig::new("http://127.0.0.1:7890");
        assert_eq!(config.url, "http://127.0.0.1:7890");
        assert!(config.username.is_none());
        assert!(config.password.is_none());
    }

    #[test]
    fn test_proxy_config_with_auth() {
        let config = ProxyConfig::new("socks5://127.0.0.1:1080").with_auth("user", "pass");
        assert_eq!(config.url, "socks5://127.0.0.1:1080");
        assert_eq!(config.username, Some("user".to_string()));
        assert_eq!(config.password, Some("pass".to_string()));
    }

    #[test]
    fn test_build_client_without_proxy() {
        let client = build_client(None, 30, TlsBackend::Rustls);
        assert!(client.is_ok());
    }

    #[test]
    fn test_build_client_with_proxy() {
        let config = ProxyConfig::new("http://127.0.0.1:7890");
        let client = build_client(Some(&config), 30, TlsBackend::Rustls);
        assert!(client.is_ok());
    }

    #[test]
    fn test_build_client_uses_first_non_direct_candidate() {
        let config = ProxyConfig::new("http://127.0.0.1:7890, direct");
        let client = build_client(Some(&config), 30, TlsBackend::Rustls);
        assert!(client.is_ok());
    }

    #[test]
    fn test_split_proxy_candidates() {
        let candidates = ProxyConfig::split_candidates(
            "socks5://a:1080, http://b:8080\ndirect  socks5://a:1080",
        );
        assert_eq!(
            candidates,
            vec![
                "socks5://a:1080".to_string(),
                "http://b:8080".to_string(),
                "direct".to_string(),
            ]
        );
    }
}
