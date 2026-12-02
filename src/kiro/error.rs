//! Shared typed errors for Kiro upstream calls.

/// 给客户端的 HTTP 429，可带 Retry-After。
///
/// 通常表示上游在故障转移/重试后仍返回 429；网关自己的单账号 RPM 限流（请求没有发到上游）
/// 也复用这个类型，调用方都映射为 429，`is_local` 只影响 trace 和日志里的归类。
#[derive(Debug, Clone)]
pub struct UpstreamRateLimitError {
    retry_after: Option<String>,
    local: bool,
}

impl std::fmt::Display for UpstreamRateLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.local {
            "local per-account RPM limit reached"
        } else {
            "upstream rate limited"
        })
    }
}

impl std::error::Error for UpstreamRateLimitError {}

/// 上游在读超时或总超时内没有返回响应（不含连接阶段的超时）。
#[derive(Debug, thiserror::Error)]
#[error("upstream response deadline exceeded")]
pub struct UpstreamTimeoutError {
    #[source]
    pub source: reqwest::Error,
}

/// 上游 5xx 且 `reason = MODEL_TEMPORARILY_UNAVAILABLE`：模型暂时过载。
///
/// 只让本次请求失败，映射为 503 `overloaded_error`，不做跨请求的模型冷却。
#[derive(Debug, Clone, thiserror::Error)]
#[error("upstream model temporarily unavailable")]
pub struct UpstreamModelUnavailableError {
    retry_after: String,
}

/// 上游未给出 Retry-After 时返回给客户端的默认等待秒数。
const DEFAULT_MODEL_UNAVAILABLE_RETRY_AFTER: &str = "5";

impl UpstreamModelUnavailableError {
    pub(crate) fn from_headers(headers: &http::HeaderMap) -> Self {
        let retry_after = UpstreamRateLimitError::from_headers(headers)
            .retry_after
            .unwrap_or_else(|| DEFAULT_MODEL_UNAVAILABLE_RETRY_AFTER.to_string());
        Self { retry_after }
    }

    pub fn retry_after(&self) -> &str {
        &self.retry_after
    }
}

/// 发送失败是否属于「已连上但等不到响应」的超时。
///
/// 连接阶段的超时多半是代理或链路问题，换代理候选或重试仍有意义，不算在内。
pub(crate) fn is_response_timeout(error: &reqwest::Error) -> bool {
    error.is_timeout() && !error.is_connect()
}

impl UpstreamRateLimitError {
    pub(crate) fn new(retry_after: Option<String>) -> Self {
        Self {
            retry_after: retry_after.and_then(normalize_retry_after),
            local: false,
        }
    }

    /// 网关自己的单账号 RPM 已打满：请求在发往上游之前就被拒绝。
    pub(crate) fn local_rpm_limit(retry_after_secs: u64) -> Self {
        Self {
            retry_after: Some(retry_after_secs.max(1).to_string()),
            local: true,
        }
    }

    /// 由网关本地拒绝（而不是上游返回 429）时为 true。
    pub fn is_local(&self) -> bool {
        self.local
    }

    pub(crate) fn from_headers(headers: &http::HeaderMap) -> Self {
        let retry_after = headers
            .get(http::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        Self::new(retry_after)
    }

    pub fn retry_after(&self) -> Option<&str> {
        self.retry_after.as_deref()
    }

    /// Without an explicit upstream delay, a short local retry is still useful.
    pub(crate) fn should_retry_locally(&self) -> bool {
        self.retry_after.is_none()
    }
}

fn normalize_retry_after(value: String) -> Option<String> {
    let value = value.trim();
    if value.is_empty() {
        return None;
    }

    if value.parse::<u64>().is_ok() || httpdate::parse_http_date(value).is_ok() {
        Some(value.to_string())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_rpm_limit_is_labelled_apart_from_upstream_429() {
        let local = UpstreamRateLimitError::local_rpm_limit(12);
        assert!(local.is_local());
        assert_eq!(local.retry_after(), Some("12"));
        assert!(!local.should_retry_locally());
        assert_eq!(local.to_string(), "local per-account RPM limit reached");

        let upstream = UpstreamRateLimitError::new(None);
        assert!(!upstream.is_local());
        assert_eq!(upstream.to_string(), "upstream rate limited");
        assert_eq!(UpstreamRateLimitError::local_rpm_limit(0).retry_after(), Some("1"));
    }

    #[test]
    fn model_unavailable_defaults_retry_after_to_five_seconds() {
        let error = UpstreamModelUnavailableError::from_headers(&http::HeaderMap::new());
        assert_eq!(error.retry_after(), "5");

        let mut headers = http::HeaderMap::new();
        headers.insert(http::header::RETRY_AFTER, "12".parse().unwrap());
        assert_eq!(
            UpstreamModelUnavailableError::from_headers(&headers).retry_after(),
            "12"
        );
    }

    #[test]
    fn accepts_delta_seconds_and_http_date() {
        let seconds = UpstreamRateLimitError::new(Some(" 1800 ".to_string()));
        assert_eq!(seconds.retry_after(), Some("1800"));
        assert!(!seconds.should_retry_locally());

        let date = "Sun, 12 Jul 2026 02:30:00 GMT";
        let http_date = UpstreamRateLimitError::new(Some(date.to_string()));
        assert_eq!(http_date.retry_after(), Some(date));
        assert!(!http_date.should_retry_locally());
    }

    /// 接受连接后保持静默的本地服务，用来制造各类超时。
    async fn serve_silence() -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((socket, _)) = listener.accept().await {
                held.push(socket);
            }
        });
        addr
    }

    /// 已连上但等不到响应头：属于响应超时，映射为 504。
    #[tokio::test]
    async fn silent_upstream_is_a_response_timeout() {
        let addr = serve_silence().await;
        let client = crate::http_client::build_client_with_timeouts(
            None,
            0,
            crate::model::config::TlsBackend::Rustls,
            15,
            1,
        )
        .unwrap();

        let err = client
            .post(format!("http://{addr}/"))
            .body("{}")
            .send()
            .await
            .expect_err("silent upstream must time out");
        assert!(err.is_timeout(), "expected a timeout, got: {err:?}");
        assert!(is_response_timeout(&err), "got: {err:?}");
    }

    /// 代理接受连接却不完成 CONNECT 握手：属于连接阶段超时，
    /// 仍应走「换代理候选 / 重试」，不能当成上游响应超时。
    #[tokio::test]
    async fn silent_proxy_is_not_a_response_timeout() {
        let addr = serve_silence().await;
        let proxy = crate::http_client::ProxyConfig::new(format!("http://{addr}"));
        let client = crate::http_client::build_client_with_timeouts(
            Some(&proxy),
            0,
            crate::model::config::TlsBackend::Rustls,
            1,
            120,
        )
        .unwrap();

        let err = client
            .post("https://example.invalid/")
            .body("{}")
            .send()
            .await
            .expect_err("silent proxy must time out");
        assert!(err.is_timeout(), "expected a timeout, got: {err:?}");
        assert!(err.is_connect(), "expected a connect error, got: {err:?}");
        assert!(!is_response_timeout(&err), "got: {err:?}");
    }

    #[test]
    fn rejects_invalid_retry_after() {
        let error = UpstreamRateLimitError::new(Some("not-a-retry-delay".to_string()));
        assert_eq!(error.retry_after(), None);
        assert!(error.should_retry_locally());
    }
}
