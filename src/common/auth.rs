//! 公共认证工具函数

use std::net::SocketAddr;

use axum::{
    body::Body,
    extract::ConnectInfo,
    http::{HeaderMap, Request, header},
};
use subtle::ConstantTimeEq;

/// 提取客户端 IP，用于请求日志。
///
/// 依次尝试 `X-Forwarded-For` 最左一跳、`X-Real-IP`、`CF-Connecting-IP`，
/// 都没有时回落到 TCP 对端地址。
///
/// 这是审计字段而非安全边界：直连部署下客户端可以伪造转发头。
pub fn extract_client_ip(request: &Request<Body>) -> Option<String> {
    if let Some(ip) = client_ip_from_headers(request.headers()) {
        return Some(ip);
    }
    request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(addr)| addr.ip().to_string())
}

fn client_ip_from_headers(headers: &HeaderMap) -> Option<String> {
    let first_hop = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(normalize_ip)
    };
    first_hop("x-forwarded-for")
        .or_else(|| first_hop("x-real-ip"))
        .or_else(|| first_hop("cf-connecting-ip"))
}

/// 去掉代理偶尔带上的端口和 IPv6 方括号，让同一客户端落成同一个值
fn normalize_ip(raw: &str) -> String {
    if let Ok(addr) = raw.parse::<SocketAddr>() {
        return addr.ip().to_string();
    }
    if let Ok(ip) = raw.parse::<std::net::IpAddr>() {
        return ip.to_string();
    }
    raw.trim_matches(|c| c == '[' || c == ']').to_string()
}

/// 从请求中提取 API Key
///
/// 支持两种认证方式：
/// - `x-api-key` header
/// - `Authorization: Bearer <token>` header
pub fn extract_api_key(request: &Request<Body>) -> Option<String> {
    // 优先检查 x-api-key
    if let Some(key) = request
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
    {
        return Some(key.to_string());
    }

    // 其次检查 Authorization: Bearer
    request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|s| s.to_string())
}

/// 常量时间字符串比较，防止时序攻击
///
/// 无论字符串内容如何，比较所需的时间都是恒定的，
/// 这可以防止攻击者通过测量响应时间来猜测登录API密钥。
///
/// 使用经过安全审计的 `subtle` crate 实现
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(headers: &[(&str, &str)], peer: Option<&str>) -> Request<Body> {
        let mut b = Request::builder().uri("/");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        let mut r = b.body(Body::empty()).unwrap();
        if let Some(p) = peer {
            r.extensions_mut()
                .insert(ConnectInfo(p.parse::<SocketAddr>().unwrap()));
        }
        r
    }

    #[test]
    fn client_ip_prefers_forwarded_headers_then_peer() {
        let r = req(
            &[("x-forwarded-for", "1.2.3.4, 10.0.0.1"), ("x-real-ip", "5.6.7.8")],
            Some("127.0.0.1:9000"),
        );
        assert_eq!(extract_client_ip(&r).as_deref(), Some("1.2.3.4"));
        let r = req(&[("x-real-ip", "[::1]:8080")], None);
        assert_eq!(extract_client_ip(&r).as_deref(), Some("::1"));
        let r = req(&[], Some("192.168.1.9:5555"));
        assert_eq!(extract_client_ip(&r).as_deref(), Some("192.168.1.9"));
        assert_eq!(extract_client_ip(&req(&[], None)), None);
    }
}
