//! 自定义响应头规则与变量插值
//!
//! 允许在 Admin / config.json 中定制下发给客户端的 HTTP 响应头。键名自定义，
//! 值支持运行时变量插值：`{trace_id}` / `{request_id}`（同 trace_id）、`{model}`、
//! `{key_id}`、`{group}`、`{credential_id}`、`{client_ip}`。
//!
//! 注入点在 /v1 与 /cc/v1 的鉴权中间件：中间件预生成 trace_id 放进
//! [`ResponseMeta`]，请求链路追踪复用同一 ID 并回写 model / credential_id，
//! 响应返回时统一插值注入，因此早退错误响应也会带上这些头。

use std::sync::Arc;

use axum::http::header::{HeaderName, HeaderValue};
use axum::response::Response;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};

/// 单条自定义响应头规则
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CustomHeaderRule {
    /// 响应头名称
    pub key: String,
    /// 模板值（支持变量插值）
    pub value: String,
    /// 是否启用
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

/// 默认规则：兼容 NewAPI / OneAPI 提取 upstream_request_id
pub fn default_custom_headers() -> Vec<CustomHeaderRule> {
    vec![
        CustomHeaderRule {
            key: "X-Oneapi-Request-Id".to_string(),
            value: "{trace_id}".to_string(),
            enabled: true,
        },
        CustomHeaderRule {
            key: "X-Request-Id".to_string(),
            value: "{trace_id}".to_string(),
            enabled: true,
        },
    ]
}

/// 单个请求的响应元数据：中间件创建，handler / tracer 回写
#[derive(Debug, Clone, Default)]
pub struct ResponseMeta {
    pub trace_id: String,
    pub model: Option<String>,
    pub credential_id: Option<u64>,
}

/// 跨中间件与 handler 共享的响应元数据槽
pub type SharedResponseMeta = Arc<Mutex<ResponseMeta>>;

/// 插值上下文
#[derive(Debug, Clone, Default)]
pub struct HeaderInterpolationContext<'a> {
    pub trace_id: &'a str,
    pub model: &'a str,
    pub key_id: Option<u64>,
    pub group: Option<&'a str>,
    pub credential_id: Option<u64>,
    pub client_ip: Option<&'a str>,
}

impl HeaderInterpolationContext<'_> {
    /// 替换模板中的占位变量；未知变量原样保留
    pub fn interpolate(&self, template: &str) -> String {
        let opt_u64 = |v: Option<u64>| v.map(|n| n.to_string()).unwrap_or_default();
        template
            .replace("{trace_id}", self.trace_id)
            .replace("{request_id}", self.trace_id)
            .replace("{model}", self.model)
            .replace("{key_id}", &opt_u64(self.key_id))
            .replace("{group}", self.group.unwrap_or(""))
            .replace("{credential_id}", &opt_u64(self.credential_id))
            .replace("{client_ip}", self.client_ip.unwrap_or(""))
    }
}

/// 线程安全、可热更新的规则管理器
#[derive(Clone)]
pub struct CustomHeadersManager {
    rules: Arc<RwLock<Vec<CustomHeaderRule>>>,
}

impl CustomHeadersManager {
    pub fn new(rules: Vec<CustomHeaderRule>) -> Self {
        Self {
            rules: Arc::new(RwLock::new(rules)),
        }
    }

    pub fn get_rules(&self) -> Vec<CustomHeaderRule> {
        self.rules.read().clone()
    }

    pub fn set_rules(&self, rules: Vec<CustomHeaderRule>) {
        *self.rules.write() = rules;
    }

    /// 向响应注入所有启用的规则。插值结果为空或含非法字符时跳过该条。
    pub fn attach_to_response(&self, resp: &mut Response, ctx: &HeaderInterpolationContext) {
        let rules = self.rules.read();
        for rule in rules.iter().filter(|r| r.enabled) {
            let key = rule.key.trim();
            let Ok(name) = HeaderName::from_bytes(key.as_bytes()) else {
                continue;
            };
            // 去掉 CRLF，防止响应头分割
            let value = ctx.interpolate(&rule.value).replace(['\r', '\n'], "");
            if value.is_empty() {
                continue;
            }
            match HeaderValue::from_str(&value) {
                Ok(v) => {
                    resp.headers_mut().insert(name, v);
                }
                Err(_) => tracing::warn!(header = %key, "自定义响应头插值后含非法字符，未发送"),
            }
        }
    }
}

/// 校验一组规则，返回规范化（trim）后的结果
pub fn validate_rules(rules: Vec<CustomHeaderRule>) -> Result<Vec<CustomHeaderRule>, String> {
    if rules.len() > 50 {
        return Err("自定义响应头最多 50 条".to_string());
    }
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(rules.len());
    for (i, r) in rules.into_iter().enumerate() {
        let n = i + 1;
        let key = r.key.trim().to_string();
        if key.is_empty() || key.len() > 128 {
            return Err(format!("第 {n} 条的 Header Name 必须为 1-128 个字符"));
        }
        if HeaderName::from_bytes(key.as_bytes()).is_err() {
            return Err(format!("第 {n} 条的 Header Name（{key}）不符合 HTTP 规范"));
        }
        let value = r.value.trim().to_string();
        if value.contains(['\r', '\n']) {
            return Err(format!("第 {n} 条的 Header Value 不能包含回车或换行"));
        }
        if value.len() > 1024 {
            return Err(format!("第 {n} 条的 Header Value 不能超过 1024 个字符"));
        }
        if HeaderValue::from_str(&value).is_err() {
            return Err(format!("第 {n} 条的 Header Value 包含非法字符"));
        }
        if !seen.insert(key.to_ascii_lowercase()) {
            return Err(format!("Header Name 不能重复（不区分大小写）: {key}"));
        }
        out.push(CustomHeaderRule {
            key,
            value,
            enabled: r.enabled,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;

    fn rule(key: &str, value: &str, enabled: bool) -> CustomHeaderRule {
        CustomHeaderRule {
            key: key.to_string(),
            value: value.to_string(),
            enabled,
        }
    }

    #[test]
    fn interpolates_all_variables() {
        let ctx = HeaderInterpolationContext {
            trace_id: "t1",
            model: "claude-x",
            key_id: Some(3),
            group: Some("vip"),
            credential_id: Some(9),
            client_ip: Some("1.2.3.4"),
        };
        assert_eq!(
            ctx.interpolate("{trace_id}|{request_id}|{model}|{key_id}|{group}|{credential_id}|{client_ip}|{x}"),
            "t1|t1|claude-x|3|vip|9|1.2.3.4|{x}"
        );
    }

    #[test]
    fn attaches_enabled_rules_and_skips_empty_or_disabled() {
        let mgr = CustomHeadersManager::new(vec![
            rule("X-Request-Id", "{trace_id}", true),
            rule("X-Off", "v", false),
            rule("X-Cred", "{credential_id}", true),
        ]);
        let mut resp = Response::new(Body::empty());
        let ctx = HeaderInterpolationContext {
            trace_id: "abc",
            ..Default::default()
        };
        mgr.attach_to_response(&mut resp, &ctx);
        assert_eq!(resp.headers()["x-request-id"], "abc");
        assert!(resp.headers().get("x-off").is_none());
        assert!(resp.headers().get("x-cred").is_none(), "空值不发送");
    }

    #[test]
    fn validate_rejects_bad_rules() {
        assert!(validate_rules(vec![rule("Bad Name", "v", true)]).is_err());
        assert!(validate_rules(vec![rule("X-A", "a\r\nb", true)]).is_err());
        assert!(validate_rules(vec![rule("X-A", "1", true), rule("x-a", "2", true)]).is_err());
        assert!(validate_rules(vec![rule("", "v", true)]).is_err());
        let ok = validate_rules(vec![rule(" X-A ", " {model} ", true)]).unwrap();
        assert_eq!(ok[0].key, "X-A");
        assert_eq!(ok[0].value, "{model}");
    }
}
