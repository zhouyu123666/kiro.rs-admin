//! Token 管理模块
//!
//! 负责 Token 过期检测和刷新，支持 Social 和 IdC 认证方式
//! 支持多凭据 (MultiTokenManager) 管理

use anyhow::bail;
use chrono::{DateTime, Duration, Utc};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Mutex as TokioMutex;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration as StdDuration, Instant};

use crate::http_client::{ProxyConfig, build_client};
use crate::kiro::endpoint::AccountThrottleKind;
use crate::kiro::error::UpstreamRateLimitError;
use crate::kiro::kiro_version::USAGE_API_KIRO_VERSION;
use crate::kiro::machine_id;
use crate::kiro::model::available_models::ListAvailableModelsResponse;
use crate::kiro::model::available_profiles::ListAvailableProfilesResponse;
use crate::kiro::model::credentials::KiroCredentials;
use crate::kiro::model::token_refresh::{
    ExternalIdpRefreshResponse, IdcRefreshRequest, IdcRefreshResponse, RefreshRequest,
    RefreshResponse,
};
use crate::kiro::model::usage_limits::UsageLimitsResponse;
use crate::kiro::session_affinity::{RouteDecision, SessionAffinity, StickyOutcome};
use crate::model::config::{Config, RetryMode, RetryPolicy, ToolCompatibilityMode};

/// 检查 Token 是否在指定时间内过期
pub(crate) fn is_token_expiring_within(
    credentials: &KiroCredentials,
    minutes: i64,
) -> Option<bool> {
    credentials
        .expires_at
        .as_ref()
        .and_then(|expires_at| DateTime::parse_from_rfc3339(expires_at).ok())
        .map(|expires| expires <= Utc::now() + Duration::minutes(minutes))
}

/// 检查 Token 是否已过期（提前 5 分钟判断）
pub(crate) fn is_token_expired(credentials: &KiroCredentials) -> bool {
    is_token_expiring_within(credentials, 5).unwrap_or(true)
}

/// 检查 Token 是否即将过期（10分钟内）
pub(crate) fn is_token_expiring_soon(credentials: &KiroCredentials) -> bool {
    is_token_expiring_within(credentials, 10).unwrap_or(false)
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    let result = hasher.finalize();
    format!("{:x}", result)
}

/// 生成 API Key 脱敏展示(前 4 + ... + 后 4,长度不足或非 ASCII 回退 ***)
fn mask_api_key(key: &str) -> String {
    if key.is_ascii() && key.len() > 16 {
        format!("{}...{}", &key[..4], &key[key.len() - 4..])
    } else {
        "***".to_string()
    }
}

/// 验证 refreshToken 的基本有效性
pub(crate) fn validate_refresh_token(credentials: &KiroCredentials) -> anyhow::Result<()> {
    let refresh_token = credentials
        .refresh_token
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("缺少 refreshToken"))?;

    if refresh_token.is_empty() {
        bail!("refreshToken 为空");
    }

    if refresh_token.len() < 100 || refresh_token.ends_with("...") || refresh_token.contains("...")
    {
        bail!(
            "refreshToken 已被截断（长度: {} 字符）。\n\
             这通常是 Kiro IDE 为了防止凭证被第三方工具使用而故意截断的。",
            refresh_token.len()
        );
    }

    Ok(())
}

/// Refresh Token 永久失效错误
///
/// 当服务端返回 400 + `invalid_grant` 时，表示 refreshToken 已被撤销或过期，
/// 不应重试，需立即禁用对应凭据。
#[derive(Debug)]
pub(crate) struct RefreshTokenInvalidError {
    pub message: String,
}

impl fmt::Display for RefreshTokenInvalidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RefreshTokenInvalidError {}

/// 刷新 Token
pub(crate) async fn refresh_token(
    credentials: &KiroCredentials,
    config: &Config,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<KiroCredentials> {
    // API Key 凭据不支持 Token 刷新：底层契约级拦截
    // 其他调用点（try_ensure_token / 活跃路径 / add_credential）在调用前已显式分流 API Key；
    // 仅 force_refresh_token_for 未分流，此处 bail 让错误自然传播为 400 BAD_REQUEST。
    if credentials.is_api_key_credential() {
        bail!("API Key 凭据不支持刷新 Token");
    }

    validate_refresh_token(credentials)?;

    // 企业 SSO (external_idp) 走 IdP token 端点刷新（refresh_token grant，public client），
    // 而非 AWS SSO OIDC / Social 端点。必须在下面的 idc/social 自动判断之前分流：
    // external_idp 有 clientId 但无 clientSecret，落到自动判断会被误判为 social。
    if credentials.is_external_idp_credential() {
        return refresh_external_idp_token(credentials, config, proxy).await;
    }

    // 根据 auth_method 选择刷新方式
    // 如果未指定 auth_method，根据是否有 clientId/clientSecret 自动判断
    let auth_method = credentials.auth_method.as_deref().unwrap_or_else(|| {
        if credentials.client_id.is_some() && credentials.client_secret.is_some() {
            "idc"
        } else {
            "social"
        }
    });

    if auth_method.eq_ignore_ascii_case("external_idp") {
        refresh_external_idp_token(credentials, config, proxy).await
    } else if auth_method.eq_ignore_ascii_case("idc")
        || auth_method.eq_ignore_ascii_case("builder-id")
        || auth_method.eq_ignore_ascii_case("iam")
    {
        refresh_idc_token(credentials, config, proxy).await
    } else {
        refresh_social_token(credentials, config, proxy).await
    }
}

/// 刷新 Social Token
async fn refresh_social_token(
    credentials: &KiroCredentials,
    config: &Config,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<KiroCredentials> {
    tracing::info!("正在刷新 Social Token...");

    let refresh_token = credentials.refresh_token.as_ref().unwrap();
    // 优先级：凭据.auth_region > 凭据.region > config.auth_region > config.region
    let region = credentials.effective_auth_region(config);

    let refresh_url = format!("https://prod.{}.auth.desktop.kiro.dev/refreshToken", region);
    let refresh_domain = format!("prod.{}.auth.desktop.kiro.dev", region);
    let machine_id = machine_id::generate_from_credentials(credentials, config);
    let kiro_version = crate::kiro::kiro_version::effective(&config.kiro_version);

    let client = build_client(proxy, 60, config.tls_backend)?;
    let body = RefreshRequest {
        refresh_token: refresh_token.to_string(),
    };

    let response = client
        .post(&refresh_url)
        .header("Accept", "application/json, text/plain, */*")
        .header("Content-Type", "application/json")
        .header(
            "User-Agent",
            format!("KiroIDE-{}-{}", kiro_version, machine_id),
        )
        .header("Accept-Encoding", "gzip, compress, deflate, br")
        .header("host", &refresh_domain)
        .header("Connection", "close")
        .json(&body)
        .send()
        .await?;

    let status = response.status();
    let rate_limit_error = (status.as_u16() == 429)
        .then(|| UpstreamRateLimitError::from_headers(response.headers()));
    if !status.is_success() {
        let body_text = response.text().await.unwrap_or_default();

        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }

        // 400 + invalid_grant + Invalid refresh token provided → refreshToken 永久失效
        if status.as_u16() == 400
            && body_text.contains("\"invalid_grant\"")
            && body_text.contains("Invalid refresh token provided")
        {
            return Err(RefreshTokenInvalidError {
                message: format!("Social refreshToken 已失效 (invalid_grant): {}", body_text),
            }
            .into());
        }

        let error_msg = match status.as_u16() {
            401 => "OAuth 凭证已过期或无效，需要重新认证",
            403 => "权限不足，无法刷新 Token",
            429 => "请求过于频繁，已被限流",
            500..=599 => "服务器错误，AWS OAuth 服务暂时不可用",
            _ => "Token 刷新失败",
        };
        bail!("{}: {} {}", error_msg, status, body_text);
    }

    let data: RefreshResponse = response.json().await?;

    let mut new_credentials = credentials.clone();
    new_credentials.access_token = Some(data.access_token);

    if let Some(new_refresh_token) = data.refresh_token {
        new_credentials.refresh_token = Some(new_refresh_token);
    }

    if let Some(profile_arn) = data.profile_arn {
        new_credentials.profile_arn = Some(profile_arn);
    }

    if let Some(expires_in) = data.expires_in {
        let expires_at = Utc::now() + Duration::seconds(expires_in);
        new_credentials.expires_at = Some(expires_at.to_rfc3339());
    }

    Ok(new_credentials)
}

/// 刷新 IdC Token (AWS SSO OIDC)
async fn refresh_idc_token(
    credentials: &KiroCredentials,
    config: &Config,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<KiroCredentials> {
    tracing::info!("正在刷新 IdC Token...");

    let refresh_token = credentials.refresh_token.as_ref().unwrap();
    let client_id = credentials
        .client_id
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("IdC 刷新需要 clientId"))?;
    let client_secret = credentials
        .client_secret
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("IdC 刷新需要 clientSecret"))?;

    // 优先级：凭据.auth_region > 凭据.region > config.auth_region > config.region
    let region = credentials.effective_auth_region(config);
    let refresh_url = format!("https://oidc.{}.amazonaws.com/token", region);
    let os_name = &config.system_version;
    let node_version = &config.node_version;

    let x_amz_user_agent = "aws-sdk-js/3.980.0 KiroIDE";
    let user_agent = format!(
        "aws-sdk-js/3.980.0 ua/2.1 os/{} lang/js md/nodejs#{} api/sso-oidc#3.980.0 m/E KiroIDE",
        os_name, node_version
    );

    let client = build_client(proxy, 60, config.tls_backend)?;
    let body = IdcRefreshRequest {
        client_id: client_id.to_string(),
        client_secret: client_secret.to_string(),
        refresh_token: refresh_token.to_string(),
        grant_type: "refresh_token".to_string(),
    };

    let response = client
        .post(&refresh_url)
        .header("content-type", "application/json")
        .header("x-amz-user-agent", x_amz_user_agent)
        .header("user-agent", &user_agent)
        .header("host", format!("oidc.{}.amazonaws.com", region))
        .header("amz-sdk-invocation-id", uuid::Uuid::new_v4().to_string())
        .header("amz-sdk-request", "attempt=1; max=4")
        .header("Connection", "close")
        .json(&body)
        .send()
        .await?;

    let status = response.status();
    let rate_limit_error = (status.as_u16() == 429)
        .then(|| UpstreamRateLimitError::from_headers(response.headers()));
    if !status.is_success() {
        let body_text = response.text().await.unwrap_or_default();

        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }

        // 400 + invalid_grant + Invalid refresh token provided → refreshToken 永久失效
        if status.as_u16() == 400
            && body_text.contains("\"invalid_grant\"")
            && body_text.contains("Invalid refresh token provided")
        {
            return Err(RefreshTokenInvalidError {
                message: format!("IdC refreshToken 已失效 (invalid_grant): {}", body_text),
            }
            .into());
        }

        let error_msg = match status.as_u16() {
            401 => "IdC 凭证已过期或无效，需要重新认证",
            403 => "权限不足，无法刷新 Token",
            429 => "请求过于频繁，已被限流",
            500..=599 => "服务器错误，AWS OIDC 服务暂时不可用",
            _ => "IdC Token 刷新失败",
        };
        bail!("{}: {} {}", error_msg, status, body_text);
    }

    let data: IdcRefreshResponse = response.json().await?;

    let mut new_credentials = credentials.clone();
    new_credentials.access_token = Some(data.access_token);

    if let Some(new_refresh_token) = data.refresh_token {
        new_credentials.refresh_token = Some(new_refresh_token);
    }

    if let Some(expires_in) = data.expires_in {
        let expires_at = Utc::now() + Duration::seconds(expires_in);
        new_credentials.expires_at = Some(expires_at.to_rfc3339());
    }

    // 同步更新 profile_arn（如果 IdC 响应中包含）
    if let Some(profile_arn) = data.profile_arn {
        new_credentials.profile_arn = Some(profile_arn);
    }

    Ok(new_credentials)
}

/// 刷新企业 SSO (external_idp，如 Microsoft Entra ID / Azure AD) Token。
///
/// 通过 IdP 的 OAuth2 token 端点以公共客户端 `refresh_token` grant 刷新（无
/// client_secret）。IdP 不返回 profileArn；真实 ARN 由 `list_available_profiles`
/// 携带 `TokenType: EXTERNAL_IDP` 头单独解析回填。
async fn refresh_external_idp_token(
    credentials: &KiroCredentials,
    config: &Config,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<KiroCredentials> {
    tracing::info!("正在刷新 External IdP (企业 SSO) Token...");

    let refresh_token = credentials.refresh_token.as_ref().unwrap();
    let client_id = credentials
        .client_id
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("External IdP 刷新需要 clientId"))?;
    let token_endpoint = credentials
        .token_endpoint
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("External IdP 刷新需要 tokenEndpoint"))?;

    crate::kiro::model::credentials::validate_external_idp_endpoint(token_endpoint)
        .map_err(|e| anyhow::anyhow!("External IdP tokenEndpoint 被拒绝: {}", e))?;

    let mut form: Vec<(&str, &str)> = vec![
        ("client_id", client_id),
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token.as_str()),
    ];
    if let Some(scopes) = credentials
        .scopes
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        form.push(("scope", scopes));
    }

    let client = build_client(proxy, 60, config.tls_backend)?;
    let response = client
        .post(token_endpoint)
        .header("Accept", "application/json")
        .form(&form)
        .send()
        .await?;

    let status = response.status();
    let rate_limit_error = (status.as_u16() == 429)
        .then(|| UpstreamRateLimitError::from_headers(response.headers()));
    let body_text = response.text().await.unwrap_or_default();
    let data: ExternalIdpRefreshResponse = serde_json::from_str(&body_text).unwrap_or_default();

    if let Some(error) = rate_limit_error {
        return Err(error.into());
    }

    let access_token = match data.access_token {
        Some(token) if status.is_success() && !token.is_empty() => token,
        _ => {
            let is_invalid_grant = data
                .error
                .as_deref()
                .map(|e| e.eq_ignore_ascii_case("invalid_grant"))
                .unwrap_or(false)
                || (status.as_u16() == 400 && body_text.contains("invalid_grant"));
            if is_invalid_grant {
                return Err(RefreshTokenInvalidError {
                    message: format!(
                        "External IdP refreshToken 已失效 (invalid_grant): {}",
                        data.error_description.as_deref().unwrap_or(&body_text)
                    ),
                }
                .into());
            }

            if let Some(err) = data.error {
                bail!(
                    "External IdP Token 刷新失败 {}: {}: {}",
                    status,
                    err,
                    data.error_description.unwrap_or_default()
                );
            }

            let error_msg = match status.as_u16() {
                401 => "企业 SSO 凭证已过期或无效，需要重新认证",
                403 => "权限不足，无法刷新 Token",
                429 => "请求过于频繁，已被限流",
                500..=599 => "服务器错误，IdP token 端点暂时不可用",
                _ => "External IdP Token 刷新失败",
            };
            bail!("{}: {} {}", error_msg, status, body_text);
        }
    };

    let mut new_credentials = credentials.clone();
    new_credentials.access_token = Some(access_token);

    if let Some(new_refresh_token) = data.refresh_token.filter(|t| !t.is_empty()) {
        new_credentials.refresh_token = Some(new_refresh_token);
    }

    if let Some(expires_in) = data.expires_in {
        let expires_at = Utc::now() + Duration::seconds(expires_in);
        new_credentials.expires_at = Some(expires_at.to_rfc3339());
    }

    Ok(new_credentials)
}

/// 官方 Kiro 用量 / 模型 REST 接口（getUsageLimits / ListAvailableModels /
/// setUserPreference）仅在 `us-east-1` 与 `eu-central-1` 两个端点提供服务。
///
/// 依据凭据的 SSO 区域选择主端点，并返回另一个端点作为 403 回退候选：
/// - `eu-central-1` 或任何 `eu-*` 区域 → 主端点 `eu-central-1`
/// - 其余区域 → 主端点 `us-east-1`
///
/// 这样导入的 Enterprise / IAM Identity Center (IdC) 账号即使 SSO 区域不是
/// `us-east-1`，也能命中正确的端点，避免 `403 {"message":"Invalid token"}`。
fn rest_api_region_candidates(sso_region: &str) -> [&'static str; 2] {
    let primary_eu = sso_region == "eu-central-1" || sso_region.starts_with("eu-");
    if primary_eu {
        ["eu-central-1", "us-east-1"]
    } else {
        ["us-east-1", "eu-central-1"]
    }
}

fn usage_limits_url(host: &str, credentials: &KiroCredentials) -> String {
    let mut url = format!(
        "https://{}/getUsageLimits?origin=AI_EDITOR&resourceType=AGENTIC_REQUEST&isEmailRequired=true",
        host
    );
    // Enterprise/IdC accounts are authorized by the resolved profile ARN. Do
    // not send BuilderID's placeholder ARN, which is not a real profile.
    if let Some(profile_arn) = credentials.effective_profile_arn() {
        url.push_str("&profileArn=");
        url.push_str(&urlencoding::encode(profile_arn));
    }
    url
}

fn available_models_url(host: &str, credentials: &KiroCredentials) -> String {
    let mut url = format!("https://{}/ListAvailableModels?origin=AI_EDITOR", host);
    if let Some(profile_arn) = credentials.effective_profile_arn() {
        url.push_str("&profileArn=");
        url.push_str(&urlencoding::encode(profile_arn));
    }
    url
}

/// 获取使用额度信息
pub(crate) async fn get_usage_limits(
    credentials: &KiroCredentials,
    config: &Config,
    token: &str,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<UsageLimitsResponse> {
    tracing::debug!("正在获取使用额度信息...");

    // getUsageLimits 仅在 us-east-1 / eu-central-1 提供服务，
    // 依据凭据 SSO 区域选择主端点，403 时回退到另一个端点。
    let sso_region = credentials.effective_auth_region(config);
    let candidates = rest_api_region_candidates(sso_region);
    let machine_id = machine_id::generate_from_credentials(credentials, config);
    // 用量类接口固定用 USAGE_API_KIRO_VERSION：新版 IDE 会强制要求 profileArn，
    // 对 Enterprise/IdC 账号失败；该版本无需 profileArn。
    let kiro_version = USAGE_API_KIRO_VERSION;
    let os_name = &config.system_version;
    let node_version = &config.node_version;

    // 构建 User-Agent headers
    let user_agent = format!(
        "aws-sdk-js/1.0.0 ua/2.1 os/{} lang/js md/nodejs#{} api/codewhispererruntime#1.0.0 m/N,E KiroIDE-{}-{}",
        os_name, node_version, kiro_version, machine_id
    );
    let amz_user_agent = format!("aws-sdk-js/1.0.0 KiroIDE-{}-{}", kiro_version, machine_id);

    let client = build_client(proxy, 60, config.tls_backend)?;

    let mut last_error: Option<String> = None;
    for (idx, region) in candidates.iter().enumerate() {
        let host = format!("q.{}.amazonaws.com", region);
        let url = usage_limits_url(&host, credentials);

        let mut request = client
            .get(&url)
            .header("x-amz-user-agent", &amz_user_agent)
            .header("user-agent", &user_agent)
            .header("host", &host)
            .header("amz-sdk-invocation-id", uuid::Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=1")
            .header("Authorization", format!("Bearer {}", token))
            .header("Connection", "close");

        if let Some(token_type) = credentials.token_type_header() {
            request = request.header("tokentype", token_type);
        }

        let response = request.send().await?;

        let status = response.status();
        let rate_limit_error = (status.as_u16() == 429)
            .then(|| UpstreamRateLimitError::from_headers(response.headers()));
        if status.is_success() {
            let data: UsageLimitsResponse = response.json().await?;
            return Ok(data);
        }

        let body_text = response.text().await.unwrap_or_default();
        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }

        // 403 且仍有备用端点时，尝试下一个区域端点（Enterprise/IdC 跨区兼容）
        if status.as_u16() == 403 && idx + 1 < candidates.len() {
            tracing::debug!(
                "getUsageLimits 在 {} 返回 403，尝试备用端点 {}",
                region,
                candidates[idx + 1]
            );
            last_error = Some(format!("{} {}", status, body_text));
            continue;
        }

        let error_msg = match status.as_u16() {
            401 => "认证失败，Token 无效或已过期",
            403 => "权限不足，无法获取使用额度",
            429 => "请求过于频繁，已被限流",
            500..=599 => "服务器错误，AWS 服务暂时不可用",
            _ => "获取使用额度失败",
        };
        bail!("{}: {} {}", error_msg, status, body_text);
    }

    // 所有候选端点均失败（理论上循环内已 return / bail，此处为兜底）
    bail!(
        "权限不足，无法获取使用额度: {}",
        last_error.unwrap_or_else(|| "无可用端点".to_string())
    );
}

/// 获取该凭据当前可用的模型列表
///
/// 上游接口：`GET https://q.{api_region}.amazonaws.com/ListAvailableModels?origin=AI_EDITOR`
/// 返回值随订阅等级不同而不同（如 FREE 账号不含 Opus）。
/// 请求头与构造方式与 [`get_usage_limits`] 完全一致。
pub(crate) async fn get_available_models(
    credentials: &KiroCredentials,
    config: &Config,
    token: &str,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<ListAvailableModelsResponse> {
    tracing::debug!("正在获取可用模型列表...");

    // ListAvailableModels 仅在 us-east-1 / eu-central-1 提供服务，
    // 依据凭据 SSO 区域选择主端点，403 时回退到另一个端点。
    let sso_region = credentials.effective_auth_region(config);
    let candidates = rest_api_region_candidates(sso_region);
    let machine_id = machine_id::generate_from_credentials(credentials, config);
    let kiro_version = USAGE_API_KIRO_VERSION;
    let os_name = &config.system_version;
    let node_version = &config.node_version;

    // 构建 User-Agent headers（与 get_usage_limits 保持一致）
    let user_agent = format!(
        "aws-sdk-js/1.0.0 ua/2.1 os/{} lang/js md/nodejs#{} api/codewhispererruntime#1.0.0 m/N,E KiroIDE-{}-{}",
        os_name, node_version, kiro_version, machine_id
    );
    let amz_user_agent = format!("aws-sdk-js/1.0.0 KiroIDE-{}-{}", kiro_version, machine_id);

    let client = build_client(proxy, 60, config.tls_backend)?;

    let mut last_error: Option<String> = None;
    for (idx, region) in candidates.iter().enumerate() {
        let host = format!("q.{}.amazonaws.com", region);
        let url = available_models_url(&host, credentials);

        let mut request = client
            .get(&url)
            .header("x-amz-user-agent", &amz_user_agent)
            .header("user-agent", &user_agent)
            .header("host", &host)
            .header("amz-sdk-invocation-id", uuid::Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=1")
            .header("Authorization", format!("Bearer {}", token))
            .header("Connection", "close");

        if let Some(token_type) = credentials.token_type_header() {
            request = request.header("tokentype", token_type);
        }

        let response = request.send().await?;

        let status = response.status();
        let rate_limit_error = (status.as_u16() == 429)
            .then(|| UpstreamRateLimitError::from_headers(response.headers()));
        if status.is_success() {
            let data: ListAvailableModelsResponse = response.json().await?;
            return Ok(data);
        }

        let body_text = response.text().await.unwrap_or_default();
        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }

        // 403 且仍有备用端点时，尝试下一个区域端点（Enterprise/IdC 跨区兼容）
        if status.as_u16() == 403 && idx + 1 < candidates.len() {
            tracing::debug!(
                "ListAvailableModels 在 {} 返回 403，尝试备用端点 {}",
                region,
                candidates[idx + 1]
            );
            last_error = Some(format!("{} {}", status, body_text));
            continue;
        }

        let error_msg = match status.as_u16() {
            401 => "认证失败，Token 无效或已过期",
            403 => "权限不足，无法获取可用模型",
            429 => "请求过于频繁，已被限流",
            500..=599 => "服务器错误，AWS 服务暂时不可用",
            _ => "获取可用模型失败",
        };
        bail!("{}: {} {}", error_msg, status, body_text);
    }

    // 所有候选端点均失败（理论上循环内已 return / bail，此处为兜底）
    bail!(
        "权限不足，无法获取可用模型: {}",
        last_error.unwrap_or_else(|| "无可用端点".to_string())
    );
}

/// 获取该凭据可用的真实 profileArn 列表（`ListAvailableProfiles`）。
///
/// Enterprise / IAM Identity Center (IdC) 账号必须用真实 profileArn 调用流式端点；
/// 该 ARN 既不是 BuilderID 占位符，也不在 OIDC 刷新响应里返回，只能通过本接口获取。
///
/// 上游接口（AWS JSON 1.0，**与用量类的 REST GET 不同**）：
/// `POST https://q.{region}.amazonaws.com/`，请求头
/// `x-amz-target: AmazonCodeWhispererService.ListAvailableProfiles`，
/// `Content-Type: application/x-amz-json-1.0`，Body `{"maxResults":N}`。
///
/// 与 [`get_usage_limits`] 一样仅在 `us-east-1` / `eu-central-1` 提供服务，
/// 依据凭据 SSO 区域选择主端点，主端点未返回 profile 时回退到另一个端点。
pub(crate) async fn list_available_profiles(
    credentials: &KiroCredentials,
    config: &Config,
    token: &str,
    proxy: Option<&ProxyConfig>,
) -> anyhow::Result<ListAvailableProfilesResponse> {
    tracing::debug!("正在获取可用 profile 列表...");

    let sso_region = credentials.effective_auth_region(config);
    let candidates = rest_api_region_candidates(sso_region);
    let machine_id = machine_id::generate_from_credentials(credentials, config);
    let kiro_version = USAGE_API_KIRO_VERSION;
    let os_name = &config.system_version;
    let node_version = &config.node_version;

    let user_agent = format!(
        "aws-sdk-js/1.0.0 ua/2.1 os/{} lang/js md/nodejs#{} api/codewhispererruntime#1.0.0 m/N,E KiroIDE-{}-{}",
        os_name, node_version, kiro_version, machine_id
    );
    let amz_user_agent = format!("aws-sdk-js/1.0.0 KiroIDE-{}-{}", kiro_version, machine_id);

    let client = build_client(proxy, 60, config.tls_backend)?;

    let mut last_error: Option<String> = None;
    let mut empty_seen = false;
    for region in candidates.iter() {
        let host = format!("q.{}.amazonaws.com", region);
        let url = format!("https://{}/", host);

        let mut request = client
            .post(&url)
            .header("content-type", "application/x-amz-json-1.0")
            .header(
                "x-amz-target",
                "AmazonCodeWhispererService.ListAvailableProfiles",
            )
            .header("x-amz-user-agent", &amz_user_agent)
            .header("user-agent", &user_agent)
            .header("host", &host)
            .header("amz-sdk-invocation-id", uuid::Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=1")
            .header("Authorization", format!("Bearer {}", token))
            .header("Connection", "close")
            .body(r#"{"maxResults":10}"#);

        if let Some(token_type) = credentials.token_type_header() {
            request = request.header("tokentype", token_type);
        }

        let response = request.send().await?;
        let status = response.status();
        let rate_limit_error = (status.as_u16() == 429)
            .then(|| UpstreamRateLimitError::from_headers(response.headers()));

        if status.is_success() {
            let data: ListAvailableProfilesResponse = response.json().await?;
            // 该区域无 profile 时尝试另一个区域端点（账号可能在 eu-central-1）
            if data.first_arn().is_none() {
                empty_seen = true;
                continue;
            }
            return Ok(data);
        }

        let body_text = response.text().await.unwrap_or_default();
        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }
        last_error = Some(format!("{} {}", status, body_text));
        // 403 等错误继续尝试下一个候选端点
    }

    // 没有任何端点返回 profile：若至少有一次成功但为空，视为"该账号无 Enterprise profile"
    // （BuilderID 等），返回空结果让调用方回退到占位符逻辑。
    if empty_seen {
        return Ok(ListAvailableProfilesResponse::default());
    }

    bail!(
        "获取可用 profile 失败: {}",
        last_error.unwrap_or_else(|| "无可用端点".to_string())
    );
}

/// 设置用户偏好（开启/关闭超额）
///
/// 上游接口：`POST https://q.{region}.amazonaws.com/setUserPreference`
/// Body: `{ "overageConfiguration": { "overageStatus": "ENABLED" | "DISABLED" }, "profileArn": "..." }`
pub(crate) async fn set_user_preference(
    credentials: &KiroCredentials,
    config: &Config,
    token: &str,
    proxy: Option<&ProxyConfig>,
    overage_status: &str, // "ENABLED" or "DISABLED"
) -> anyhow::Result<()> {
    tracing::debug!("正在设置用户偏好 overageStatus={}", overage_status);

    // setUserPreference 仅在 us-east-1 / eu-central-1 提供服务，
    // 依据凭据 SSO 区域选择主端点，403 时回退到另一个端点。
    let sso_region = credentials.effective_auth_region(config);
    let candidates = rest_api_region_candidates(sso_region);
    let machine_id = machine_id::generate_from_credentials(credentials, config);
    let kiro_version = USAGE_API_KIRO_VERSION;
    let os_name = &config.system_version;
    let node_version = &config.node_version;

    let user_agent = format!(
        "aws-sdk-js/1.0.0 ua/2.1 os/{} lang/js md/nodejs#{} api/codewhispererruntime#1.0.0 m/N,E KiroIDE-{}-{}",
        os_name, node_version, kiro_version, machine_id
    );
    let amz_user_agent = format!("aws-sdk-js/1.0.0 KiroIDE-{}-{}", kiro_version, machine_id);

    let client = build_client(proxy, 60, config.tls_backend)?;

    // 构建 body：仅发送真实 profileArn，跳过 BuilderID 占位符
    let body = if let Some(profile_arn) = credentials.effective_profile_arn() {
        serde_json::json!({
            "overageConfiguration": { "overageStatus": overage_status },
            "profileArn": profile_arn,
        })
    } else {
        serde_json::json!({
            "overageConfiguration": { "overageStatus": overage_status },
        })
    };

    let mut last_error: Option<String> = None;
    for (idx, region) in candidates.iter().enumerate() {
        let host = format!("q.{}.amazonaws.com", region);
        let url = format!("https://{}/setUserPreference", host);

        let mut request = client
            .post(&url)
            .header("x-amz-user-agent", &amz_user_agent)
            .header("user-agent", &user_agent)
            .header("host", &host)
            .header("amz-sdk-invocation-id", uuid::Uuid::new_v4().to_string())
            .header("amz-sdk-request", "attempt=1; max=1")
            .header("Authorization", format!("Bearer {}", token))
            .header("content-type", "application/json")
            .header("Connection", "close")
            .json(&body);

        if let Some(token_type) = credentials.token_type_header() {
            request = request.header("tokentype", token_type);
        }

        let response = request.send().await?;

        let status = response.status();
        let rate_limit_error = (status.as_u16() == 429)
            .then(|| UpstreamRateLimitError::from_headers(response.headers()));
        if status.is_success() {
            return Ok(());
        }

        let body_text = response.text().await.unwrap_or_default();
        if let Some(error) = rate_limit_error {
            return Err(error.into());
        }

        // 403 且仍有备用端点时，尝试下一个区域端点（Enterprise/IdC 跨区兼容）
        if status.as_u16() == 403 && idx + 1 < candidates.len() {
            tracing::debug!(
                "setUserPreference 在 {} 返回 403，尝试备用端点 {}",
                region,
                candidates[idx + 1]
            );
            last_error = Some(format!("{} {}", status, body_text));
            continue;
        }

        let error_msg = match status.as_u16() {
            400 => "请求参数错误，账号可能不支持超额",
            401 => "认证失败，Token 无效或已过期",
            403 => "权限不足，无法设置用户偏好",
            429 => "请求过于频繁，已被限流",
            500..=599 => "服务器错误，AWS 服务暂时不可用",
            _ => "设置用户偏好失败",
        };
        bail!("{}: {} {}", error_msg, status, body_text);
    }

    // 所有候选端点均失败（理论上循环内已 return / bail，此处为兜底）
    bail!(
        "权限不足，无法设置用户偏好: {}",
        last_error.unwrap_or_else(|| "无可用端点".to_string())
    );
}

// ============================================================================
// 多凭据 Token 管理器
// ============================================================================

/// 分组级调度覆盖。字段为 None 时回退全局配置。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupDispatchOverride {
    pub load_balancing_mode: Option<String>,
    pub invert_priority: Option<bool>,
}

/// 优先级排序键：数值越小越优先；`invert` 时反转（数值越大越优先）
fn priority_key(priority: u32, invert: bool) -> u32 {
    if invert { u32::MAX - priority } else { priority }
}

/// 单个凭据条目的状态
struct CredentialEntry {
    /// 凭据唯一 ID
    id: u64,
    /// 凭据信息
    credentials: KiroCredentials,
    /// API 调用连续失败次数
    failure_count: u32,
    /// API 调用累计失败次数（含所有失败类型：鉴权/额度/风控/瞬态/网络）。
    /// 只增不减，成功不清零，仅手动重置失败计数时归零。仅用于展示与排查。
    total_failure_count: u64,
    /// Token 刷新连续失败次数
    refresh_failure_count: u32,
    /// 是否已禁用
    disabled: bool,
    /// 禁用原因（用于区分手动禁用 vs 自动禁用，便于自愈）
    disabled_reason: Option<DisabledReason>,
    /// API 调用成功次数
    success_count: u64,
    /// 最后一次 API 调用时间（RFC3339 格式）
    last_used_at: Option<String>,
    /// 临时冷却到期时间（账号级 429 风控触发后短期跳过该凭据）
    /// `Some(t)` 且 `t > now()` 时视为不可用；`t <= now()` 时自动恢复。
    /// 不持久化，进程重启后清空。
    throttled_until: Option<Instant>,
    /// 短期 429 冷却到期时间：账号级速率类 429，或非默认普通 429 策略的跨请求冷却。
    /// 不表示账号级风控或永久失败。
    rate_limited_until: Option<Instant>,
    /// 运行中（in-flight）请求计数。least_conn 负载均衡用。
    /// 凭据交给调用方时 +1，请求结束时 -1（由 InFlightGuard 负责）。
    /// 不持久化，进程重启归零（与 throttled_until 同类，纯运行时状态）。
    in_flight: u32,
    /// 平滑加权轮询（SWRR）的当前权重。balanced 模式用，不持久化。
    current_weight: i64,
    /// 最近 60 秒内「对该账号上游发起请求」的时间戳队列（RPM 滑动窗口计数）。
    /// record_request 时 push 队尾并剔除过期项；不持久化，进程重启清空。
    recent_requests: VecDeque<Instant>,
    /// 账号级 429 在当前命中窗口内的累计次数（`accountThrottleMinHits` 用）。
    account_throttle_hits: u32,
    /// 当前账号级 429 命中窗口的起点。
    account_throttle_window_start: Option<Instant>,
    /// 自愈后仍未成功调用的连续轮数；成功调用后清零。
    self_heal_consecutive_rounds: u32,
    /// 累计自愈次数（仅展示）。
    self_heal_total_count: u64,
    /// 最近一次自愈时间，用于最小间隔控制。
    last_self_heal_at: Option<Instant>,
}

impl CredentialEntry {
    fn clear_self_heal_streak(&mut self) {
        self.self_heal_consecutive_rounds = 0;
        self.last_self_heal_at = None;
    }
}

/// 禁用原因
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DisabledReason {
    /// Admin API 手动禁用
    Manual,
    /// 连续失败达到阈值后自动禁用
    TooManyFailures,
    /// Token 刷新连续失败达到阈值后自动禁用
    TooManyRefreshFailures,
    /// 额度已用尽（如 MONTHLY_REQUEST_COUNT）
    QuotaExceeded,
    /// Refresh Token 永久失效（服务端返回 invalid_grant）
    InvalidRefreshToken,
    /// 凭据配置无效（如 authMethod=api_key 但缺少 kiroApiKey）
    InvalidConfig,
    /// 上游封禁/停用账号（suspended）。不参与自愈，需人工核实后手动启用。
    Suspended,
}

/// 写入凭据文件的 `QuotaExceeded` 禁用原因标识。
const PERSISTED_QUOTA_EXCEEDED: &str = "QuotaExceeded";
/// 写入凭据文件的 `Suspended` 禁用原因标识。
const PERSISTED_SUSPENDED: &str = "Suspended";

impl DisabledReason {
    /// 需要跨重启保留的禁用原因。
    ///
    /// 持久化 `QuotaExceeded` 与 `Suspended`：前者需要在重启后区分月度额度自动恢复，
    /// 后者需要在重启后仍标明是上游封禁。其它原因保持原有行为，重启后按手动禁用处理。
    fn persisted(self) -> Option<&'static str> {
        match self {
            Self::QuotaExceeded => Some(PERSISTED_QUOTA_EXCEEDED),
            Self::Suspended => Some(PERSISTED_SUSPENDED),
            _ => None,
        }
    }

    /// 从凭据文件恢复已禁用凭据的禁用原因，缺失或无法识别时按手动禁用处理。
    fn from_persisted(value: Option<&str>) -> Self {
        match value {
            Some(PERSISTED_QUOTA_EXCEEDED) => Self::QuotaExceeded,
            Some(PERSISTED_SUSPENDED) => Self::Suspended,
            _ => Self::Manual,
        }
    }
}

/// 统计数据持久化条目
#[derive(Serialize, Deserialize)]
struct StatsEntry {
    success_count: u64,
    #[serde(default)]
    total_failure_count: u64,
    last_used_at: Option<String>,
}

// ============================================================================
// Admin API 公开结构
// ============================================================================

/// 凭据条目快照（用于 Admin API 读取）
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CredentialEntrySnapshot {
    /// 凭据唯一 ID
    pub id: u64,
    /// 优先级
    pub priority: u32,
    /// 每分钟请求数上限（0 = 不限速）
    pub rpm_limit: u32,
    /// 负载因子（balanced 模式 SWRR 权重，0 视为 10）
    pub load_factor: u32,
    /// 凭据创建时间（RFC3339）
    pub created_at: Option<String>,
    /// 当前在途请求数
    pub in_flight: u32,
    /// 当前滑动窗口内已用请求条数（前端展示 "rpm_current / rpm_limit"）
    pub rpm_current: u32,
    /// 是否被禁用
    pub disabled: bool,
    /// 连续失败次数
    pub failure_count: u32,
    /// 累计失败次数（所有失败类型，只增不减，仅手动重置归零）
    pub total_failure_count: u64,
    /// 认证方式
    pub auth_method: Option<String>,
    /// 身份提供商（BuilderId / Enterprise / Github / Google / IAM_SSO）
    pub provider: Option<String>,
    /// 是否有 Profile ARN
    pub has_profile_arn: bool,
    /// Token 过期时间
    pub expires_at: Option<String>,
    /// refreshToken 的 SHA-256 哈希（仅 OAuth 凭据，用于前端去重）
    pub refresh_token_hash: Option<String>,
    /// kiroApiKey 的 SHA-256 哈希（仅 API Key 凭据，用于前端去重）
    pub api_key_hash: Option<String>,
    /// kiroApiKey 的脱敏展示（仅 API Key 凭据，用于前端显示）
    pub masked_api_key: Option<String>,
    /// 用户邮箱（用于前端显示）
    pub email: Option<String>,
    /// API 调用成功次数
    pub success_count: u64,
    /// 最后一次 API 调用时间（RFC3339 格式）
    pub last_used_at: Option<String>,
    /// 是否配置了凭据级代理
    pub has_proxy: bool,
    /// 代理 URL（用于前端展示）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proxy_url: Option<String>,
    /// Token 刷新连续失败次数
    pub refresh_failure_count: u32,
    /// 禁用原因
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disabled_reason: Option<String>,
    /// 自愈后仍未成功调用的连续轮数（`> 0` 才返回）
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub self_heal_consecutive_rounds: u32,
    /// 累计自愈次数（`> 0` 才返回）
    #[serde(skip_serializing_if = "is_zero_u64")]
    pub self_heal_total_count: u64,
    /// 临时冷却剩余秒数（账号级 429 风控）；冷却中且 `> 0` 才返回
    #[serde(skip_serializing_if = "Option::is_none")]
    pub throttled_remaining_secs: Option<u64>,
    /// 普通 429 策略冷却剩余毫秒数；冷却中且 `> 0` 才返回
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rate_limited_remaining_ms: Option<u64>,
    /// 端点名称（未显式配置时返回 None，由 Admin 层回退到默认值）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    /// 账号所属分组（可属于多个分组）
    #[serde(default)]
    pub groups: Vec<String>,
    /// 账号来源渠道（纯备注）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_channel: Option<String>,
}

fn is_zero_u32(value: &u32) -> bool {
    *value == 0
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

/// 凭据管理器状态快照
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManagerSnapshot {
    /// 凭据条目列表
    pub entries: Vec<CredentialEntrySnapshot>,
    /// 当前活跃凭据 ID
    pub current_id: u64,
    /// 总凭据数量
    pub total: usize,
    /// 可用凭据数量
    pub available: usize,
}

/// 账号级风控配置的局部更新，`None` 表示不修改。
#[derive(Debug, Clone, Copy, Default)]
pub struct AccountThrottleUpdate {
    pub failover: Option<bool>,
    pub cooldown_secs: Option<u64>,
    pub rate_limit_cooldown_secs: Option<u64>,
    pub min_hits: Option<u32>,
    pub retry_delay_ms: Option<u64>,
    pub hit_window_secs: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AccountThrottleSettings {
    failover: bool,
    cooldown_secs: u64,
    rate_limit_cooldown_secs: u64,
    min_hits: u32,
    retry_delay_ms: u64,
    hit_window_secs: u64,
}

/// 多凭据 Token 管理器
///
/// 支持多个凭据的管理，实现固定优先级 + 故障转移策略
/// 故障统计基于 API 调用结果，而非 Token 刷新结果
pub struct MultiTokenManager {
    config: Config,
    /// 全局代理（运行时可修改）
    proxy: Mutex<Option<ProxyConfig>>,
    /// 凭据条目列表
    entries: Mutex<Vec<CredentialEntry>>,
    /// 当前活动凭据 ID
    current_id: Mutex<u64>,
    /// 下一个待分配凭据 ID。进程内单调递增，避免删除账号后新账号复用旧 ID，
    /// 从而继承旧账号按 credential_id 聚合的 trace/usage 历史。
    next_id: AtomicU64,
    /// Token 刷新锁，确保同一时间只有一个刷新操作
    refresh_lock: TokioMutex<()>,
    /// 凭据文件路径（用于回写）
    credentials_path: Option<PathBuf>,
    /// 凭据文件写入锁。`persist_credentials` 用整文件覆写，并发调用会互相踩踏，
    /// 故用此锁串行化所有写盘操作（批量导入等场景会并发触发）。
    persist_lock: Mutex<()>,
    /// 是否为多凭据格式（数组格式才回写；通过 add_credential 动态升级为 true）
    is_multiple_format: AtomicBool,
    /// 负载均衡模式（运行时可修改）
    load_balancing_mode: Mutex<String>,
    /// 反转优先级（运行时可修改）：true 时 priority 数值越大越优先
    invert_priority: AtomicBool,
    /// 代理健康检查后自动轮换凭据代理（运行时可修改）
    proxy_auto_rotate_enabled: AtomicBool,
    /// 无可用代理时回退直连（运行时可修改）
    proxy_direct_fallback_enabled: AtomicBool,
    /// 分组级调度覆盖（分组名 → 覆盖项），由 GroupManager 同步
    group_dispatch: Mutex<HashMap<String, GroupDispatchOverride>>,
    /// 代理均衡模式（运行时可修改）
    proxy_balancing_mode: Mutex<String>,
    /// 账号级 429 风控故障转移开关（运行时可修改）
    account_throttle_failover: AtomicBool,
    /// 账号级风控冷却时长（秒，运行时可修改）
    account_throttle_cooldown_secs: AtomicU64,
    /// 账号级速率类 429 冷却时长（秒，运行时可修改）
    account_rate_limit_cooldown_secs: AtomicU64,
    /// 账号级 429 冷却前需要的命中次数（运行时可修改）
    account_throttle_min_hits: AtomicU32,
    /// 账号级 429 未达阈值时原号重试前的退避毫秒数（运行时可修改）
    account_throttle_retry_delay_ms: AtomicU64,
    /// 账号级 429 命中计数窗口秒数（运行时可修改）
    account_throttle_hit_window_secs: AtomicU64,
    /// 规范化后的自定义封禁关键词（小写、去空白、去空串，运行时可修改）
    suspended_ban_keywords: Mutex<Vec<String>>,
    /// 封禁识别开关（运行时可修改）
    suspended_detection_enabled: AtomicBool,
    /// 受控自愈开关（运行时可修改）
    self_heal_enabled: AtomicBool,
    /// 同一凭据两次自愈之间的最小间隔秒数（运行时可修改）
    self_heal_min_interval_secs: AtomicU64,
    /// 连续自愈最大轮数，0 表示不限（运行时可修改）
    self_heal_max_consecutive_rounds: AtomicU32,
    /// 非账号级 429 是否在网关内重试（运行时可修改）
    model_api_429_retry_enabled: AtomicBool,
    /// 上游超时（连接、读、总），运行时可修改
    upstream_timeouts: Mutex<UpstreamTimeouts>,
    /// 上游超时版本号：每次修改递增，provider 据此丢弃旧的 HTTP Client
    upstream_timeouts_generation: AtomicU64,
    /// 月度额度重置后自动恢复 QuotaExceeded 凭据（运行时可修改）
    quota_reset_recovery_enabled: AtomicBool,
    /// 工具兼容模式（运行时可通过 Admin API 热切换）
    tool_compatibility_mode: Mutex<ToolCompatibilityMode>,
    /// 普通 429 重试策略模式（运行时可修改）
    retry_mode: Mutex<RetryMode>,
    /// 普通 429 自定义策略（运行时可修改）
    retry_policy: Mutex<Option<RetryPolicy>>,
    /// 最近一次统计持久化时间（用于 debounce）
    last_stats_save_at: Mutex<Option<Instant>>,
    /// 统计数据是否有未落盘更新
    stats_dirty: AtomicBool,
    /// 会话 → 凭据 粘性绑定表
    session_affinity: SessionAffinity,
    /// 逐凭据模型列表缓存（模型感知路由）
    model_cache: Mutex<ModelCache>,
}

/// 单个凭据的模型列表缓存条目
struct ModelCacheEntry {
    /// 小写后的模型 ID 集合
    models: HashSet<String>,
    refreshed_at: Instant,
}

/// 逐凭据模型列表缓存。
///
/// `known` 是所有缓存条目的模型并集：请求模型不在并集内时（例如 `auto` 或上游列表
/// 未列出的别名），缓存不足以判定，按 Unknown 处理，避免把所有凭据都误判为不支持。
#[derive(Default)]
struct ModelCache {
    entries: HashMap<u64, ModelCacheEntry>,
    known: HashSet<String>,
}

impl ModelCache {
    fn rebuild_known(&mut self) {
        self.known = self
            .entries
            .values()
            .flat_map(|e| e.models.iter().cloned())
            .collect();
    }

    fn insert(&mut self, id: u64, models: HashSet<String>) {
        self.entries.insert(
            id,
            ModelCacheEntry {
                models,
                refreshed_at: Instant::now(),
            },
        );
        self.rebuild_known();
    }

    fn remove(&mut self, id: u64) {
        if self.entries.remove(&id).is_some() {
            self.rebuild_known();
        }
    }

    fn support(&self, id: u64, model: Option<&str>) -> CachedModelSupport {
        let Some(model) = model else {
            return CachedModelSupport::Unknown;
        };
        let Some(entry) = self.entries.get(&id) else {
            return CachedModelSupport::Unknown;
        };
        let model = model.trim().to_ascii_lowercase();
        if entry.models.contains(&model) {
            CachedModelSupport::Confirmed
        } else if self.known.contains(&model) {
            CachedModelSupport::Unsupported
        } else {
            CachedModelSupport::Unknown
        }
    }
}

/// 凭据模型缓存对某个请求模型的判定
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachedModelSupport {
    /// 该凭据的模型列表包含请求模型
    Confirmed,
    /// 缓存缺失或不足以判定，回退到订阅等级判断
    Unknown,
    /// 该凭据的模型列表不含请求模型，而其它凭据的列表含有
    Unsupported,
}

/// 模型缓存后台刷新的并发上限
const MODEL_CACHE_REFRESH_CONCURRENCY: usize = 4;
/// 单个凭据模型列表拉取超时
const MODEL_CACHE_FETCH_TIMEOUT: StdDuration = StdDuration::from_secs(15);

/// 每个凭据最大 API 调用失败次数
const MAX_FAILURES_PER_CREDENTIAL: u32 = 3;
/// `acquire_context` 换凭据尝试次数硬上限。
///
/// 预算基数 = 可用凭据数 × MAX_FAILURES_PER_CREDENTIAL，但必须封顶：凭据很多时，
/// 每次循环里挑到的凭据都可能触发一次 `try_ensure_token` 网络往返（token 刷新），
/// 无界循环会把首字延迟按凭据数线性放大。取较小值，让获取上下文快速失败而非硬耗。
const MAX_ACQUIRE_ATTEMPTS: usize = 6;
/// 统计数据持久化防抖间隔
const STATS_SAVE_DEBOUNCE: StdDuration = StdDuration::from_secs(30);

/// API 调用上下文
///
/// 绑定特定凭据的调用上下文，确保 token、credentials 和 id 的一致性
/// 用于解决并发调用时 current_id 竞态问题
#[derive(Clone)]
pub struct CallContext {
    /// 凭据 ID（用于 report_success/report_failure）
    pub id: u64,
    /// 凭据信息（用于构建请求头）
    pub credentials: KiroCredentials,
    /// 访问 Token
    pub token: String,
}

/// in-flight 计数的 RAII 守卫（least_conn 负载均衡用）。
///
/// 由 provider 在 `acquire_context` 成功交出凭据后、用其持有的 `Arc<MultiTokenManager>`
/// 构造（此时该凭据 `in_flight` 已 +1）。Drop 时对同一凭据 `in_flight -= 1`（饱和减）。
/// 覆盖请求的所有结束路径：正常返回、continue、bail!、`?` 早退、以及 panic 展开——
/// 只要 guard 离开作用域即归还在途计数，无需在各退出点手动减计数。
pub struct InFlightGuard {
    manager: std::sync::Arc<MultiTokenManager>,
    id: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let mut entries = self.manager.entries.lock();
        if let Some(e) = entries.iter_mut().find(|e| e.id == self.id) {
            e.in_flight = e.in_flight.saturating_sub(1);
        }
    }
}

/// 判断某账号的分组集合是否匹配请求所属分组（严格隔离）
///
/// - `group = None`：Key 未绑定分组（含 master apiKey），匹配所有账号。
/// - `group = Some(g)`：仅匹配 `cred_groups` 包含 `g` 的账号。
fn group_matches(cred_groups: &[String], group: Option<&str>) -> bool {
    match group {
        None => true,
        Some(g) => cred_groups.iter().any(|cg| cg == g),
    }
}

/// 判断凭据能否服务该请求（分组 + 模型）。
///
/// 模型判定优先使用逐凭据模型缓存：Confirmed 放行、Unsupported 拒绝；
/// 缓存为 Unknown 时回退到订阅等级判断（FREE 订阅不支持 Opus）。
fn credential_matches_request(
    credentials: &KiroCredentials,
    support: CachedModelSupport,
    model: Option<&str>,
    group: Option<&str>,
) -> bool {
    if !group_matches(&credentials.groups, group) {
        return false;
    }
    match support {
        CachedModelSupport::Confirmed => true,
        CachedModelSupport::Unsupported => false,
        CachedModelSupport::Unknown => {
            let is_opus = model
                .map(|m| m.to_ascii_lowercase().contains("opus"))
                .unwrap_or(false);
            !is_opus || credentials.supports_opus()
        }
    }
}

/// RPM 滑动窗口长度：60 秒。
const RPM_WINDOW: StdDuration = StdDuration::from_secs(60);

/// 统计 entry 在 [now-60s, now] 窗口内的请求条数（只读，不修改队列）。
///
/// 即使一段时间未 record_request、队列里残留过期项，这里也只统计窗口内的，
/// 不会误判超限。
fn rpm_window_count(entry: &CredentialEntry, now: Instant) -> u32 {
    // 进程启动不足 60s 时 now-60s 下溢，checked_sub 返回 None，此时全部计入（保守正确）
    let cutoff = now.checked_sub(RPM_WINDOW);
    entry
        .recent_requests
        .iter()
        .filter(|&&t| cutoff.map(|c| t > c).unwrap_or(true))
        .count() as u32
}

/// 该账号是否已达 RPM 上限。`rpm_limit == 0` 视为不限速，永远返回 false；
/// 窗口内条数 >= rpm_limit 即达限（恰好等于上限也算超）。
fn is_rpm_exceeded(entry: &CredentialEntry, now: Instant) -> bool {
    let limit = entry.credentials.rpm_limit;
    if limit == 0 {
        return false; // 不限速
    }
    rpm_window_count(entry, now) >= limit
}

/// 该账号还要等多少秒，RPM 窗口内的请求数才会降到上限以下（向上取整，至少 1 秒）。
/// 未设上限或未打满时返回 None。
fn rpm_retry_after_secs(entry: &CredentialEntry, now: Instant) -> Option<u64> {
    let limit = entry.credentials.rpm_limit as usize;
    if limit == 0 {
        return None;
    }
    let cutoff = now.checked_sub(RPM_WINDOW);
    let mut fresh: Vec<Instant> = entry
        .recent_requests
        .iter()
        .copied()
        .filter(|&t| cutoff.map(|c| t > c).unwrap_or(true))
        .collect();
    if fresh.len() < limit {
        return None;
    }
    fresh.sort();
    // 运行时调低上限后窗口里可能多于上限：要等到第 (len - limit + 1) 条过期
    let pivot = fresh[fresh.len() - limit];
    let wait = (pivot + RPM_WINDOW).saturating_duration_since(now);
    Some(
        wait.as_secs()
            .saturating_add(u64::from(wait.subsec_nanos() > 0))
            .max(1),
    )
}

/// 规范化自定义封禁关键词：去首尾空白、转小写、丢弃空串和重复项。
/// 上游 HTTP 超时设置（秒）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpstreamTimeouts {
    pub connect_secs: u64,
    pub read_secs: u64,
    /// 0 表示不设整体超时
    pub total_secs: u64,
}

/// 自愈与封禁识别配置快照
#[derive(Debug, Clone)]
pub struct SelfHealSettings {
    pub suspended_detection_enabled: bool,
    pub suspended_ban_keywords: Vec<String>,
    pub enabled: bool,
    pub min_interval_secs: u64,
    pub max_consecutive_rounds: u32,
    /// 所有凭据当前的最大连续自愈轮数（只读观测）
    pub consecutive_rounds: u32,
    /// 所有凭据累计自愈次数（只读观测）
    pub total_count: u64,
}

fn normalize_ban_keywords(keywords: &[String]) -> Vec<String> {
    let mut normalized: Vec<String> = Vec::new();
    for keyword in keywords {
        let keyword = keyword.trim().to_ascii_lowercase();
        if !keyword.is_empty() && !normalized.contains(&keyword) {
            normalized.push(keyword);
        }
    }
    normalized
}

fn cooldown_remaining_ms(until: Option<Instant>, now: Instant) -> Option<u64> {
    until
        .and_then(|t| t.checked_duration_since(now))
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .filter(|ms| *ms > 0)
}

impl MultiTokenManager {
    /// 创建多凭据 Token 管理器
    ///
    /// # Arguments
    /// * `config` - 应用配置
    /// * `credentials` - 凭据列表
    /// * `proxy` - 可选的代理配置
    /// * `credentials_path` - 凭据文件路径（用于回写）
    /// * `is_multiple_format` - 是否为多凭据格式（数组格式才回写）
    pub fn new(
        config: Config,
        credentials: Vec<KiroCredentials>,
        proxy: Option<ProxyConfig>,
        credentials_path: Option<PathBuf>,
        is_multiple_format: bool,
    ) -> anyhow::Result<Self> {
        // 计算当前最大 ID，为没有 ID 的凭据分配新 ID
        let max_existing_id = credentials.iter().filter_map(|c| c.id).max().unwrap_or(0);
        // 离线去重会把被删凭据的最大 ID 写入 `.id-watermark`，避免新凭据复用旧 ID
        let reserved_id = credentials_path
            .as_deref()
            .map(super::credential_dedup::reserved_id)
            .transpose()?
            .unwrap_or(0);
        let mut next_id = max_existing_id
            .max(reserved_id)
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("凭据 ID 已耗尽"))?;
        let mut has_new_ids = false;
        let mut has_new_machine_ids = false;
        let config_ref = &config;

        let entries: Vec<CredentialEntry> = credentials
            .into_iter()
            .map(|mut cred| {
                cred.canonicalize_auth_method();
                let id = cred.id.unwrap_or_else(|| {
                    let id = next_id;
                    next_id += 1;
                    cred.id = Some(id);
                    has_new_ids = true;
                    id
                });
                if cred.fill_default_profile_arn() {
                    has_new_ids = true;
                }
                if cred.machine_id.is_none() {
                    cred.machine_id =
                        Some(machine_id::generate_from_credentials(&cred, config_ref));
                    has_new_machine_ids = true;
                }
                // 禁用原因以 CredentialEntry 为准，内存中的凭据对象不保留副本，
                // 写盘时由 `persist_credentials` 重新填入。
                let persisted_reason = cred.disabled_reason.take();
                CredentialEntry {
                    id,
                    credentials: cred.clone(),
                    failure_count: 0,
                    total_failure_count: 0,
                    refresh_failure_count: 0,
                    disabled: cred.disabled, // 从配置文件读取 disabled 状态
                    disabled_reason: if cred.disabled {
                        Some(DisabledReason::from_persisted(persisted_reason.as_deref()))
                    } else {
                        None
                    },
                    success_count: 0,
                    last_used_at: None,
                    throttled_until: None,
                    rate_limited_until: None,
                    in_flight: 0,
                    current_weight: 0,
                    recent_requests: VecDeque::new(),
                    account_throttle_hits: 0,
                    account_throttle_window_start: None,
                    self_heal_consecutive_rounds: 0,
                    self_heal_total_count: 0,
                    last_self_heal_at: None,
                }
            })
            .collect();

        // 校验 API Key 凭据配置完整性：authMethod=api_key 时必须提供 kiroApiKey
        let mut entries = entries;
        for entry in &mut entries {
            if entry.credentials.kiro_api_key.is_none()
                && entry
                    .credentials
                    .auth_method
                    .as_deref()
                    .map(|m| m.eq_ignore_ascii_case("api_key") || m.eq_ignore_ascii_case("apikey"))
                    .unwrap_or(false)
            {
                tracing::warn!(
                    "凭据 #{} 配置了 authMethod=api_key 但缺少 kiroApiKey 字段，已自动禁用",
                    entry.id
                );
                entry.disabled = true;
                entry.disabled_reason = Some(DisabledReason::InvalidConfig);
            }
        }

        // 检测重复 ID
        let mut seen_ids = std::collections::HashSet::new();
        let mut duplicate_ids = Vec::new();
        for entry in &entries {
            if !seen_ids.insert(entry.id) {
                duplicate_ids.push(entry.id);
            }
        }
        if !duplicate_ids.is_empty() {
            anyhow::bail!("检测到重复的凭据 ID: {:?}", duplicate_ids);
        }

        // 选择初始凭据：优先级最高（priority 最小）的可用凭据，无可用凭据时为 0
        let initial_id = entries
            .iter()
            .filter(|e| !e.disabled)
            .min_by_key(|e| priority_key(e.credentials.priority, config.invert_priority))
            .map(|e| e.id)
            .unwrap_or(0);

        let load_balancing_mode = config.load_balancing_mode.clone();
        let invert_priority = config.invert_priority;
        let proxy_auto_rotate_enabled = config.proxy_auto_rotate_enabled;
        let proxy_direct_fallback_enabled = config.proxy_direct_fallback_enabled;
        let proxy_balancing_mode = config.proxy_balancing_mode.clone();
        let throttle_failover = config.account_throttle_failover;
        let throttle_cooldown_secs = config.account_throttle_cooldown_secs;
        let rate_limit_cooldown_secs = config.account_rate_limit_cooldown_secs;
        let throttle_min_hits = config.account_throttle_min_hits;
        let throttle_retry_delay_ms = config.account_throttle_retry_delay_ms;
        let throttle_hit_window_secs = config.account_throttle_hit_window_secs;
        let suspended_ban_keywords = normalize_ban_keywords(&config.suspended_ban_keywords);
        let suspended_detection_enabled = config.suspended_detection_enabled;
        let self_heal_enabled = config.self_heal_enabled;
        let self_heal_min_interval_secs = config.self_heal_min_interval_secs;
        let self_heal_max_consecutive_rounds = config.self_heal_max_consecutive_rounds;
        let model_api_429_retry_enabled = config.model_api_429_retry_enabled;
        let upstream_timeouts = UpstreamTimeouts {
            connect_secs: config.upstream_connect_timeout_secs,
            read_secs: config.upstream_read_timeout_secs,
            total_secs: config.upstream_total_timeout_secs,
        };
        let quota_reset_recovery_enabled = config.quota_reset_recovery_enabled;
        let tool_compatibility_mode = config.tool_compatibility_mode;
        let retry_mode = config.retry_mode;
        let retry_policy = config.retry_policy.clone();
        let session_affinity = SessionAffinity::new(
            config.session_affinity_enabled,
            config.session_affinity_ttl_secs,
        );
        let manager = Self {
            config,
            proxy: Mutex::new(proxy),
            entries: Mutex::new(entries),
            current_id: Mutex::new(initial_id),
            next_id: AtomicU64::new(next_id),
            refresh_lock: TokioMutex::new(()),
            credentials_path,
            persist_lock: Mutex::new(()),
            is_multiple_format: AtomicBool::new(is_multiple_format),
            load_balancing_mode: Mutex::new(load_balancing_mode),
            invert_priority: AtomicBool::new(invert_priority),
            proxy_auto_rotate_enabled: AtomicBool::new(proxy_auto_rotate_enabled),
            proxy_direct_fallback_enabled: AtomicBool::new(proxy_direct_fallback_enabled),
            group_dispatch: Mutex::new(HashMap::new()),
            proxy_balancing_mode: Mutex::new(proxy_balancing_mode),
            account_throttle_failover: AtomicBool::new(throttle_failover),
            account_throttle_cooldown_secs: AtomicU64::new(throttle_cooldown_secs),
            account_rate_limit_cooldown_secs: AtomicU64::new(rate_limit_cooldown_secs),
            account_throttle_min_hits: AtomicU32::new(throttle_min_hits),
            account_throttle_retry_delay_ms: AtomicU64::new(throttle_retry_delay_ms),
            account_throttle_hit_window_secs: AtomicU64::new(throttle_hit_window_secs),
            suspended_ban_keywords: Mutex::new(suspended_ban_keywords),
            suspended_detection_enabled: AtomicBool::new(suspended_detection_enabled),
            self_heal_enabled: AtomicBool::new(self_heal_enabled),
            self_heal_min_interval_secs: AtomicU64::new(self_heal_min_interval_secs),
            self_heal_max_consecutive_rounds: AtomicU32::new(self_heal_max_consecutive_rounds),
            model_api_429_retry_enabled: AtomicBool::new(model_api_429_retry_enabled),
            upstream_timeouts: Mutex::new(upstream_timeouts),
            upstream_timeouts_generation: AtomicU64::new(0),
            quota_reset_recovery_enabled: AtomicBool::new(quota_reset_recovery_enabled),
            tool_compatibility_mode: Mutex::new(tool_compatibility_mode),
            retry_mode: Mutex::new(retry_mode),
            retry_policy: Mutex::new(retry_policy),
            last_stats_save_at: Mutex::new(None),
            stats_dirty: AtomicBool::new(false),
            session_affinity,
            model_cache: Mutex::new(ModelCache::default()),
        };

        // 单凭据格式自动迁移：升级为数组格式，确保 token rotation 能写盘
        // 触发条件：原文件是单对象格式 && 存在凭据 && 有文件路径
        if !is_multiple_format
            && !manager.entries.lock().is_empty()
            && manager.credentials_path.is_some()
        {
            manager.is_multiple_format.store(true, Ordering::Relaxed);
            if let Err(e) = manager.persist_credentials() {
                tracing::warn!("单凭据格式迁移到数组格式失败: {}", e);
            } else {
                tracing::info!(
                    "已将凭据文件从单对象格式迁移到数组格式，token rotation 将正确持久化"
                );
            }
        }

        // 如果有新分配的 ID 或新生成的 machineId，立即持久化到配置文件
        if has_new_ids || has_new_machine_ids {
            if let Err(e) = manager.persist_credentials() {
                tracing::warn!("补全凭据 ID/machineId 后持久化失败: {}", e);
            } else {
                tracing::info!("已补全凭据 ID/machineId 并写回配置文件");
            }
        }

        // 加载持久化的统计数据（success_count, last_used_at）
        manager.load_stats();

        Ok(manager)
    }

    /// 获取配置的引用
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// 获取全局代理配置的克隆（可安全跨锁使用）
    pub fn proxy(&self) -> Option<ProxyConfig> {
        self.proxy.lock().clone()
    }

    /// 设置全局代理配置（运行时修改，可传 None 清除）
    pub fn set_global_proxy(&self, proxy: Option<ProxyConfig>) {
        *self.proxy.lock() = proxy;
    }

    /// 获取凭据总数
    pub fn total_count(&self) -> usize {
        self.entries.lock().len()
    }

    /// 判断给定凭据 id 是否仍存在于当前 entries（未被删除）。
    ///
    /// 供 provider 惰性清理进程内按 id 累积的辅助集合（如 profileArn 解析去重集），
    /// 剔除已删除凭据留下的死 id。
    pub fn credential_exists(&self, id: u64) -> bool {
        self.entries.lock().iter().any(|e| e.id == id)
    }

    /// 获取指定分组的凭据总数（group=None 时返回全部凭据数）
    ///
    /// 用于按分组计算 failover 重试预算，避免小分组按全局账号数获得过多无效重试。
    pub fn total_count_in_group(&self, group: Option<&str>) -> usize {
        self.entries
            .lock()
            .iter()
            .filter(|e| group_matches(&e.credentials.groups, group))
            .count()
    }

    /// 获取可用凭据数量
    pub fn available_count(&self) -> usize {
        let now = Instant::now();
        self.entries
            .lock()
            .iter()
            .filter(|e| {
                !e.disabled
                    && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                    && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
            })
            .count()
    }

    /// 获取指定分组内「当前可用」的凭据数（未禁用、未处于冷却）。
    ///
    /// 用作重试预算基数：`total_count_in_group` 会把 disabled/throttled 的凭据也算进去，
    /// 导致删除/禁用凭据后预算仍按历史峰值膨胀，进而在首字路径上叠加更多无效重试与
    /// token 刷新往返（首字延迟阶梯性增长的主因）。预算按真实可用数计算，删凭据后立即回落。
    /// group=None 时等于 `available_count`。
    pub fn available_count_in_group(&self, group: Option<&str>) -> usize {
        let now = Instant::now();
        self.entries
            .lock()
            .iter()
            .filter(|e| {
                !e.disabled
                    && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                    && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
                    && group_matches(&e.credentials.groups, group)
            })
            .count()
    }

    /// 根据负载均衡模式选择下一个凭据
    ///
    /// - priority 模式：选择优先级最高（priority 最小）的可用凭据
    /// - balanced 模式：均衡选择可用凭据（成功次数最少优先）
    /// - least_conn 模式：选择当前在途请求数最少的可用凭据
    ///
    /// # 参数
    /// - `model`: 可选的模型名称，用于过滤支持该模型的凭据（如 opus 模型需要付费订阅）
    #[cfg_attr(not(test), allow(dead_code))]
    fn select_next_credential(
        &self,
        model: Option<&str>,
        group: Option<&str>,
    ) -> Option<(u64, KiroCredentials)> {
        self.select_next_credential_excluding(model, group, &HashSet::new())
    }

    fn select_next_credential_excluding(
        &self,
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
    ) -> Option<(u64, KiroCredentials)> {
        let (mode, invert) = self.resolve_dispatch(group);
        let mut entries = self.entries.lock();
        let now = Instant::now();

        // 过滤可用凭据（记录下标，balanced 需要回写 current_weight）
        let available: Vec<usize> = entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                if excluded_ids.contains(&e.id) {
                    return false;
                }
                if e.disabled {
                    return false;
                }
                // 临时冷却中（账号级 429 风控）：跳过
                if e.throttled_until.map(|t| t > now).unwrap_or(false) {
                    return false;
                }
                // 普通 429 策略冷却中：跳过
                if e.rate_limited_until.map(|t| t > now).unwrap_or(false) {
                    return false;
                }
                // 模型/分组隔离：请求模型必须由该账号支持，且账号必须匹配请求分组
                if !self.entry_matches_request(e, model, group) {
                    return false;
                }
                // RPM 滑动窗口：本账号最近 60s 请求数已达上限，跳过（与 throttled 同范式）
                if is_rpm_exceeded(e, now) {
                    return false;
                }
                true
            })
            .map(|(idx, _)| idx)
            .collect();

        if available.is_empty() {
            return None;
        }

        match mode.as_str() {
            "balanced" => {
                // 并发避让 + 平滑加权轮询（SWRR）：
                // 1. 只保留在途请求数最少的那批候选，避免把请求压到正忙的账号上；
                // 2. 在这批候选里按负载因子做平滑加权轮询，长期请求占比与负载因子成正比。
                let min_in_flight = available
                    .iter()
                    .map(|&i| entries[i].in_flight)
                    .min()
                    .unwrap_or(0);
                let candidates: Vec<usize> = available
                    .into_iter()
                    .filter(|&i| entries[i].in_flight == min_in_flight)
                    .collect();
                let total_weight: i64 = candidates
                    .iter()
                    .map(|&i| entries[i].credentials.effective_load_factor() as i64)
                    .sum();
                for &i in &candidates {
                    let w = entries[i].credentials.effective_load_factor() as i64;
                    entries[i].current_weight += w;
                }
                let chosen = candidates.iter().copied().max_by(|&a, &b| {
                    let ea = &entries[a];
                    let eb = &entries[b];
                    ea.current_weight
                        .cmp(&eb.current_weight)
                        // 平局：已确认支持该模型者优先
                        .then_with(|| {
                            let sa = self.cached_model_support(ea.id, model)
                                == CachedModelSupport::Confirmed;
                            let sb = self.cached_model_support(eb.id, model)
                                == CachedModelSupport::Confirmed;
                            sa.cmp(&sb)
                        })
                        // 再平：优先级高者优先（max_by 取最大，故反向比较）
                        .then_with(|| {
                            priority_key(eb.credentials.priority, invert)
                                .cmp(&priority_key(ea.credentials.priority, invert))
                        })
                        // 再平：ID 小者优先
                        .then_with(|| eb.id.cmp(&ea.id))
                })?;
                entries[chosen].current_weight -= total_weight;
                let entry = &entries[chosen];
                Some((entry.id, entry.credentials.clone()))
            }
            "least_conn" => {
                // Least-Connections 策略：选择当前在途请求数最少的凭据。
                // 直接反映瞬时压力，天然避免惊群与「反复选中→反复 429」死循环。
                // 平局按优先级（数字小者优先），再平按累计成功数（在空闲均势下更均衡）。
                let entry = available
                    .iter()
                    .map(|&i| &entries[i])
                    .min_by_key(|e| {
                        (
                            e.in_flight,
                            priority_key(e.credentials.priority, invert),
                            e.success_count,
                        )
                    })?;

                Some((entry.id, entry.credentials.clone()))
            }
            _ => {
                // priority 模式（默认）：选择优先级最高的
                let entry = available
                    .iter()
                    .map(|&i| &entries[i])
                    .min_by_key(|e| priority_key(e.credentials.priority, invert))?;
                Some((entry.id, entry.credentials.clone()))
            }
        }
    }

    /// 解析某分组实际生效的调度模式与优先级方向（分组覆盖优先，缺省回退全局）
    fn resolve_dispatch(&self, group: Option<&str>) -> (String, bool) {
        let global_mode = self.load_balancing_mode.lock().clone();
        let global_invert = self.invert_priority.load(Ordering::Relaxed);
        let Some(name) = group.filter(|g| !g.is_empty()) else {
            return (global_mode, global_invert);
        };
        let overrides = self.group_dispatch.lock();
        match overrides.get(name) {
            Some(o) => (
                o.load_balancing_mode.clone().unwrap_or(global_mode),
                o.invert_priority.unwrap_or(global_invert),
            ),
            None => (global_mode, global_invert),
        }
    }

    /// 全量替换分组级调度覆盖（由 Admin 层在启动和分组变更时同步）
    pub fn set_group_dispatch_overrides(&self, overrides: HashMap<String, GroupDispatchOverride>) {
        *self.group_dispatch.lock() = overrides
            .into_iter()
            .filter(|(_, o)| o.load_balancing_mode.is_some() || o.invert_priority.is_some())
            .collect();
    }

    /// 当前全局是否反转优先级
    pub fn invert_priority(&self) -> bool {
        self.invert_priority.load(Ordering::Relaxed)
    }

    /// 设置全局反转优先级并持久化（失败回滚）
    pub fn set_invert_priority(&self, invert: bool) -> anyhow::Result<()> {
        let previous = self.invert_priority.swap(invert, Ordering::Relaxed);
        if previous == invert {
            return Ok(());
        }
        if let Err(err) = self.persist_config_field(|c| c.invert_priority = invert) {
            self.invert_priority.store(previous, Ordering::Relaxed);
            return Err(err);
        }
        self.select_highest_priority();
        tracing::info!("反转优先级已设置为: {}", invert);
        Ok(())
    }

    /// 代理故障转移配置：(自动轮换, 直连回退)
    pub fn get_proxy_failover_config(&self) -> (bool, bool) {
        (
            self.proxy_auto_rotate_enabled.load(Ordering::Relaxed),
            self.proxy_direct_fallback_enabled.load(Ordering::Relaxed),
        )
    }

    /// 设置代理故障转移配置并持久化（失败回滚）
    pub fn set_proxy_failover_config(
        &self,
        auto_rotate: Option<bool>,
        direct_fallback: Option<bool>,
    ) -> anyhow::Result<()> {
        let previous = self.get_proxy_failover_config();
        let next = (
            auto_rotate.unwrap_or(previous.0),
            direct_fallback.unwrap_or(previous.1),
        );
        if next == previous {
            return Ok(());
        }
        self.proxy_auto_rotate_enabled.store(next.0, Ordering::Relaxed);
        self.proxy_direct_fallback_enabled
            .store(next.1, Ordering::Relaxed);
        if let Err(err) = self.persist_config_field(|c| {
            c.proxy_auto_rotate_enabled = next.0;
            c.proxy_direct_fallback_enabled = next.1;
        }) {
            self.proxy_auto_rotate_enabled
                .store(previous.0, Ordering::Relaxed);
            self.proxy_direct_fallback_enabled
                .store(previous.1, Ordering::Relaxed);
            return Err(err);
        }
        tracing::info!(
            "代理故障转移配置已更新: autoRotate={}, directFallback={}",
            next.0,
            next.1
        );
        Ok(())
    }

    /// 凭据代理快照：(id, 是否禁用, proxy_url, 是否自动分配)
    pub fn credential_proxy_snapshot(&self) -> Vec<(u64, bool, Option<String>, bool)> {
        self.entries
            .lock()
            .iter()
            .map(|e| {
                (
                    e.id,
                    e.disabled,
                    e.credentials.proxy_url.clone(),
                    e.credentials.proxy_auto_assigned,
                )
            })
            .collect()
    }

    /// 应用自动轮换结果：写入新代理地址并标记为自动分配，然后持久化。
    /// `expected` 为生成更新时读取到的旧 proxy_url，若期间被修改则跳过该凭据。
    pub fn apply_proxy_rotation(
        &self,
        updates: &[(u64, Option<String>, String)],
    ) -> anyhow::Result<usize> {
        let mut changed = 0usize;
        {
            let mut entries = self.entries.lock();
            for (id, expected, target) in updates {
                let Some(entry) = entries.iter_mut().find(|e| e.id == *id) else {
                    continue;
                };
                if entry.disabled || &entry.credentials.proxy_url != expected {
                    continue;
                }
                entry.credentials.proxy_url = Some(target.clone());
                entry.credentials.proxy_username = None;
                entry.credentials.proxy_password = None;
                entry.credentials.proxy_auto_assigned = true;
                changed += 1;
            }
        }
        if changed > 0 {
            self.persist_credentials()?;
        }
        Ok(changed)
    }

    /// 通用配置字段持久化：重新加载 config.json，修改后写回
    fn persist_config_field(&self, apply: impl FnOnce(&mut Config)) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，修改仅在当前进程生效");
                return Ok(());
            }
        };
        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        apply(&mut config);
        config
            .save()
            .with_context(|| format!("持久化配置失败: {}", config_path.display()))?;
        Ok(())
    }

    /// 设置凭据负载因子（balanced 模式的 SWRR 权重，0 视为 10）
    pub fn set_load_factor(&self, id: u64, load_factor: u32) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            entry.credentials.load_factor = load_factor;
            // 权重改变后重置累积值，避免旧权重残留造成短期偏斜
            for e in entries.iter_mut() {
                e.current_weight = 0;
            }
        }
        self.persist_credentials()?;
        Ok(())
    }

    pub fn has_available_excluding(
        &self,
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
    ) -> bool {
        let now = Instant::now();
        self.entries.lock().iter().any(|e| {
            !excluded_ids.contains(&e.id)
                && !e.disabled
                && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
                && self.entry_matches_request(e, model, group)
                && !is_rpm_exceeded(e, now)
        })
    }

    /// 凭据能否服务该请求（分组 + 模型缓存 + 订阅等级回退）。
    ///
    /// 调用方可能持有 `entries` 锁；本方法只额外获取 `model_cache` 锁。
    /// 锁顺序固定为 entries → model_cache，`model_cache` 持有期间不得再取 `entries`。
    fn entry_matches_request(
        &self,
        entry: &CredentialEntry,
        model: Option<&str>,
        group: Option<&str>,
    ) -> bool {
        let support = self.cached_model_support(entry.id, model);
        credential_matches_request(&entry.credentials, support, model, group)
    }

    /// 查询逐凭据模型缓存对请求模型的判定
    pub fn cached_model_support(&self, id: u64, model: Option<&str>) -> CachedModelSupport {
        self.model_cache.lock().support(id, model)
    }

    /// 把一次成功的 `ListAvailableModels` 结果写入模型缓存。
    ///
    /// 凭据已被删除时不写入，避免并发删除后残留条目。
    fn store_model_cache(&self, id: u64, response: &ListAvailableModelsResponse) {
        if !self.credential_exists(id) {
            return;
        }
        let models: HashSet<String> = response
            .models
            .iter()
            .map(|m| m.model_id.trim().to_ascii_lowercase())
            .filter(|m| !m.is_empty())
            .collect();
        if models.is_empty() {
            // 空列表多半是上游异常，保留旧缓存，不据此把凭据标为全部不支持
            return;
        }
        self.model_cache.lock().insert(id, models);
    }

    /// 模型缓存是否需要刷新（缺失或超过 TTL）
    fn model_cache_stale(&self, id: u64) -> bool {
        let ttl = StdDuration::from_secs(self.config.model_cache_ttl_secs.max(60));
        self.model_cache
            .lock()
            .entries
            .get(&id)
            .map(|e| e.refreshed_at.elapsed() >= ttl)
            .unwrap_or(true)
    }

    /// 拉取单个凭据的模型列表写入缓存（带超时）。失败时保留旧缓存。
    async fn refresh_model_cache_for(&self, id: u64) -> anyhow::Result<usize> {
        let response =
            tokio::time::timeout(MODEL_CACHE_FETCH_TIMEOUT, self.get_available_models_for(id))
                .await
                .map_err(|_| anyhow::anyhow!("凭据 #{} 拉取模型列表超时", id))??;
        Ok(response.models.len())
    }

    /// 刷新所有启用凭据中缓存缺失或过期的模型列表，并发受限。
    pub async fn refresh_stale_model_caches(&self) {
        use futures::StreamExt;

        let ids: Vec<u64> = self
            .entries
            .lock()
            .iter()
            .filter(|e| !e.disabled)
            .map(|e| e.id)
            .collect();
        let stale: Vec<u64> = ids
            .into_iter()
            .filter(|id| self.model_cache_stale(*id))
            .collect();
        if stale.is_empty() {
            return;
        }
        let results: Vec<(u64, anyhow::Result<usize>)> = futures::stream::iter(stale)
            .map(|id| async move { (id, self.refresh_model_cache_for(id).await) })
            .buffer_unordered(MODEL_CACHE_REFRESH_CONCURRENCY)
            .collect()
            .await;
        for (id, result) in results {
            match result {
                Ok(count) => tracing::debug!(credential_id = id, models = count, "模型缓存已刷新"),
                Err(e) => tracing::warn!(
                    credential_id = id,
                    error = %e,
                    "模型缓存刷新失败，暂按订阅等级判断"
                ),
            }
        }
    }

    /// 启动后台路由维护任务：周期刷新模型缓存、清理过期会话绑定。
    pub fn start_routing_maintenance(self: &std::sync::Arc<Self>) {
        let manager = std::sync::Arc::clone(self);
        tokio::spawn(async move {
            // 刷新周期取 TTL 的一半，至少 60 秒，保证条目在过期前被续上
            let period = StdDuration::from_secs((manager.config.model_cache_ttl_secs / 2).max(60));
            loop {
                manager.refresh_stale_model_caches().await;
                manager.session_affinity.evict_expired();
                tokio::time::sleep(period).await;
            }
        });
    }

    /// 在后台拉取单个凭据的模型列表，不阻塞调用方（新增凭据后调用）。
    pub fn warm_model_cache_for(self: &std::sync::Arc<Self>, id: u64) {
        let manager = std::sync::Arc::clone(self);
        tokio::spawn(async move {
            if let Err(e) = manager.refresh_model_cache_for(id).await {
                tracing::warn!(
                    credential_id = id,
                    error = %e,
                    "新增凭据模型缓存预热失败，暂按订阅等级判断"
                );
            }
        });
    }

    #[cfg(test)]
    fn set_model_cache_for_test(&self, id: u64, models: &[&str]) {
        let response = ListAvailableModelsResponse {
            models: models
                .iter()
                .map(|m| crate::kiro::model::available_models::UpstreamModel {
                    model_id: m.to_string(),
                    model_name: None,
                    description: None,
                    token_limits: None,
                })
                .collect(),
        };
        self.store_model_cache(id, &response);
    }

    /// 记录「该凭据成功服务了该会话」，供下一轮粘性命中。
    pub fn bind_session(&self, session: &str, credential_id: u64) {
        self.session_affinity.bind(session, credential_id);
    }

    /// 计入一次粘性判定结果（命中率统计）
    pub fn record_route(&self, route: &RouteDecision) {
        self.session_affinity.record(route.sticky_outcome);
    }

    pub fn session_affinity(&self) -> &SessionAffinity {
        &self.session_affinity
    }

    /// 粘性候选：会话有绑定且绑定凭据当前可用时返回该凭据，同时给出判定结果。
    fn sticky_candidate(
        &self,
        session: Option<&str>,
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
    ) -> (Option<(u64, KiroCredentials)>, RouteDecision) {
        let Some(session) = session.filter(|s| !s.is_empty()) else {
            return (None, RouteDecision::none());
        };
        if !self.session_affinity.is_enabled() {
            return (None, RouteDecision::none());
        }
        let Some(bound_id) = self.session_affinity.lookup(session) else {
            return (
                None,
                RouteDecision {
                    sticky_outcome: StickyOutcome::MissFirst,
                    previous_credential_id: None,
                },
            );
        };
        let entries = self.entries.lock();
        let now = Instant::now();
        let pick = entries
            .iter()
            .find(|e| e.id == bound_id)
            .filter(|e| {
                !excluded_ids.contains(&e.id)
                    && !e.disabled
                    && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                    && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
                    && !is_rpm_exceeded(e, now)
                    && self.entry_matches_request(e, model, group)
            })
            .map(|e| (e.id, e.credentials.clone()));
        let outcome = if pick.is_some() {
            StickyOutcome::Hit
        } else {
            StickyOutcome::MissUnavailable
        };
        (
            pick,
            RouteDecision {
                sticky_outcome: outcome,
                previous_credential_id: Some(bound_id),
            },
        )
    }

    /// 获取 API 调用上下文
    ///
    /// 返回绑定了 id、credentials 和 token 的调用上下文
    /// 确保整个 API 调用过程中使用一致的凭据信息
    ///
    /// 如果 Token 过期或即将过期，会自动刷新
    /// Token 刷新失败会累计到当前凭据，达到阈值后禁用并切换
    ///
    /// # 参数
    /// - `model`: 可选的模型名称，用于过滤支持该模型的凭据（如 opus 模型需要付费订阅）
    pub async fn acquire_context(
        &self,
        model: Option<&str>,
        group: Option<&str>,
    ) -> anyhow::Result<CallContext> {
        self.acquire_context_excluding(model, group, &HashSet::new())
            .await
    }

    pub async fn acquire_context_excluding(
        &self,
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
    ) -> anyhow::Result<CallContext> {
        self.acquire_context_routed(model, group, excluded_ids, None)
            .await
            .map(|(ctx, _)| ctx)
    }

    /// 获取 API 调用上下文，并按会话粘性优先选号。
    ///
    /// `session` 为会话标识（conversationId）。绑定凭据仍可用（未禁用、未冷却、RPM 未满、
    /// 支持该模型、在分组内、不在 `excluded_ids` 中）时直接沿用；否则回落到负载均衡。
    /// 粘性命中不改写 `current_id`，避免影响不带会话的请求。返回的 [`RouteDecision`]
    /// 供调用方记录命中率；绑定只应在上游调用成功后通过 [`Self::bind_session`] 写入。
    pub async fn acquire_context_routed(
        &self,
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
        session: Option<&str>,
    ) -> anyhow::Result<(CallContext, RouteDecision)> {
        // 预算按「当前可用」凭据数（排除 disabled/throttled）计算并封顶：
        // 用 total（含禁用/冷却）会在删除/禁用凭据后仍按历史峰值膨胀，叠加无效重试与
        // token 刷新往返，导致首字延迟阶梯性增长。total 仅保留用于错误信息展示。
        let total = self.total_count_in_group(group);
        let available = self.available_count_in_group(group);
        let max_attempts = (available * MAX_FAILURES_PER_CREDENTIAL as usize)
            .min(MAX_ACQUIRE_ATTEMPTS)
            .max(1);
        let mut attempt_count = 0;
        let mut route;

        loop {
            if attempt_count >= max_attempts {
                anyhow::bail!(
                    "所有凭据均无法获取有效 Token（可用: {}/{}）",
                    self.available_count(),
                    total
                );
            }

            let (sticky_pick, decision) = self.sticky_candidate(session, model, group, excluded_ids);
            route = decision;

            let (id, credentials) = if let Some(pick) = sticky_pick {
                pick
            } else {
                // priority 模式固定 current_id；balanced / least_conn 每次重新选择
                let re_select_each_request = self.resolve_dispatch(group).0.as_str() != "priority";

                // 非 priority 模式：每次请求都重新选择，不固定 current_id
                // priority 模式：优先使用 current_id 指向的凭据
                let current_hit = if re_select_each_request {
                    None
                } else {
                    let entries = self.entries.lock();
                    let current_id = *self.current_id.lock();
                    let now = Instant::now();
                    entries
                        .iter()
                        .find(|e| {
                            e.id == current_id
                                && !excluded_ids.contains(&e.id)
                                && !e.disabled
                                && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                                && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
                                && !is_rpm_exceeded(e, now)
                                && self.entry_matches_request(e, model, group)
                        })
                        .map(|e| (e.id, e.credentials.clone()))
                };

                if let Some(hit) = current_hit {
                    hit
                } else {
                    // 当前凭据不可用或 balanced 模式，根据负载均衡策略选择
                    let mut best =
                        self.select_next_credential_excluding(model, group, excluded_ids);

                    // 当前请求作用域没有可用凭据：受控自愈（开关、最小间隔、连续轮数上限）
                    if best.is_none() && self.try_self_heal(model, group) {
                        best = self.select_next_credential_excluding(model, group, excluded_ids);
                    }

                    if let Some((new_id, new_creds)) = best {
                        // 更新 current_id
                        let mut current_id = self.current_id.lock();
                        *current_id = new_id;
                        (new_id, new_creds)
                    } else {
                        let entries = self.entries.lock();
                        // 候选只因 RPM 打满而不可用时回 429 并带 Retry-After，标成本地限流，
                        // 让调用方和 trace 能与上游 429、凭据耗尽区分开。
                        if let Some(retry_after) =
                            self.local_rpm_retry_after(&entries, model, group, excluded_ids)
                        {
                            return Err(UpstreamRateLimitError::local_rpm_limit(retry_after).into());
                        }
                        // 注意：必须在 bail! 之前计算 available_count，
                        // 因为 available_count() 会尝试获取 entries 锁，
                        // 而此时我们已经持有该锁，会导致死锁
                        let available = entries.iter().filter(|e| !e.disabled).count();
                        anyhow::bail!("所有凭据均已禁用（{}/{}）", available, total);
                    }
                }
            };

            // 尝试获取/刷新 Token
            match self.try_ensure_token(id, &credentials).await {
                Ok(ctx) => {
                    // 仅在最终把凭据交给调用方时 +1（least_conn 在途计数）。
                    // 上面 token 重载的 continue 不会到达这里，故不会误增。
                    self.inc_in_flight(ctx.id);
                    return Ok((ctx, route));
                }
                Err(e) => {
                    let Some(has_available) = self.handle_token_refresh_error(id, e)? else {
                        // 从源文件加载到了轮换后的 Token，不计失败次数，直接重试。
                        continue;
                    };
                    attempt_count += 1;
                    if !has_available {
                        anyhow::bail!("所有凭据均已禁用（0/{}）", total);
                    }
                }
            }
        }
    }

    /// 其它条件都满足的候选全部被本地 RPM 拦下时，返回最早可重试秒数；
    /// 只要有一个候选不是因为 RPM 不可用（或根本没有候选），返回 None。
    fn local_rpm_retry_after(
        &self,
        entries: &[CredentialEntry],
        model: Option<&str>,
        group: Option<&str>,
        excluded_ids: &HashSet<u64>,
    ) -> Option<u64> {
        let now = Instant::now();
        let mut earliest: Option<u64> = None;
        for e in entries.iter().filter(|e| {
            !excluded_ids.contains(&e.id)
                && !e.disabled
                && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
                && self.entry_matches_request(e, model, group)
        }) {
            let wait = rpm_retry_after_secs(e, now)?;
            earliest = Some(earliest.map_or(wait, |w| w.min(wait)));
        }
        earliest
    }

    /// 获取指定凭据的调用上下文，用于 Admin 显式测试等不参与负载均衡的请求。
    pub async fn acquire_context_for_id(&self, id: u64) -> anyhow::Result<CallContext> {
        let credentials = {
            let entries = self.entries.lock();
            let entry = entries
                .iter()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            if entry.disabled {
                anyhow::bail!("凭据 #{} 已禁用", id);
            }
            entry.credentials.clone()
        };

        let ctx = self.try_ensure_token(id, &credentials).await?;
        self.inc_in_flight(ctx.id);
        Ok(ctx)
    }

    /// 分类并记录一次 Token 刷新错误。
    ///
    /// 上游 429 是临时流控，不代表凭据失效，因此直接保留类型化错误返回，绝不增加
    /// `refresh_failure_count`。`Ok(None)` 表示已从源文件加载到轮换后的 Token，调用方
    /// 应使用同一凭据立即重试；`Ok(Some(_))` 返回记录失败后是否仍有可用凭据。
    fn handle_token_refresh_error(
        &self,
        id: u64,
        error: anyhow::Error,
    ) -> anyhow::Result<Option<bool>> {
        if error.downcast_ref::<UpstreamRateLimitError>().is_some() {
            tracing::warn!("凭据 #{} Token 刷新被上游限流", id);
            return Err(error);
        }

        if error.downcast_ref::<RefreshTokenInvalidError>().is_some() {
            // 先尝试从源文件重新加载（适用于 IDE 退出后 token rotation 导致失效的场景）。
            if self.try_reload_credential_from_file(id) {
                return Ok(None);
            }
            tracing::warn!("凭据 #{} refreshToken 永久失效: {}", id, error);
            Ok(Some(self.report_refresh_token_invalid(id)))
        } else {
            tracing::warn!("凭据 #{} Token 刷新失败: {}", id, error);
            Ok(Some(self.report_refresh_failure(id)))
        }
    }

    /// 选择优先级最高的未禁用凭据作为当前凭据（内部方法）
    /// 纯粹按优先级选择，不排除当前凭据，用于优先级变更后立即生效
    fn select_highest_priority(&self) {
        let entries = self.entries.lock();
        let mut current_id = self.current_id.lock();

        // 选择优先级最高的未禁用凭据（不排除当前凭据）
        if let Some(best) = entries
            .iter()
            .filter(|e| !e.disabled)
            .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
        {
            if best.id != *current_id {
                tracing::info!(
                    "优先级变更后切换凭据: #{} -> #{}（优先级 {}）",
                    *current_id,
                    best.id,
                    best.credentials.priority
                );
                *current_id = best.id;
            }
        }
    }

    /// 尝试使用指定凭据获取有效 Token
    ///
    /// 使用双重检查锁定模式，确保同一时间只有一个刷新操作
    ///
    /// # Arguments
    /// * `id` - 凭据 ID，用于更新正确的条目
    /// * `credentials` - 凭据信息
    async fn try_ensure_token(
        &self,
        id: u64,
        credentials: &KiroCredentials,
    ) -> anyhow::Result<CallContext> {
        // API Key 凭据直接使用 kiro_api_key 作为 Bearer Token，无需刷新
        if credentials.is_api_key_credential() {
            let token = credentials
                .kiro_api_key
                .clone()
                .ok_or_else(|| anyhow::anyhow!("API Key 凭据缺少 kiroApiKey"))?;
            return Ok(CallContext {
                id,
                credentials: credentials.clone(),
                token,
            });
        }

        // 第一次检查（无锁）：快速判断是否需要刷新
        let needs_refresh = is_token_expired(credentials) || is_token_expiring_soon(credentials);

        let creds = if needs_refresh {
            // 获取刷新锁，确保同一时间只有一个刷新操作
            let _guard = self.refresh_lock.lock().await;

            // 第二次检查：获取锁后重新读取凭据，因为其他请求可能已经完成刷新
            let current_creds = {
                let entries = self.entries.lock();
                entries
                    .iter()
                    .find(|e| e.id == id)
                    .map(|e| e.credentials.clone())
                    .ok_or_else(|| anyhow::anyhow!("凭据 #{} 不存在", id))?
            };

            if is_token_expired(&current_creds) || is_token_expiring_soon(&current_creds) {
                // 确实需要刷新
                let global_proxy = self.proxy.lock().clone();
                let effective_proxy = current_creds.effective_proxy(global_proxy.as_ref());
                let new_creds =
                    refresh_token(&current_creds, &self.config, effective_proxy.as_ref()).await?;

                if is_token_expired(&new_creds) {
                    anyhow::bail!("刷新后的 Token 仍然无效或已过期");
                }

                // 更新凭据
                {
                    let mut entries = self.entries.lock();
                    if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                        entry.credentials = new_creds.clone();
                    }
                }

                // 回写凭据到文件（仅多凭据格式），失败只记录警告
                if let Err(e) = self.persist_credentials() {
                    tracing::warn!("Token 刷新后持久化失败（不影响本次请求）: {}", e);
                }

                new_creds
            } else {
                // 其他请求已经完成刷新，直接使用新凭据
                tracing::debug!("Token 已被其他请求刷新，跳过刷新");
                current_creds
            }
        } else {
            credentials.clone()
        };

        let token = creds
            .access_token
            .clone()
            .ok_or_else(|| anyhow::anyhow!("没有可用的 accessToken"))?;

        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                entry.refresh_failure_count = 0;
            }
        }

        Ok(CallContext {
            id,
            credentials: creds,
            token,
        })
    }

    /// 将凭据列表回写到源文件
    ///
    /// 仅在以下条件满足时回写：
    /// - 源文件是多凭据格式（数组）
    /// - credentials_path 已设置
    ///
    /// # Returns
    /// - `Ok(true)` - 成功写入文件
    /// - `Ok(false)` - 跳过写入（非多凭据格式或无路径配置）
    /// - `Err(_)` - 写入失败
    fn persist_credentials(&self) -> anyhow::Result<bool> {
        use anyhow::Context;

        // 仅多凭据格式才回写
        if !self.is_multiple_format.load(Ordering::Relaxed) {
            return Ok(false);
        }

        let path = match &self.credentials_path {
            Some(p) => p,
            None => return Ok(false),
        };

        // 持 persist_lock 覆盖「快照 + 序列化 + 写盘」整个临界区：并发 persist 严格串行，
        // 最后写盘者必在其临界区内重新快照到最新内存，杜绝陈旧快照覆盖已轮换的 token
        // （issue #23 根因）。entries.lock 仅在快照期短暂持有、不跨磁盘 I/O，故不阻塞请求路由。
        // 注：persist_lock 全仓仅此一处获取，且顺序恒为 persist_lock → entries.lock，无死锁。
        let _write_guard = self.persist_lock.lock();

        // 收集所有凭据（在 persist_lock 保护下拍快照，保证与随后的写盘原子）
        let credentials: Vec<KiroCredentials> = {
            let entries = self.entries.lock();
            entries
                .iter()
                .map(|e| {
                    let mut cred = e.credentials.clone();
                    cred.canonicalize_auth_method();
                    // 同步 disabled 状态到凭据对象
                    cred.disabled = e.disabled;
                    cred.disabled_reason = e
                        .disabled_reason
                        .filter(|_| e.disabled)
                        .and_then(DisabledReason::persisted)
                        .map(str::to_string);
                    cred
                })
                .collect()
        };

        // 序列化为 pretty JSON
        let json = serde_json::to_string_pretty(&credentials).context("序列化凭据失败")?;

        // 原子落盘：先写临时文件再 rename（同目录 rename 原子），避免崩溃 / 并发导致半截文件。
        let tmp = path.with_extension("json.tmp");
        let write_atomic = || -> std::io::Result<()> {
            std::fs::write(&tmp, &json)?;
            std::fs::rename(&tmp, path)
        };
        let write_result = if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(write_atomic)
        } else {
            write_atomic()
        };
        if let Err(e) = write_result {
            let _ = std::fs::remove_file(&tmp); // 清理可能残留的临时文件
            return Err(e).with_context(|| format!("回写凭据文件失败: {:?}", path));
        }

        tracing::debug!("已回写凭据到文件: {:?}", path);
        Ok(true)
    }

    /// 尝试从凭据文件重新加载指定凭据的 Token
    ///
    /// 当 refreshToken 失效 (invalid_grant) 时，检查源文件是否已被其他客户端更新
    /// （例如本地 IDE 退出时刷新了 Token，导致 token rotation）。
    /// 如果文件中存在不同的 refreshToken，更新内存凭据并返回 true。
    ///
    /// # 匹配规则（按优先级）
    /// 1. 文件中与内存凭据 `id` 相同的条目
    /// 2. 文件中与内存凭据 `email` 相同的条目
    /// 3. 文件与内存均只有一个凭据时，直接匹配
    ///
    /// # 更新范围
    /// 仅更新 token 相关字段（refreshToken / accessToken / expiresAt），
    /// 保留代理、region、machineId 等配置不变。
    fn try_reload_credential_from_file(&self, id: u64) -> bool {
        use crate::kiro::model::credentials::CredentialsConfig;

        let path = match self.credentials_path.as_ref() {
            Some(p) => p.clone(),
            None => return false,
        };

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => return false,
        };

        let file_config: CredentialsConfig = match serde_json::from_str(&content) {
            Ok(c) => c,
            Err(_) => return false,
        };

        let file_creds = file_config.into_sorted_credentials();
        if file_creds.is_empty() {
            return false;
        }

        // 先读取当前凭据的身份信息（不持有锁，避免死锁）
        let (current_cred_id, current_email, current_refresh_token, entries_len) = {
            let entries = self.entries.lock();
            match entries.iter().find(|e| e.id == id) {
                Some(entry) => (
                    entry.credentials.id,
                    entry.credentials.email.clone(),
                    entry.credentials.refresh_token.clone(),
                    entries.len(),
                ),
                None => return false,
            }
        };

        // 从文件中查找对应凭据
        let matched = file_creds
            .iter()
            .find(|fc| {
                if fc.id.is_some() && fc.id == current_cred_id {
                    return true;
                }
                if fc.email.is_some() && fc.email == current_email {
                    return true;
                }
                false
            })
            .or_else(|| {
                if file_creds.len() == 1 && entries_len == 1 {
                    file_creds.first()
                } else {
                    None
                }
            });

        let file_cred = match matched {
            Some(c) => c,
            None => return false,
        };

        // 文件中的 refreshToken 必须存在且与当前不同，才值得更新
        if file_cred.refresh_token.is_none() || file_cred.refresh_token == current_refresh_token {
            return false;
        }

        let new_refresh_token = file_cred.refresh_token.clone();
        let new_access_token = file_cred.access_token.clone();
        let new_expires_at = file_cred.expires_at.clone();

        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                entry.credentials.refresh_token = new_refresh_token;
                entry.credentials.access_token = new_access_token;
                entry.credentials.expires_at = new_expires_at;
                entry.disabled = false;
                entry.disabled_reason = None;
                entry.refresh_failure_count = 0;
                entry.failure_count = 0;
            }
        }

        tracing::info!(
            "凭据 #{} 从文件检测到新 refreshToken（疑似 IDE token rotation），已自动恢复，将重试",
            id
        );
        true
    }

    /// 获取缓存目录（凭据文件所在目录）
    pub fn cache_dir(&self) -> Option<PathBuf> {
        self.credentials_path.as_ref().and_then(|p| {
            p.parent().map(|d| {
                // 当传入相对路径如 "credentials.json"（无目录前缀）时 parent 为空串，
                // 直接 join 出来的子路径会落到 CWD，且 read_dir("") 会报错导致历史日志重建为 0。
                // 这里归一化为 "."，保证 join / read_dir 行为正确。
                if d.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    d.to_path_buf()
                }
            })
        })
    }

    /// 统计数据文件路径
    fn stats_path(&self) -> Option<PathBuf> {
        self.cache_dir().map(|d| d.join("kiro_stats.json"))
    }

    /// 从磁盘加载统计数据并应用到当前条目
    fn load_stats(&self) {
        let path = match self.stats_path() {
            Some(p) => p,
            None => return,
        };

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => return, // 首次运行时文件不存在
        };

        let stats: HashMap<String, StatsEntry> = match serde_json::from_str(&content) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!("解析统计缓存失败，将忽略: {}", e);
                return;
            }
        };

        let mut entries = self.entries.lock();
        for entry in entries.iter_mut() {
            if let Some(s) = stats.get(&entry.id.to_string()) {
                entry.success_count = s.success_count;
                entry.total_failure_count = s.total_failure_count;
                entry.last_used_at = s.last_used_at.clone();
            }
        }
        *self.last_stats_save_at.lock() = Some(Instant::now());
        self.stats_dirty.store(false, Ordering::Relaxed);
        tracing::info!("已从缓存加载 {} 条统计数据", stats.len());
    }

    /// 将当前统计数据持久化到磁盘
    fn save_stats(&self) {
        let path = match self.stats_path() {
            Some(p) => p,
            None => return,
        };

        let stats: HashMap<String, StatsEntry> = {
            let entries = self.entries.lock();
            entries
                .iter()
                .map(|e| {
                    (
                        e.id.to_string(),
                        StatsEntry {
                            success_count: e.success_count,
                            total_failure_count: e.total_failure_count,
                            last_used_at: e.last_used_at.clone(),
                        },
                    )
                })
                .collect()
        };

        match serde_json::to_string_pretty(&stats) {
            Ok(json) => {
                if let Err(e) = std::fs::write(&path, json) {
                    tracing::warn!("保存统计缓存失败: {}", e);
                } else {
                    *self.last_stats_save_at.lock() = Some(Instant::now());
                    self.stats_dirty.store(false, Ordering::Relaxed);
                }
            }
            Err(e) => tracing::warn!("序列化统计数据失败: {}", e),
        }
    }

    /// 标记统计数据已更新，并按 debounce 策略决定是否立即落盘
    /// 立即落盘统计数据（停机前调用）
    pub fn flush_stats(&self) {
        self.save_stats();
    }

    fn save_stats_debounced(&self) {
        self.stats_dirty.store(true, Ordering::Relaxed);

        let should_flush = {
            let last = *self.last_stats_save_at.lock();
            match last {
                Some(last_saved_at) => last_saved_at.elapsed() >= STATS_SAVE_DEBOUNCE,
                None => true,
            }
        };

        if should_flush {
            self.save_stats();
        }
    }

    /// 对指定凭据 `in_flight += 1`（饱和加）。
    ///
    /// 仅在 `acquire_context` 最终把凭据交给调用方时调用一次。必须在未持有
    /// `entries` 锁时调用（parking_lot 非重入）；调用点见 `acquire_context` 的 Ok 返回处。
    pub(crate) fn inc_in_flight(&self, id: u64) {
        let mut entries = self.entries.lock();
        if let Some(e) = entries.iter_mut().find(|e| e.id == id) {
            e.in_flight = e.in_flight.saturating_add(1);
        }
    }

    /// 记录一次「对该账号上游发起请求」，用于 RPM 滑动窗口计数。
    ///
    /// push now 到队尾，并从队首剔除所有超过 60s 的过期时间戳。
    /// 由 provider 在「会话级首次用到该凭据」时调用一次（同凭据重试不重复记，
    /// 故障转移到新凭据时各记一次）。必须在未持有 entries 锁时调用。
    pub(crate) fn record_request(&self, id: u64) {
        let now = Instant::now();
        let cutoff = now.checked_sub(RPM_WINDOW);
        let mut entries = self.entries.lock();
        if let Some(e) = entries.iter_mut().find(|e| e.id == id) {
            if let Some(c) = cutoff {
                while let Some(&front) = e.recent_requests.front() {
                    if front <= c {
                        e.recent_requests.pop_front();
                    } else {
                        break;
                    }
                }
            }
            e.recent_requests.push_back(now);
        }
    }

    /// 为指定凭据构造 in-flight RAII 守卫（provider 用其持有的 Arc 调用）。
    ///
    /// 与 `inc_in_flight` 配对：`acquire_context` 内已 +1，本守卫负责在请求结束时 -1。
    pub(crate) fn in_flight_guard(self: &std::sync::Arc<Self>, id: u64) -> InFlightGuard {
        InFlightGuard {
            manager: std::sync::Arc::clone(self),
            id,
        }
    }

    /// 报告指定凭据 API 调用成功
    ///
    /// 重置该凭据的失败计数
    ///
    /// # Arguments
    /// * `id` - 凭据 ID（来自 CallContext）
    pub fn report_success(&self, id: u64) {
        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                entry.failure_count = 0;
                entry.refresh_failure_count = 0;
                entry.success_count += 1;
                entry.last_used_at = Some(Utc::now().to_rfc3339());
                // 成功 = 风控已解除，提前结束冷却
                entry.throttled_until = None;
                entry.rate_limited_until = None;
                entry.account_throttle_hits = 0;
                entry.account_throttle_window_start = None;
                entry.clear_self_heal_streak();
                tracing::debug!(
                    "凭据 #{} API 调用成功（累计 {} 次）",
                    id,
                    entry.success_count
                );
            }
        }
        self.save_stats_debounced();
    }

    /// 报告指定凭据 API 调用失败
    ///
    /// 增加失败计数，达到阈值时禁用凭据并切换到优先级最高的可用凭据
    /// 返回是否还有可用凭据可以重试
    ///
    /// # Arguments
    /// * `id` - 凭据 ID（来自 CallContext）
    pub fn report_failure(&self, id: u64) -> bool {
        let result = {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();

            let entry = match entries.iter_mut().find(|e| e.id == id) {
                Some(e) => e,
                None => return entries.iter().any(|e| !e.disabled),
            };

            if entry.disabled {
                return entries.iter().any(|e| !e.disabled);
            }

            entry.failure_count += 1;
            entry.total_failure_count += 1;
            entry.last_used_at = Some(Utc::now().to_rfc3339());
            let failure_count = entry.failure_count;

            tracing::warn!(
                "凭据 #{} API 调用失败（{}/{}）",
                id,
                failure_count,
                MAX_FAILURES_PER_CREDENTIAL
            );

            if failure_count >= MAX_FAILURES_PER_CREDENTIAL {
                entry.disabled = true;
                entry.disabled_reason = Some(DisabledReason::TooManyFailures);
                tracing::error!("凭据 #{} 已连续失败 {} 次，已被禁用", id, failure_count);

                // 切换到优先级最高的可用凭据
                if let Some(next) = entries
                    .iter()
                    .filter(|e| !e.disabled)
                    .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
                {
                    *current_id = next.id;
                    tracing::info!(
                        "已切换到凭据 #{}（优先级 {}）",
                        next.id,
                        next.credentials.priority
                    );
                } else {
                    tracing::error!("所有凭据均已禁用！");
                }
            }

            entries.iter().any(|e| !e.disabled)
        };
        self.save_stats_debounced();
        result
    }

    /// 报告指定凭据额度已用尽
    ///
    /// 用于处理 402 Payment Required 且 reason 为 `MONTHLY_REQUEST_COUNT` 的场景：
    /// - 立即禁用该凭据（不等待连续失败阈值）
    /// - 切换到下一个可用凭据继续重试
    /// - 返回是否还有可用凭据
    pub fn report_quota_exhausted(&self, id: u64) -> bool {
        let result = {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();

            let entry = match entries.iter_mut().find(|e| e.id == id) {
                Some(e) => e,
                None => return entries.iter().any(|e| !e.disabled),
            };

            if entry.disabled {
                return entries.iter().any(|e| !e.disabled);
            }

            entry.disabled = true;
            entry.disabled_reason = Some(DisabledReason::QuotaExceeded);
            entry.last_used_at = Some(Utc::now().to_rfc3339());
            // 设为阈值，便于在管理面板中直观看到该凭据已不可用
            entry.failure_count = MAX_FAILURES_PER_CREDENTIAL;
            entry.total_failure_count += 1;

            tracing::error!(
                "凭据 #{} 额度已用尽（MONTHLY_REQUEST_COUNT 或 OVERAGE_REQUEST_LIMIT_EXCEEDED），已被禁用",
                id
            );

            // 切换到优先级最高的可用凭据
            if let Some(next) = entries
                .iter()
                .filter(|e| !e.disabled)
                .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
            {
                *current_id = next.id;
                tracing::info!(
                    "已切换到凭据 #{}（优先级 {}）",
                    next.id,
                    next.credentials.priority
                );
                true
            } else {
                tracing::error!("所有凭据均已禁用！");
                false
            }
        };
        self.save_stats_debounced();
        result
    }

    /// 报告指定凭据刷新 Token 失败。
    ///
    /// 连续刷新失败达到阈值后禁用凭据并切换，阈值内保持当前凭据不切换，
    /// 与 API 401/403 的累计失败策略保持一致。
    pub fn report_refresh_failure(&self, id: u64) -> bool {
        let result = {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();

            let entry = match entries.iter_mut().find(|e| e.id == id) {
                Some(e) => e,
                None => return entries.iter().any(|e| !e.disabled),
            };

            if entry.disabled {
                return entries.iter().any(|e| !e.disabled);
            }

            entry.last_used_at = Some(Utc::now().to_rfc3339());
            entry.refresh_failure_count += 1;
            let refresh_failure_count = entry.refresh_failure_count;

            tracing::warn!(
                "凭据 #{} Token 刷新失败（{}/{}）",
                id,
                refresh_failure_count,
                MAX_FAILURES_PER_CREDENTIAL
            );

            if refresh_failure_count < MAX_FAILURES_PER_CREDENTIAL {
                return entries.iter().any(|e| !e.disabled);
            }

            entry.disabled = true;
            entry.disabled_reason = Some(DisabledReason::TooManyRefreshFailures);

            tracing::error!(
                "凭据 #{} Token 已连续刷新失败 {} 次，已被禁用",
                id,
                refresh_failure_count
            );

            if let Some(next) = entries
                .iter()
                .filter(|e| !e.disabled)
                .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
            {
                *current_id = next.id;
                tracing::info!(
                    "已切换到凭据 #{}（优先级 {}）",
                    next.id,
                    next.credentials.priority
                );
                true
            } else {
                tracing::error!("所有凭据均已禁用！");
                false
            }
        };
        self.save_stats_debounced();
        result
    }

    /// 报告指定凭据的 refreshToken 永久失效（invalid_grant）。
    ///
    /// 立即禁用凭据，不累计、不重试。
    /// 返回是否还有可用凭据。
    pub fn report_refresh_token_invalid(&self, id: u64) -> bool {
        let result = {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();

            let entry = match entries.iter_mut().find(|e| e.id == id) {
                Some(e) => e,
                None => return entries.iter().any(|e| !e.disabled),
            };

            if entry.disabled {
                return entries.iter().any(|e| !e.disabled);
            }

            entry.last_used_at = Some(Utc::now().to_rfc3339());
            entry.disabled = true;
            entry.disabled_reason = Some(DisabledReason::InvalidRefreshToken);

            tracing::error!(
                "凭据 #{} refreshToken 已失效 (invalid_grant)，已立即禁用",
                id
            );

            if let Some(next) = entries
                .iter()
                .filter(|e| !e.disabled)
                .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
            {
                *current_id = next.id;
                tracing::info!(
                    "已切换到凭据 #{}（优先级 {}）",
                    next.id,
                    next.credentials.priority
                );
                true
            } else {
                tracing::error!("所有凭据均已禁用！");
                false
            }
        };
        self.save_stats_debounced();
        result
    }

    /// 切换到优先级最高的可用凭据
    ///
    /// 返回是否成功切换
    pub fn switch_to_next(&self) -> bool {
        let entries = self.entries.lock();
        let mut current_id = self.current_id.lock();

        // 选择优先级最高的未禁用凭据（排除当前凭据）
        if let Some(next) = entries
            .iter()
            .filter(|e| !e.disabled && e.id != *current_id)
            .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
        {
            *current_id = next.id;
            tracing::info!(
                "已切换到凭据 #{}（优先级 {}）",
                next.id,
                next.credentials.priority
            );
            true
        } else {
            // 没有其他可用凭据，检查当前凭据是否可用
            entries.iter().any(|e| e.id == *current_id && !e.disabled)
        }
    }

    // ========================================================================
    // Admin API 方法
    // ========================================================================

    /// 克隆全部凭据（含敏感字段：refreshToken、accessToken、clientSecret 等）
    ///
    /// 仅用于 Admin API 导出场景，调用方需自行保证脱敏与权限控制。
    /// 返回值按调用时的顺序克隆，未做排序。
    pub fn clone_all_credentials(&self) -> Vec<KiroCredentials> {
        let entries = self.entries.lock();
        entries
            .iter()
            .map(|e| {
                let mut cred = e.credentials.clone();
                cred.canonicalize_auth_method();
                cred.disabled = e.disabled;
                cred.id = Some(e.id);
                cred
            })
            .collect()
    }

    /// 获取管理器状态快照（用于 Admin API）
    pub fn snapshot(&self) -> ManagerSnapshot {
        let entries = self.entries.lock();
        let current_id = *self.current_id.lock();
        let now = Instant::now();
        let available = entries
            .iter()
            .filter(|e| {
                !e.disabled
                    && !e.throttled_until.map(|t| t > now).unwrap_or(false)
                    && !e.rate_limited_until.map(|t| t > now).unwrap_or(false)
            })
            .count();

        ManagerSnapshot {
            entries: entries
                .iter()
                .map(|e| CredentialEntrySnapshot {
                    id: e.id,
                    priority: e.credentials.priority,
                    rpm_limit: e.credentials.rpm_limit,
                    load_factor: e.credentials.effective_load_factor(),
                    created_at: e.credentials.created_at.clone(),
                    in_flight: e.in_flight,
                    rpm_current: rpm_window_count(e, now),
                    disabled: e.disabled,
                    failure_count: e.failure_count,
                    total_failure_count: e.total_failure_count,
                    auth_method: if e.credentials.is_api_key_credential() {
                        Some("api_key".to_string())
                    } else {
                        e.credentials.auth_method.as_deref().map(|m| {
                            if m.eq_ignore_ascii_case("builder-id") || m.eq_ignore_ascii_case("iam")
                            {
                                "idc".to_string()
                            } else {
                                m.to_string()
                            }
                        })
                    },
                    provider: if e.credentials.is_api_key_credential() {
                        None
                    } else {
                        e.credentials.provider.clone()
                    },
                    has_profile_arn: e.credentials.profile_arn.is_some(),
                    expires_at: if e.credentials.is_api_key_credential() {
                        None // API Key 凭据本地不维护过期时间（服务端策略未知）
                    } else {
                        e.credentials.expires_at.clone()
                    },
                    refresh_token_hash: if e.credentials.is_api_key_credential() {
                        None
                    } else {
                        e.credentials.refresh_token.as_deref().map(sha256_hex)
                    },
                    api_key_hash: if e.credentials.is_api_key_credential() {
                        e.credentials.kiro_api_key.as_deref().map(sha256_hex)
                    } else {
                        None
                    },
                    masked_api_key: if e.credentials.is_api_key_credential() {
                        e.credentials.kiro_api_key.as_deref().map(mask_api_key)
                    } else {
                        None
                    },
                    email: e.credentials.email.clone(),
                    success_count: e.success_count,
                    last_used_at: e.last_used_at.clone(),
                    has_proxy: e.credentials.proxy_url.is_some(),
                    proxy_url: e.credentials.proxy_url.clone(),
                    refresh_failure_count: e.refresh_failure_count,
                    disabled_reason: e.disabled_reason.map(|r| {
                        match r {
                            DisabledReason::Manual => "Manual",
                            DisabledReason::TooManyFailures => "TooManyFailures",
                            DisabledReason::TooManyRefreshFailures => "TooManyRefreshFailures",
                            DisabledReason::QuotaExceeded => "QuotaExceeded",
                            DisabledReason::InvalidRefreshToken => "InvalidRefreshToken",
                            DisabledReason::InvalidConfig => "InvalidConfig",
                            DisabledReason::Suspended => "Suspended",
                        }
                        .to_string()
                    }),
                    self_heal_consecutive_rounds: e.self_heal_consecutive_rounds,
                    self_heal_total_count: e.self_heal_total_count,
                    throttled_remaining_secs: e
                        .throttled_until
                        .and_then(|t| t.checked_duration_since(now))
                        .map(|d| d.as_secs())
                        .filter(|s| *s > 0),
                    rate_limited_remaining_ms: cooldown_remaining_ms(e.rate_limited_until, now),
                    endpoint: e.credentials.endpoint.clone(),
                    groups: e.credentials.groups.clone(),
                    source_channel: e.credentials.source_channel.clone(),
                })
                .collect(),
            current_id,
            total: entries.len(),
            available,
        }
    }

    /// 设置凭据禁用状态（Admin API）
    pub fn set_disabled(&self, id: u64, disabled: bool) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            entry.disabled = disabled;
            if !disabled {
                // 启用时重置失败计数
                entry.failure_count = 0;
                entry.refresh_failure_count = 0;
                entry.disabled_reason = None;
                entry.throttled_until = None;
                entry.rate_limited_until = None;
                entry.account_throttle_hits = 0;
                entry.account_throttle_window_start = None;
                entry.clear_self_heal_streak();
            } else {
                entry.disabled_reason = Some(DisabledReason::Manual);
            }
        }
        // 持久化更改
        self.persist_credentials()?;
        Ok(())
    }

    /// 记录一次账号级 429 命中，返回 `(窗口内命中次数, 是否应进入冷却)`。
    ///
    /// - `min_hits <= 1`：首次命中即冷却（与旧行为一致）。
    /// - 窗口过期后从 1 重新计数；达到 `min_hits` 时清零并返回 `true`。
    /// - 返回 `false` 时调用方应退避后在原凭据上重试；返回 `true` 时再调用
    ///   [`Self::report_account_throttled_for_request`]。
    pub fn record_account_throttle_hit(&self, id: u64) -> (u32, bool) {
        let min_hits = self.get_account_throttle_min_hits();
        if min_hits <= 1 {
            return (1, true);
        }
        let window = StdDuration::from_secs(self.get_account_throttle_hit_window_secs().max(1));
        let now = Instant::now();
        let mut entries = self.entries.lock();
        let Some(entry) = entries.iter_mut().find(|e| e.id == id) else {
            return (1, true);
        };
        let expired = entry
            .account_throttle_window_start
            .map(|start| now.saturating_duration_since(start) > window)
            .unwrap_or(true);
        if expired {
            entry.account_throttle_hits = 0;
            entry.account_throttle_window_start = Some(now);
        }
        entry.account_throttle_hits = entry.account_throttle_hits.saturating_add(1);
        let hits = entry.account_throttle_hits;
        if hits >= min_hits {
            entry.account_throttle_hits = 0;
            entry.account_throttle_window_start = None;
            (hits, true)
        } else {
            (hits, false)
        }
    }

    /// 报告凭据被上游封禁（suspended）。
    ///
    /// 立即以 `Suspended` 原因禁用并持久化。封禁不会自动解除，自愈只会让它立刻再次
    /// 403，所以不参与自愈；误判可在 Admin 中手动启用。返回当前请求作用域内是否还有
    /// 可用凭据。
    pub fn report_suspended(&self, id: u64, model: Option<&str>, group: Option<&str>) -> bool {
        let changed = {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();
            let mut changed = false;
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id)
                && entry.disabled_reason != Some(DisabledReason::Suspended)
            {
                entry.disabled = true;
                entry.disabled_reason = Some(DisabledReason::Suspended);
                entry.last_used_at = Some(Utc::now().to_rfc3339());
                entry.failure_count = MAX_FAILURES_PER_CREDENTIAL;
                entry.total_failure_count += 1;
                entry.account_throttle_hits = 0;
                entry.account_throttle_window_start = None;
                entry.clear_self_heal_streak();
                changed = true;
                tracing::error!(
                    "凭据 #{} 被上游封禁（suspended），已禁用且不参与自愈，请核实后在管理面板手动启用",
                    id
                );
            }
            if changed
                && *current_id == id
                && let Some(next) = entries
                    .iter()
                    .filter(|e| !e.disabled)
                    .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
            {
                *current_id = next.id;
            }
            changed
        };
        if changed {
            if let Err(error) = self.persist_credentials() {
                tracing::warn!("凭据 #{} 封禁状态持久化失败: {}", id, error);
            }
            self.save_stats_debounced();
        }
        self.has_available_excluding(model, group, &HashSet::new())
    }

    /// 批量把凭据标记为 Suspended 并持久化（历史日志封号排查用）。
    /// 已经是 Suspended 的凭据跳过；返回本次新标记的 ID。
    pub fn batch_mark_suspended(&self, ids: &[u64]) -> anyhow::Result<Vec<u64>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut updated = Vec::new();
        {
            let mut entries = self.entries.lock();
            let mut current_id = self.current_id.lock();
            let mut switch_needed = false;
            for &id in ids {
                if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                    if entry.disabled && entry.disabled_reason == Some(DisabledReason::Suspended) {
                        continue;
                    }
                    entry.disabled = true;
                    entry.disabled_reason = Some(DisabledReason::Suspended);
                    entry.failure_count = MAX_FAILURES_PER_CREDENTIAL;
                    entry.clear_self_heal_streak();
                    updated.push(id);
                    if *current_id == id {
                        switch_needed = true;
                    }
                }
            }
            if switch_needed
                && let Some(next) = entries
                    .iter()
                    .filter(|e| !e.disabled)
                    .min_by_key(|e| (priority_key(e.credentials.priority, self.invert_priority()), e.id))
            {
                *current_id = next.id;
                tracing::info!("封号排查：当前凭据已被封禁，已切换到凭据 #{}", next.id);
            }
        }
        if !updated.is_empty() {
            self.persist_credentials()?;
        }
        Ok(updated)
    }

    /// 是否启用封禁识别。
    pub fn suspended_detection_enabled(&self) -> bool {
        self.suspended_detection_enabled.load(Ordering::Relaxed)
    }

    /// 响应体是否命中自定义封禁关键词（大小写不敏感）。
    pub fn matches_suspended_ban_keywords(&self, body: &str) -> bool {
        let keywords = self.suspended_ban_keywords.lock();
        if keywords.is_empty() {
            return false;
        }
        let lower = body.to_ascii_lowercase();
        keywords
            .iter()
            .any(|keyword| lower.contains(keyword))
    }

    /// 受控自愈：当前请求作用域没有可用凭据时，恢复该作用域内因连续失败
    /// （`TooManyFailures`）被禁用的凭据。
    ///
    /// 约束：
    /// - `selfHealEnabled = false` 时不自愈；
    /// - 同一凭据两次自愈间隔不少于 `selfHealMinIntervalSecs`；
    /// - 自愈后仍无成功调用的连续轮数达到 `selfHealMaxConsecutiveRounds`（> 0）时保持禁用；
    /// - 只恢复匹配当前 model/group 的凭据；手动禁用、额度用尽、封禁等其它原因不受影响。
    ///
    /// 返回本次是否恢复了至少一个凭据。
    fn try_self_heal(&self, model: Option<&str>, group: Option<&str>) -> bool {
        if !self.self_heal_enabled.load(Ordering::Relaxed) {
            tracing::debug!("当前请求没有可用凭据，但自愈已关闭");
            return false;
        }
        let max_rounds = self.self_heal_max_consecutive_rounds.load(Ordering::Relaxed);
        let min_interval =
            StdDuration::from_secs(self.self_heal_min_interval_secs.load(Ordering::Relaxed));
        let now = Instant::now();
        let mut recovered = Vec::new();
        let mut blocked = Vec::new();
        {
            let mut entries = self.entries.lock();
            for entry in entries.iter_mut() {
                if !entry.disabled
                    || entry.disabled_reason != Some(DisabledReason::TooManyFailures)
                    || !self.entry_matches_request(entry, model, group)
                {
                    continue;
                }
                if max_rounds > 0 && entry.self_heal_consecutive_rounds >= max_rounds {
                    blocked.push((entry.id, entry.self_heal_consecutive_rounds));
                    continue;
                }
                if entry
                    .last_self_heal_at
                    .is_some_and(|last| now.saturating_duration_since(last) < min_interval)
                {
                    continue;
                }
                entry.self_heal_consecutive_rounds =
                    entry.self_heal_consecutive_rounds.saturating_add(1);
                entry.self_heal_total_count = entry.self_heal_total_count.saturating_add(1);
                entry.last_self_heal_at = Some(now);
                entry.disabled = false;
                entry.disabled_reason = None;
                entry.failure_count = 0;
                recovered.push((entry.id, entry.self_heal_consecutive_rounds));
            }
        }

        for (id, rounds) in blocked {
            tracing::error!(
                "凭据 #{} 已连续自愈 {} 轮仍无成功调用（上限 {}），保持禁用，等待人工处理",
                id,
                rounds,
                max_rounds
            );
        }
        if recovered.is_empty() {
            return false;
        }
        tracing::warn!(
            model = model.unwrap_or("<none>"),
            group = group.unwrap_or("<all>"),
            recovered = ?recovered,
            "当前请求作用域无可用凭据，执行受控自愈"
        );
        true
    }

    /// 标记凭据进入临时冷却期（账号级 429 触发）
    ///
    /// 与 `report_failure` 不同：不计入永久禁用，到期自动恢复，当前凭据先冷却、
    /// 故障转移到其它凭据。风控（suspicious activity）记入 `throttled_until`；
    /// 速率类限流记入 `rate_limited_until`，两者在面板上分开显示。
    ///
    /// 标记凭据冷却，并在同一锁临界区内返回当前请求范围的剩余凭据数。
    pub fn report_account_throttled_for_request(
        &self,
        id: u64,
        kind: AccountThrottleKind,
        cooldown: StdDuration,
        model: Option<&str>,
        group: Option<&str>,
    ) -> usize {
        let now = Instant::now();
        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                let until = now + cooldown;
                let slot = match kind {
                    AccountThrottleKind::RiskControl => &mut entry.throttled_until,
                    AccountThrottleKind::RateLimit => &mut entry.rate_limited_until,
                };
                // 取较晚的到期时间（多次触发时延长冷却）
                *slot = Some(match *slot {
                    Some(prev) if prev > until => prev,
                    _ => until,
                });
                // 计入累计失败（账号级 429 不动连续 failure_count，避免冷却结束后误禁用）
                entry.total_failure_count += 1;
                match kind {
                    AccountThrottleKind::RiskControl => tracing::warn!(
                        "凭据 #{} 触发账号级风控，冷却 {} 秒",
                        id,
                        cooldown.as_secs()
                    ),
                    AccountThrottleKind::RateLimit => tracing::warn!(
                        "凭据 #{} 触发账号级速率限流，冷却 {} 秒",
                        id,
                        cooldown.as_secs()
                    ),
                }
            }

            let throttled_now = Instant::now();
            entries
                .iter()
                .filter(|e| {
                    !e.disabled
                        && !e
                            .throttled_until
                            .map(|t| t > throttled_now)
                            .unwrap_or(false)
                        && !e
                            .rate_limited_until
                            .map(|t| t > throttled_now)
                            .unwrap_or(false)
                        && self.entry_matches_request(e, model, group)
                })
                .count()
        }
    }

    /// 标记凭据进入普通 429 策略冷却期。
    ///
    /// 普通 429 不表示凭据永久失败，因此不增加连续失败计数、不禁用凭据；
    /// 如果策略要求换凭据，调度会跳过处于此冷却状态的账号。
    ///
    /// 返回除当前凭据外是否仍有其它可用凭据。
    pub fn report_rate_limited(&self, id: u64, cooldown: StdDuration) -> bool {
        let now = Instant::now();
        let until = now + cooldown;
        let mut entries = self.entries.lock();
        if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
            if cooldown > StdDuration::ZERO {
                entry.rate_limited_until = Some(match entry.rate_limited_until {
                    Some(prev) if prev > until => prev,
                    _ => until,
                });
            }
            entry.total_failure_count += 1;
            tracing::warn!(
                "凭据 #{} 命中普通 429，策略冷却 {}ms",
                id,
                cooldown.as_millis()
            );
        }

        let current_id = *self.current_id.lock();
        if current_id == id
            && let Some(next) = entries
                .iter()
                .filter(|e| {
                    !e.disabled
                        && e.id != id
                        && cooldown_remaining_ms(e.throttled_until, now).is_none()
                        && cooldown_remaining_ms(e.rate_limited_until, now).is_none()
                })
                .min_by_key(|e| priority_key(e.credentials.priority, self.invert_priority()))
        {
            *self.current_id.lock() = next.id;
        }

        entries.iter().any(|e| {
            !e.disabled
                && e.id != id
                && cooldown_remaining_ms(e.throttled_until, now).is_none()
                && cooldown_remaining_ms(e.rate_limited_until, now).is_none()
        })
    }

    /// 手动解除指定凭据的临时冷却（Admin API）
    ///
    /// 即使冷却尚未到期也立即清除，让该凭据重新参与调度。
    pub fn clear_throttle(&self, id: u64) -> anyhow::Result<()> {
        let mut entries = self.entries.lock();
        let entry = entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
        entry.throttled_until = None;
        entry.rate_limited_until = None;
        tracing::info!("凭据 #{} 临时冷却已被手动解除", id);
        Ok(())
    }

    /// 以"额度已用尽"为原因禁用凭据（Admin 一键超额功能）
    ///
    /// 与手动禁用不同，原因记录为 `QuotaExceeded`，便于自愈逻辑识别。
    pub fn disable_quota_exceeded(&self, id: u64) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            entry.disabled = true;
            entry.disabled_reason = Some(DisabledReason::QuotaExceeded);
        }
        self.persist_credentials()?;
        Ok(())
    }

    /// 在上游计费周期重置后恢复此前因额度耗尽而禁用的凭据。
    ///
    /// 这是一个严格的状态转换：只允许 `QuotaExceeded` → 可用，绝不影响手动禁用、
    /// Token 失效等其它禁用原因。调用方必须已从上游余额接口确认该凭据恢复了可用额度。
    ///
    /// 返回 `Ok(true)` 表示已恢复；`Ok(false)` 表示凭据当前不是 `QuotaExceeded`
    /// 禁用状态（例如探测期间被管理员手动处理过），未做任何修改。
    pub fn recover_quota_exceeded(&self, id: u64) -> anyhow::Result<bool> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            if !entry.disabled || entry.disabled_reason != Some(DisabledReason::QuotaExceeded) {
                return Ok(false);
            }
            entry.disabled = false;
            entry.disabled_reason = None;
            entry.failure_count = 0;
            entry.refresh_failure_count = 0;
            entry.throttled_until = None;
            entry.rate_limited_until = None;
        }
        // 持久化更改
        self.persist_credentials()?;
        tracing::info!("凭据 #{} 额度已恢复，重新加入调度", id);
        Ok(true)
    }

    /// 设置凭据优先级（Admin API）
    ///
    /// 修改优先级后会立即按新优先级重新选择当前凭据。
    /// 即使持久化失败，内存中的优先级和当前凭据选择也会生效。
    pub fn set_priority(&self, id: u64, priority: u32) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            entry.credentials.priority = priority;
        }
        // 立即按新优先级重新选择当前凭据（无论持久化是否成功）
        self.select_highest_priority();
        // 持久化更改
        self.persist_credentials()?;
        Ok(())
    }

    /// 重置凭据失败计数并重新启用（Admin API）
    pub fn reset_and_enable(&self, id: u64) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;
            if entry.disabled_reason == Some(DisabledReason::InvalidConfig) {
                anyhow::bail!("凭据 #{} 因配置无效被禁用，请修正配置后重启服务", id);
            }
            entry.failure_count = 0;
            entry.total_failure_count = 0;
            entry.refresh_failure_count = 0;
            entry.disabled = false;
            entry.disabled_reason = None;
            entry.throttled_until = None;
            entry.rate_limited_until = None;
        }
        // 持久化更改
        self.persist_credentials()?;
        Ok(())
    }

    pub fn reset_success_count(&self, id: Option<u64>) -> anyhow::Result<u32> {
        let mut count = 0u32;
        {
            let mut entries = self.entries.lock();
            match id {
                Some(target_id) => {
                    let entry = entries
                        .iter_mut()
                        .find(|e| e.id == target_id)
                        .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", target_id))?;
                    entry.success_count = 0;
                    count = 1;
                }
                None => {
                    for entry in entries.iter_mut() {
                        entry.success_count = 0;
                        count += 1;
                    }
                }
            }
        }
        self.save_stats();
        Ok(count)
    }

    /// 解析并回填 Enterprise / IdC 账号的真实 profileArn。
    ///
    /// 流式端点（`generateAssistantResponse`）强制要求 profileArn：不带 → 400
    /// `profileArn is required`。Enterprise / IdC 账号若带 BuilderID 占位符会因
    /// token 身份不匹配触发 403，真实 profileArn 只能通过 `ListAvailableProfiles` 获取。
    ///
    /// 行为：
    /// - API Key 凭据 / 已有真实（非占位符）profileArn → 直接返回，不发起网络请求；
    /// - 否则调用上游 `ListAvailableProfiles`，命中真实 ARN 时写回凭据并持久化；
    /// - 上游无 profile（如纯 BuilderID 账号）→ 返回 `None`，由调用方回退到占位符。
    ///
    /// 返回应当用于本次请求的 profileArn（`Some` 表示真实 ARN）。
    pub async fn resolve_profile_arn_for(
        &self,
        id: u64,
        token: &str,
    ) -> anyhow::Result<Option<String>> {
        use crate::kiro::model::credentials::is_placeholder_profile_arn;

        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        // API Key 凭据没有 profileArn 概念
        if credentials.is_api_key_credential() {
            return Ok(None);
        }

        // 已有真实 ARN（含 Social 共享 ARN）→ 直接用，无需查询
        if let Some(arn) = credentials.profile_arn.as_deref() {
            if !is_placeholder_profile_arn(arn) {
                return Ok(Some(arn.to_string()));
            }
        }

        let global_proxy = self.proxy.lock().clone();
        let effective_proxy = credentials.effective_proxy(global_proxy.as_ref());
        let profiles =
            list_available_profiles(&credentials, &self.config, token, effective_proxy.as_ref())
                .await?;

        let Some(arn) = profiles.first_arn().map(|s| s.to_string()) else {
            // 无 Enterprise profile（如纯 BuilderID 账号）：保持占位符回退逻辑
            return Ok(None);
        };

        // 写回真实 ARN 并持久化
        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                entry.credentials.profile_arn = Some(arn.clone());
            }
        }
        if let Err(e) = self.persist_credentials() {
            tracing::warn!("profileArn 回填后持久化失败（不影响本次请求）: {}", e);
        }
        tracing::info!("凭据 #{} 已解析并回填真实 profileArn: {}", id, arn);

        Ok(Some(arn))
    }

    /// 获取指定凭据的使用额度（Admin API）
    pub async fn get_usage_limits_for(&self, id: u64) -> anyhow::Result<UsageLimitsResponse> {
        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        // API Key 凭据直接使用 kiro_api_key，无需刷新
        let token = if credentials.is_api_key_credential() {
            credentials
                .kiro_api_key
                .clone()
                .ok_or_else(|| anyhow::anyhow!("API Key 凭据缺少 kiroApiKey"))?
        } else {
            // 检查是否需要刷新 token
            let needs_refresh =
                is_token_expired(&credentials) || is_token_expiring_soon(&credentials);

            if needs_refresh {
                let _guard = self.refresh_lock.lock().await;
                let current_creds = {
                    let entries = self.entries.lock();
                    entries
                        .iter()
                        .find(|e| e.id == id)
                        .map(|e| e.credentials.clone())
                        .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
                };

                if is_token_expired(&current_creds) || is_token_expiring_soon(&current_creds) {
                    let global_proxy = self.proxy.lock().clone();
                    let effective_proxy = current_creds.effective_proxy(global_proxy.as_ref());
                    let new_creds =
                        refresh_token(&current_creds, &self.config, effective_proxy.as_ref())
                            .await?;
                    {
                        let mut entries = self.entries.lock();
                        if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                            entry.credentials = new_creds.clone();
                        }
                    }
                    // 持久化失败只记录警告，不影响本次请求
                    if let Err(e) = self.persist_credentials() {
                        tracing::warn!("Token 刷新后持久化失败（不影响本次请求）: {}", e);
                    }
                    new_creds
                        .access_token
                        .ok_or_else(|| anyhow::anyhow!("刷新后无 access_token"))?
                } else {
                    current_creds
                        .access_token
                        .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
                }
            } else {
                credentials
                    .access_token
                    .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
            }
        };

        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        let global_proxy = self.proxy.lock().clone();
        let effective_proxy = credentials.effective_proxy(global_proxy.as_ref());
        let usage_limits =
            get_usage_limits(&credentials, &self.config, &token, effective_proxy.as_ref()).await?;

        // 更新订阅等级到凭据（仅在发生变化时持久化）
        if let Some(subscription_title) = usage_limits.subscription_title() {
            let changed = {
                let mut entries = self.entries.lock();
                if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                    let old_title = entry.credentials.subscription_title.clone();
                    if old_title.as_deref() != Some(subscription_title) {
                        entry.credentials.subscription_title = Some(subscription_title.to_string());
                        tracing::info!(
                            "凭据 #{} 订阅等级已更新: {:?} -> {}",
                            id,
                            old_title,
                            subscription_title
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if changed {
                if let Err(e) = self.persist_credentials() {
                    tracing::warn!("订阅等级更新后持久化失败（不影响本次请求）: {}", e);
                }
            }
        }

        // 回填邮箱：仅在凭据尚无邮箱、且上游返回了邮箱时写入
        if let Some(email) = usage_limits.email() {
            let changed = {
                let mut entries = self.entries.lock();
                if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                    let is_empty = entry
                        .credentials
                        .email
                        .as_deref()
                        .map(|s| s.is_empty())
                        .unwrap_or(true);
                    if is_empty {
                        entry.credentials.email = Some(email.to_string());
                        tracing::info!("凭据 #{} 邮箱已回填: {}", id, email);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if changed {
                if let Err(e) = self.persist_credentials() {
                    tracing::warn!("邮箱回填后持久化失败（不影响本次请求）: {}", e);
                }
            }
        }

        Ok(usage_limits)
    }

    /// 为只读型上游查询准备有效 token 与最新凭据快照
    ///
    /// 复用 [`Self::get_usage_limits_for`] 的 token 准备流程：API Key 凭据直接用
    /// kiroApiKey；OAuth 凭据按需在 `refresh_lock` 内刷新并持久化。返回的凭据是
    /// 刷新后重新读取的最新快照，调用方据此构造请求。
    async fn prepare_request_token(&self, id: u64) -> anyhow::Result<(String, KiroCredentials)> {
        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        // API Key 凭据直接使用 kiro_api_key，无需刷新
        let token = if credentials.is_api_key_credential() {
            credentials
                .kiro_api_key
                .clone()
                .ok_or_else(|| anyhow::anyhow!("API Key 凭据缺少 kiroApiKey"))?
        } else if is_token_expired(&credentials) || is_token_expiring_soon(&credentials) {
            let _guard = self.refresh_lock.lock().await;
            let current_creds = {
                let entries = self.entries.lock();
                entries
                    .iter()
                    .find(|e| e.id == id)
                    .map(|e| e.credentials.clone())
                    .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
            };

            if is_token_expired(&current_creds) || is_token_expiring_soon(&current_creds) {
                let global_proxy = self.proxy.lock().clone();
                let effective_proxy = current_creds.effective_proxy(global_proxy.as_ref());
                let new_creds =
                    refresh_token(&current_creds, &self.config, effective_proxy.as_ref()).await?;
                {
                    let mut entries = self.entries.lock();
                    if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                        entry.credentials = new_creds.clone();
                    }
                }
                // 持久化失败只记录警告，不影响本次请求
                if let Err(e) = self.persist_credentials() {
                    tracing::warn!("Token 刷新后持久化失败（不影响本次请求）: {}", e);
                }
                new_creds
                    .access_token
                    .ok_or_else(|| anyhow::anyhow!("刷新后无 access_token"))?
            } else {
                current_creds
                    .access_token
                    .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
            }
        } else {
            credentials
                .access_token
                .clone()
                .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
        };

        // 重新读取最新凭据（刷新可能改写了 access_token 之外的字段）
        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        Ok((token, credentials))
    }

    /// 获取指定凭据当前可用的模型列表（Admin API）
    ///
    /// 实时查询上游 `ListAvailableModels`，成功结果同时写入逐凭据模型缓存。
    pub async fn get_available_models_for(
        &self,
        id: u64,
    ) -> anyhow::Result<ListAvailableModelsResponse> {
        let (token, credentials) = self.prepare_request_token(id).await?;
        let global_proxy = self.proxy.lock().clone();
        let effective_proxy = credentials.effective_proxy(global_proxy.as_ref());
        let response =
            get_available_models(&credentials, &self.config, &token, effective_proxy.as_ref())
                .await?;
        // 顺带写入逐凭据模型缓存，供模型感知路由使用
        self.store_model_cache(id, &response);
        Ok(response)
    }

    /// 设置用户偏好（开启/关闭超额）— Admin API
    ///
    /// 与 `get_usage_limits_for` 类似的 token 准备流程，最后调用上游
    /// `setUserPreference` 接口写入新的 `overageStatus`。
    pub async fn set_user_preference_for(
        &self,
        id: u64,
        overage_status: &str,
    ) -> anyhow::Result<()> {
        // 仅接受 "ENABLED" / "DISABLED"，其它值早 fail
        if overage_status != "ENABLED" && overage_status != "DISABLED" {
            anyhow::bail!("overageStatus 必须是 ENABLED 或 DISABLED");
        }

        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        // API Key 凭据：直接当 Bearer 用
        let token = if credentials.is_api_key_credential() {
            credentials
                .kiro_api_key
                .clone()
                .ok_or_else(|| anyhow::anyhow!("API Key 凭据缺少 kiroApiKey"))?
        } else {
            // 复用与 get_usage_limits_for 完全相同的过期检查与刷新逻辑
            let needs_refresh =
                is_token_expired(&credentials) || is_token_expiring_soon(&credentials);

            if needs_refresh {
                let _guard = self.refresh_lock.lock().await;
                let current_creds = {
                    let entries = self.entries.lock();
                    entries
                        .iter()
                        .find(|e| e.id == id)
                        .map(|e| e.credentials.clone())
                        .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
                };

                if is_token_expired(&current_creds) || is_token_expiring_soon(&current_creds) {
                    let global_proxy = self.proxy.lock().clone();
                    let effective_proxy = current_creds.effective_proxy(global_proxy.as_ref());
                    let new_creds =
                        refresh_token(&current_creds, &self.config, effective_proxy.as_ref())
                            .await?;
                    {
                        let mut entries = self.entries.lock();
                        if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                            entry.credentials = new_creds.clone();
                        }
                    }
                    if let Err(e) = self.persist_credentials() {
                        tracing::warn!("Token 刷新后持久化失败（不影响本次请求）: {}", e);
                    }
                    new_creds
                        .access_token
                        .ok_or_else(|| anyhow::anyhow!("刷新后无 access_token"))?
                } else {
                    current_creds
                        .access_token
                        .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
                }
            } else {
                credentials
                    .access_token
                    .ok_or_else(|| anyhow::anyhow!("凭据无 access_token"))?
            }
        };

        // 重新读取最新的凭据快照（refresh 可能已修改 access_token 之外的字段）
        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        let global_proxy = self.proxy.lock().clone();
        let effective_proxy = credentials.effective_proxy(global_proxy.as_ref());
        set_user_preference(
            &credentials,
            &self.config,
            &token,
            effective_proxy.as_ref(),
            overage_status,
        )
        .await
    }

    /// 添加新凭据（Admin API）
    ///
    /// # 流程
    /// 1. 验证凭据基本字段（API Key: kiroApiKey 不为空; OAuth: refreshToken 不为空）
    /// 2. 基于 kiroApiKey 或 refreshToken 的 SHA-256 哈希检测重复
    /// 3. OAuth: 尝试刷新 Token 验证凭据有效性; API Key: 跳过
    /// 4. 分配新 ID（当前最大 ID + 1）
    /// 5. 添加到 entries 列表
    /// 6. 持久化到配置文件
    ///
    /// # 返回
    /// - `Ok(u64)` - 新凭据 ID
    /// - `Err(_)` - 验证失败或添加失败
    pub async fn add_credential(&self, new_cred: KiroCredentials) -> anyhow::Result<u64> {
        // 1. 基本验证
        if new_cred.is_api_key_credential() {
            let api_key = new_cred
                .kiro_api_key
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("API Key 凭据缺少 kiroApiKey"))?;
            if api_key.is_empty() {
                anyhow::bail!("kiroApiKey 为空");
            }
        } else {
            validate_refresh_token(&new_cred)?;
        }

        // 2. 基于哈希检测重复
        if new_cred.is_api_key_credential() {
            let new_api_key = new_cred
                .kiro_api_key
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("缺少 kiroApiKey"))?;
            let new_api_key_hash = sha256_hex(new_api_key);
            let duplicate_exists = {
                let entries = self.entries.lock();
                entries.iter().any(|entry| {
                    entry
                        .credentials
                        .kiro_api_key
                        .as_deref()
                        .map(sha256_hex)
                        .as_deref()
                        == Some(new_api_key_hash.as_str())
                })
            };
            if duplicate_exists {
                anyhow::bail!("凭据已存在（kiroApiKey 重复）");
            }
        } else {
            let new_refresh_token = new_cred
                .refresh_token
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("缺少 refreshToken"))?;
            let new_refresh_token_hash = sha256_hex(new_refresh_token);
            let duplicate_exists = {
                let entries = self.entries.lock();
                entries.iter().any(|entry| {
                    entry
                        .credentials
                        .refresh_token
                        .as_deref()
                        .map(sha256_hex)
                        .as_deref()
                        == Some(new_refresh_token_hash.as_str())
                })
            };
            if duplicate_exists {
                anyhow::bail!("凭据已存在（refreshToken 重复）");
            }
        }

        // 3. 验证凭据有效性（API Key 无需网络刷新）
        let mut validated_cred = if new_cred.is_api_key_credential() {
            new_cred.clone()
        } else {
            let global_proxy = self.proxy.lock().clone();
            let effective_proxy = new_cred.effective_proxy(global_proxy.as_ref());
            refresh_token(&new_cred, &self.config, effective_proxy.as_ref()).await?
        };

        // 捕获原始输入的去重指纹。刷新可能轮换 refreshToken，且下方 step 5 会把
        // new_cred 的字段 move 走，故必须在此处（字段尚完整时）取指纹，
        // 供插入临界区的权威去重重检使用。
        let dedup_is_api_key = new_cred.is_api_key_credential();
        let dedup_hash: Option<String> = if dedup_is_api_key {
            new_cred
                .kiro_api_key
                .as_deref()
                .filter(|k| !k.is_empty())
                .map(sha256_hex)
        } else {
            new_cred.refresh_token.as_deref().map(sha256_hex)
        };

        // 4. 分配新 ID。必须使用单调计数器，不能按当前 entries 最大值重算；
        // 否则删除最后一个账号后再添加会复用旧 ID，导致 trace/usage/kiro_stats
        // 这类按 credential_id 聚合的历史被新账号继承。
        let new_id = self.next_id.fetch_add(1, Ordering::Relaxed);

        // 5. 设置 ID 并保留用户输入的元数据
        validated_cred.id = Some(new_id);
        validated_cred.priority = new_cred.priority;
        validated_cred.rpm_limit = new_cred.rpm_limit;
        validated_cred.load_factor = new_cred.load_factor;
        if validated_cred.created_at.is_none() {
            validated_cred.created_at = new_cred
                .created_at
                .clone()
                .or_else(|| Some(Utc::now().to_rfc3339()));
        }
        validated_cred.auth_method = new_cred.auth_method.as_deref().map(|m| {
            crate::kiro::model::credentials::canonicalize_auth_method_value(m).to_string()
        });
        if new_cred.profile_arn.is_some() {
            validated_cred.profile_arn = new_cred.profile_arn;
        }
        validated_cred.provider = new_cred.provider;
        validated_cred.fill_default_profile_arn();
        validated_cred.client_id = new_cred.client_id;
        validated_cred.client_secret = new_cred.client_secret;
        validated_cred.token_endpoint = new_cred.token_endpoint;
        validated_cred.issuer_url = new_cred.issuer_url;
        validated_cred.scopes = new_cred.scopes;
        validated_cred.region = new_cred.region;
        validated_cred.auth_region = new_cred.auth_region;
        validated_cred.api_region = new_cred.api_region;
        validated_cred.machine_id = new_cred.machine_id;
        validated_cred.email = new_cred.email;
        validated_cred.proxy_url = new_cred.proxy_url;
        validated_cred.proxy_username = new_cred.proxy_username;
        validated_cred.proxy_password = new_cred.proxy_password;
        validated_cred.kiro_api_key = new_cred.kiro_api_key;

        {
            let mut entries = self.entries.lock();
            // 并发安全：token 刷新（网络）在锁外完成，期间可能有其它并发的
            // add_credential 通过了步骤 2 的预去重并已插入同一凭据。故在持锁的
            // 插入点用原始输入指纹再做一次权威去重，关闭 TOCTOU（如命中则 bail，
            // next_id 即便已自增也只是跳号，无副作用）。
            if let Some(hash) = &dedup_hash {
                let dup = entries.iter().any(|e| {
                    let entry_hash = if dedup_is_api_key {
                        e.credentials.kiro_api_key.as_deref().map(sha256_hex)
                    } else {
                        e.credentials.refresh_token.as_deref().map(sha256_hex)
                    };
                    entry_hash.as_deref() == Some(hash.as_str())
                });
                if dup {
                    let msg = if dedup_is_api_key {
                        "凭据已存在（kiroApiKey 重复）"
                    } else {
                        "凭据已存在（refreshToken 重复）"
                    };
                    anyhow::bail!(msg);
                }
            }

            // balanced（Least-Used）模式下，新凭据若从 success_count=0 起步，会被
            // 持续独占直到追平其它账号——尤其当它频繁吃普通 429 时 success_count 停在
            // 0，导致"反复选中→反复 429"的死循环，老凭据反而闲置。
            // 因此把新凭据的成功数对齐到"与它同组的现有可用凭据"的最小值，使其一加入
            // 就以公平基线参与轮转，而非被无限优先。多组凭据取所有重叠组中的最小值，
            // 保证它在任一分组内都不会抢跑。无分组（全局可用）时取全局可用凭据的最小值。
            // priority 模式不读 success_count，不受此影响。
            let new_groups = &validated_cred.groups;
            let baseline_success = entries
                .iter()
                .filter(|e| {
                    if e.disabled {
                        return false;
                    }
                    // 同组判定：新凭据无分组 → 与所有凭据同处全局；否则需至少共享一个分组
                    new_groups.is_empty()
                        || e.credentials.groups.is_empty()
                        || e.credentials.groups.iter().any(|g| new_groups.contains(g))
                })
                .map(|e| e.success_count)
                .min()
                .unwrap_or(0);

            entries.push(CredentialEntry {
                id: new_id,
                credentials: validated_cred,
                failure_count: 0,
                total_failure_count: 0,
                refresh_failure_count: 0,
                disabled: false,
                disabled_reason: None,
                success_count: baseline_success,
                last_used_at: None,
                throttled_until: None,
                rate_limited_until: None,
                in_flight: 0,
                current_weight: 0,
                recent_requests: VecDeque::new(),
                account_throttle_hits: 0,
                account_throttle_window_start: None,
                self_heal_consecutive_rounds: 0,
                self_heal_total_count: 0,
                last_self_heal_at: None,
            });
        }

        // 6. 升级为多凭据格式（确保后续 token rotation 能写盘）并持久化
        self.is_multiple_format.store(true, Ordering::Relaxed);
        self.persist_credentials()?;

        tracing::info!("成功添加凭据 #{}", new_id);
        Ok(new_id)
    }

    /// 更新凭据的可编辑字段（Admin API）
    ///
    /// 支持更新 email、proxy_url、proxy_username、proxy_password。
    /// 传 `None` 表示不修改该字段，传 `Some("")` 表示清除该字段。
    pub fn update_credential(
        &self,
        id: u64,
        email: Option<Option<String>>,
        proxy_url: Option<Option<String>>,
        proxy_username: Option<Option<String>>,
        proxy_password: Option<Option<String>>,
        groups: Option<Vec<String>>,
        source_channel: Option<Option<String>>,
        rpm_limit: Option<u32>,
    ) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let entry = entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;

            if let Some(v) = email {
                entry.credentials.email = v.filter(|s| !s.is_empty());
            }
            if let Some(v) = proxy_url {
                entry.credentials.proxy_url = v.filter(|s| !s.is_empty());
                // 手动修改代理后不再视为自动轮换结果
                entry.credentials.proxy_auto_assigned = false;
            }
            if let Some(v) = proxy_username {
                entry.credentials.proxy_username = v.filter(|s| !s.is_empty());
            }
            if let Some(v) = proxy_password {
                entry.credentials.proxy_password = v.filter(|s| !s.is_empty());
            }
            if let Some(g) = groups {
                entry.credentials.groups = g
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            if let Some(v) = source_channel {
                entry.credentials.source_channel =
                    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            }
            if let Some(v) = rpm_limit {
                entry.credentials.rpm_limit = v; // 0 = 不限速
            }
        }
        self.persist_credentials()?;
        Ok(())
    }

    /// 列出所有凭据当前引用的分组名（去重排序）。
    /// 用于启动迁移到 GroupManager 注册表，以及前端的引用计数显示。
    pub fn list_credential_groups(&self) -> Vec<String> {
        let entries = self.entries.lock();
        let mut set: std::collections::HashSet<String> = std::collections::HashSet::new();
        for e in entries.iter() {
            for g in &e.credentials.groups {
                if !g.is_empty() {
                    set.insert(g.clone());
                }
            }
        }
        let mut list: Vec<String> = set.into_iter().collect();
        list.sort();
        list
    }

    /// 统计指定分组被多少个凭据引用（用于分组管理页 / 删除前提示）。
    pub fn count_credentials_with_group(&self, group: &str) -> usize {
        let entries = self.entries.lock();
        entries
            .iter()
            .filter(|e| e.credentials.groups.iter().any(|g| g == group))
            .count()
    }

    /// 把所有凭据 `groups` 字段中等于 `old` 的元素改为 `new`（分组改名级联用）。
    /// 已经显式带 `new` 的凭据不会重复添加。返回受影响的凭据数。
    pub fn rename_credential_group(&self, old: &str, new: &str) -> anyhow::Result<usize> {
        let mut affected = 0usize;
        {
            let mut entries = self.entries.lock();
            for entry in entries.iter_mut() {
                let groups = &mut entry.credentials.groups;
                let mut hit = false;
                let mut already_has_new = false;
                for g in groups.iter() {
                    if g == old {
                        hit = true;
                    }
                    if g == new {
                        already_has_new = true;
                    }
                }
                if hit {
                    if already_has_new {
                        // old 和 new 共存：只去掉 old，避免重复
                        groups.retain(|g| g != old);
                    } else {
                        for g in groups.iter_mut() {
                            if g == old {
                                *g = new.to_string();
                            }
                        }
                    }
                    affected += 1;
                }
            }
        }
        if affected > 0 {
            self.persist_credentials()?;
        }
        Ok(affected)
    }

    /// 把 `name` 这个分组从所有凭据的 `groups` 字段中移除（强删分组级联用）。
    /// 返回受影响的凭据数。
    pub fn remove_credential_group(&self, name: &str) -> anyhow::Result<usize> {
        let mut affected = 0usize;
        {
            let mut entries = self.entries.lock();
            for entry in entries.iter_mut() {
                let before = entry.credentials.groups.len();
                entry.credentials.groups.retain(|g| g != name);
                if entry.credentials.groups.len() != before {
                    affected += 1;
                }
            }
        }
        if affected > 0 {
            self.persist_credentials()?;
        }
        Ok(affected)
    }

    /// 删除凭据（Admin API）
    ///
    /// # 前置条件
    /// - 凭据必须已禁用（disabled = true）
    ///
    /// # 行为
    /// 1. 验证凭据存在
    /// 2. 验证凭据已禁用
    /// 3. 从 entries 移除
    /// 4. 如果删除的是当前凭据，切换到优先级最高的可用凭据
    /// 5. 如果删除后没有凭据，将 current_id 重置为 0
    /// 6. 持久化到文件
    ///
    /// # 返回
    /// - `Ok(())` - 删除成功
    /// - `Err(_)` - 凭据不存在或持久化失败
    pub fn delete_credential(&self, id: u64) -> anyhow::Result<()> {
        let was_current = {
            let mut entries = self.entries.lock();

            // 查找凭据
            let _entry = entries
                .iter()
                .find(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;

            // 记录是否是当前凭据
            let current_id = *self.current_id.lock();
            let was_current = current_id == id;

            // 删除凭据
            entries.retain(|e| e.id != id);

            was_current
        };
        self.model_cache.lock().remove(id);

        // 如果删除的是当前凭据，切换到优先级最高的可用凭据
        if was_current {
            self.select_highest_priority();
        }

        // 如果删除后没有任何凭据，将 current_id 重置为 0（与初始化行为保持一致）
        {
            let entries = self.entries.lock();
            if entries.is_empty() {
                let mut current_id = self.current_id.lock();
                *current_id = 0;
                tracing::info!("所有凭据已删除，current_id 已重置为 0");
            }
        }

        // 持久化更改
        self.persist_credentials()?;

        // 立即回写统计数据，清除已删除凭据的残留条目
        self.save_stats();

        tracing::info!("已删除凭据 #{}", id);
        Ok(())
    }

    /// 更新指定凭据的 refreshToken（Admin API）
    ///
    /// # 前置条件
    /// - 凭据必须已禁用（disabled = true），防止意外覆盖正在使用的 Token
    ///
    /// # 行为
    /// 1. 验证凭据存在且已禁用
    /// 2. 验证新 refreshToken 格式
    /// 3. 更新 refreshToken
    /// 4. 重置 refresh_failure_count（保持 disabled 状态，让用户手动启用）
    /// 5. 持久化到文件
    pub fn update_refresh_token(
        &self,
        id: u64,
        new_refresh_token: String,
        new_access_token: Option<String>,
        new_expires_at: Option<String>,
    ) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();

            // 用索引定位，避免两次线性扫描和后续 unwrap
            let idx = entries
                .iter()
                .position(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;

            if !entries[idx].disabled {
                anyhow::bail!(
                    "只能为已禁用的凭据更新 refreshToken（请先禁用凭据 #{}）",
                    id
                );
            }

            // 验证新 refreshToken 格式
            let tmp_creds = KiroCredentials {
                refresh_token: Some(new_refresh_token.clone()),
                ..entries[idx].credentials.clone()
            };
            validate_refresh_token(&tmp_creds)?;

            // 检查是否与现有其他凭据重复
            let new_hash = sha256_hex(&new_refresh_token);
            let duplicate = entries.iter().enumerate().any(|(i, e)| {
                i != idx
                    && e.credentials
                        .refresh_token
                        .as_ref()
                        .map(|t| sha256_hex(t) == new_hash)
                        .unwrap_or(false)
            });
            if duplicate {
                anyhow::bail!("refreshToken 与其他凭据重复");
            }

            let entry = &mut entries[idx];
            entry.credentials.refresh_token = Some(new_refresh_token);
            // 若调用方提供了 accessToken（来自导入/导出），则直接保留，无需立即调认证服务器
            // 否则清空，下次使用时系统会自动刷新
            entry.credentials.access_token = new_access_token;
            entry.credentials.expires_at = new_expires_at;
            entry.refresh_failure_count = 0;
        }
        self.persist_credentials()?;
        tracing::info!("凭据 #{} refreshToken 已更新", id);
        Ok(())
    }

    /// 更新 external_idp 重新登录拿到的 token 和刷新元数据。
    ///
    /// # 前置条件
    /// - 凭据必须已禁用（disabled = true），与 [`update_refresh_token`] 保持一致。
    pub fn update_external_idp_relogin(
        &self,
        id: u64,
        new_refresh_token: String,
        new_access_token: Option<String>,
        new_expires_at: Option<String>,
        client_id: String,
        token_endpoint: String,
        issuer_url: String,
        scopes: String,
    ) -> anyhow::Result<()> {
        {
            let mut entries = self.entries.lock();
            let idx = entries
                .iter()
                .position(|e| e.id == id)
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?;

            if !entries[idx].disabled {
                anyhow::bail!(
                    "只能为已禁用的凭据更新 external_idp Token（请先禁用凭据 #{}）",
                    id
                );
            }

            let tmp_creds = KiroCredentials {
                refresh_token: Some(new_refresh_token.clone()),
                auth_method: Some("external_idp".to_string()),
                provider: Some("AzureAD".to_string()),
                client_id: Some(client_id.clone()),
                client_secret: None,
                token_endpoint: Some(token_endpoint.clone()),
                issuer_url: Some(issuer_url.clone()),
                scopes: Some(scopes.clone()),
                ..entries[idx].credentials.clone()
            };
            validate_refresh_token(&tmp_creds)?;

            let new_hash = sha256_hex(&new_refresh_token);
            let duplicate = entries.iter().enumerate().any(|(i, e)| {
                i != idx
                    && e.credentials
                        .refresh_token
                        .as_ref()
                        .map(|t| sha256_hex(t) == new_hash)
                        .unwrap_or(false)
            });
            if duplicate {
                anyhow::bail!("refreshToken 与其他凭据重复");
            }

            let entry = &mut entries[idx];
            entry.credentials.refresh_token = Some(new_refresh_token);
            entry.credentials.access_token = new_access_token;
            entry.credentials.expires_at = new_expires_at;
            entry.credentials.auth_method = Some("external_idp".to_string());
            entry.credentials.provider = Some("AzureAD".to_string());
            entry.credentials.client_id = Some(client_id);
            entry.credentials.client_secret = None;
            entry.credentials.token_endpoint = Some(token_endpoint);
            entry.credentials.issuer_url = Some(issuer_url);
            entry.credentials.scopes = Some(scopes);
            entry.refresh_failure_count = 0;
        }
        self.persist_credentials()?;
        tracing::info!("凭据 #{} external_idp Token 已更新", id);
        Ok(())
    }

    /// 强制刷新指定凭据的 Token（Admin API）
    ///
    /// 无条件调用上游 API 重新获取 access token，不检查是否过期。
    /// 适用于排查问题、Token 异常但未过期、主动更新凭据状态等场景。
    pub async fn force_refresh_token_for(&self, id: u64) -> anyhow::Result<()> {
        let credentials = {
            let entries = self.entries.lock();
            entries
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.credentials.clone())
                .ok_or_else(|| anyhow::anyhow!("凭据不存在: {}", id))?
        };

        // 获取刷新锁防止并发刷新
        let _guard = self.refresh_lock.lock().await;

        // 无条件调用 refresh_token
        let global_proxy = self.proxy.lock().clone();
        let effective_proxy = credentials.effective_proxy(global_proxy.as_ref());
        let new_creds = refresh_token(&credentials, &self.config, effective_proxy.as_ref()).await?;

        // 更新 entries 中对应凭据
        {
            let mut entries = self.entries.lock();
            if let Some(entry) = entries.iter_mut().find(|e| e.id == id) {
                entry.credentials = new_creds;
                entry.refresh_failure_count = 0;
            }
        }

        // 持久化
        if let Err(e) = self.persist_credentials() {
            tracing::warn!("强制刷新 Token 后持久化失败: {}", e);
        }

        tracing::info!("凭据 #{} Token 已强制刷新", id);
        Ok(())
    }

    /// 获取负载均衡模式（Admin API）
    pub fn get_load_balancing_mode(&self) -> String {
        self.load_balancing_mode.lock().clone()
    }

    /// 获取普通 429 重试策略（Admin API / Provider）。
    pub fn get_retry_policy(
        &self,
    ) -> anyhow::Result<(RetryMode, Option<RetryPolicy>, RetryPolicy)> {
        let mode = *self.retry_mode.lock();
        let custom = self.retry_policy.lock().clone();
        let effective = RetryPolicy::effective(mode, custom.as_ref())?;
        Ok((mode, custom, effective))
    }

    /// 设置普通 429 重试策略（Admin API）。
    pub fn set_retry_policy(
        &self,
        mode: RetryMode,
        custom: Option<RetryPolicy>,
    ) -> anyhow::Result<()> {
        RetryPolicy::effective(mode, custom.as_ref())?;

        let previous_mode = *self.retry_mode.lock();
        let previous_custom = self.retry_policy.lock().clone();
        if previous_mode == mode && previous_custom == custom {
            return Ok(());
        }

        *self.retry_mode.lock() = mode;
        *self.retry_policy.lock() = custom.clone();

        if mode == RetryMode::Failover {
            let mut entries = self.entries.lock();
            for entry in entries.iter_mut() {
                entry.rate_limited_until = None;
            }
        }

        if let Err(err) = self.persist_retry_policy(mode, custom.as_ref()) {
            *self.retry_mode.lock() = previous_mode;
            *self.retry_policy.lock() = previous_custom;
            return Err(err);
        }

        tracing::info!("普通 429 重试策略已设置为: {}", mode);
        Ok(())
    }

    fn persist_retry_policy(
        &self,
        mode: RetryMode,
        custom: Option<&RetryPolicy>,
    ) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，普通 429 重试策略仅在当前进程生效");
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.retry_mode = mode;
        config.retry_policy = custom.cloned();
        config
            .save()
            .with_context(|| format!("持久化普通 429 重试策略失败: {}", config_path.display()))?;

        Ok(())
    }

    fn persist_load_balancing_mode(&self, mode: &str) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，负载均衡模式仅在当前进程生效: {}", mode);
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.load_balancing_mode = mode.to_string();
        config
            .save()
            .with_context(|| format!("持久化负载均衡模式失败: {}", config_path.display()))?;

        Ok(())
    }

    /// 设置负载均衡模式（Admin API）
    pub fn set_load_balancing_mode(&self, mode: String) -> anyhow::Result<()> {
        // 验证模式值
        if mode != "priority" && mode != "balanced" && mode != "least_conn" {
            anyhow::bail!("无效的负载均衡模式: {}", mode);
        }

        let previous_mode = self.get_load_balancing_mode();
        if previous_mode == mode {
            return Ok(());
        }

        *self.load_balancing_mode.lock() = mode.clone();

        if let Err(err) = self.persist_load_balancing_mode(&mode) {
            *self.load_balancing_mode.lock() = previous_mode;
            return Err(err);
        }

        tracing::info!("负载均衡模式已设置为: {}", mode);
        Ok(())
    }

    pub fn get_proxy_balancing_mode(&self) -> String {
        self.proxy_balancing_mode.lock().clone()
    }

    fn persist_proxy_balancing_mode(&self, mode: &str) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，代理均衡模式仅在当前进程生效: {}", mode);
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.proxy_balancing_mode = mode.to_string();
        config
            .save()
            .with_context(|| format!("持久化代理均衡模式失败: {}", config_path.display()))?;

        Ok(())
    }

    /// 设置代理均衡模式（Admin API）
    pub fn set_proxy_balancing_mode(&self, mode: String) -> anyhow::Result<()> {
        if mode != "sticky" && mode != "round_robin" && mode != "least_load" {
            anyhow::bail!("无效的代理均衡模式: {}", mode);
        }

        let previous_mode = self.get_proxy_balancing_mode();
        if previous_mode == mode {
            return Ok(());
        }

        *self.proxy_balancing_mode.lock() = mode.clone();

        if let Err(err) = self.persist_proxy_balancing_mode(&mode) {
            *self.proxy_balancing_mode.lock() = previous_mode;
            return Err(err);
        }

        tracing::info!("代理均衡模式已设置为: {}", mode);
        Ok(())
    }

    /// 获取账号级风控故障转移配置（Admin API）
    pub fn get_account_throttle_failover(&self) -> bool {
        self.account_throttle_failover.load(Ordering::Relaxed)
    }

    /// 获取账号级风控冷却时长秒数（Admin API）
    pub fn get_account_throttle_cooldown_secs(&self) -> u64 {
        self.account_throttle_cooldown_secs.load(Ordering::Relaxed)
    }

    /// 获取账号级速率类 429 冷却时长秒数（Admin API）
    pub fn get_account_rate_limit_cooldown_secs(&self) -> u64 {
        self.account_rate_limit_cooldown_secs.load(Ordering::Relaxed)
    }

    /// 指定类型的账号级 429 应冷却多久。
    pub fn account_throttle_cooldown(&self, kind: AccountThrottleKind) -> StdDuration {
        let secs = match kind {
            AccountThrottleKind::RiskControl => self.get_account_throttle_cooldown_secs(),
            AccountThrottleKind::RateLimit => self.get_account_rate_limit_cooldown_secs(),
        };
        StdDuration::from_secs(secs.max(1))
    }

    /// 账号级 429 冷却前需要的命中次数（Admin API）
    pub fn get_account_throttle_min_hits(&self) -> u32 {
        self.account_throttle_min_hits.load(Ordering::Relaxed)
    }

    /// 账号级 429 未达阈值时的原号退避毫秒数（Admin API）
    pub fn get_account_throttle_retry_delay_ms(&self) -> u64 {
        self.account_throttle_retry_delay_ms.load(Ordering::Relaxed)
    }

    /// 账号级 429 命中计数窗口秒数（Admin API）
    pub fn get_account_throttle_hit_window_secs(&self) -> u64 {
        self.account_throttle_hit_window_secs.load(Ordering::Relaxed)
    }

    /// 非账号级 429 是否在网关内重试。
    pub fn model_api_429_retry_enabled(&self) -> bool {
        self.model_api_429_retry_enabled.load(Ordering::Relaxed)
    }

    /// 热切换非账号级 429 网关内重试开关，并持久化到 config.json（Admin API）。
    pub fn set_model_api_429_retry_enabled(&self, enabled: bool) -> anyhow::Result<()> {
        let previous = self
            .model_api_429_retry_enabled
            .swap(enabled, Ordering::Relaxed);
        if let Err(err) = self.persist_config("容量类 429 重试配置", |config| {
            config.model_api_429_retry_enabled = enabled;
        }) {
            self.model_api_429_retry_enabled
                .store(previous, Ordering::Relaxed);
            return Err(err);
        }
        tracing::info!("容量类 429 网关内重试已更新: enabled={}", enabled);
        Ok(())
    }

    /// 当前上游超时设置
    pub fn upstream_timeouts(&self) -> UpstreamTimeouts {
        *self.upstream_timeouts.lock()
    }

    /// 上游超时版本号（每次修改递增）
    pub fn upstream_timeouts_generation(&self) -> u64 {
        self.upstream_timeouts_generation.load(Ordering::Acquire)
    }

    /// 更新上游超时并持久化（Admin API）。`None` 表示不修改。
    ///
    /// 范围：连接 1..=300 秒，读取 1..=3600 秒，总时长 0（不限）或 10..=86400 秒。
    /// 新值只作用于之后新建的 HTTP Client；provider 发现版本号变化后会重建 Client，
    /// 正在进行中的请求不受影响。
    pub fn set_upstream_timeouts(
        &self,
        connect_secs: Option<u64>,
        read_secs: Option<u64>,
        total_secs: Option<u64>,
    ) -> anyhow::Result<UpstreamTimeouts> {
        if let Some(v) = connect_secs
            && !(1..=300).contains(&v)
        {
            anyhow::bail!("connectTimeoutSecs 必须在 1..=300 之间");
        }
        if let Some(v) = read_secs
            && !(1..=3600).contains(&v)
        {
            anyhow::bail!("readTimeoutSecs 必须在 1..=3600 之间");
        }
        if let Some(v) = total_secs
            && v != 0
            && !(10..=86400).contains(&v)
        {
            anyhow::bail!("totalTimeoutSecs 必须为 0（不限）或在 10..=86400 之间");
        }
        let mut guard = self.upstream_timeouts.lock();
        let previous = *guard;
        let next = UpstreamTimeouts {
            connect_secs: connect_secs.unwrap_or(previous.connect_secs),
            read_secs: read_secs.unwrap_or(previous.read_secs),
            total_secs: total_secs.unwrap_or(previous.total_secs),
        };
        if next == previous {
            return Ok(next);
        }
        self.persist_config("上游超时配置", |config| {
            config.upstream_connect_timeout_secs = next.connect_secs;
            config.upstream_read_timeout_secs = next.read_secs;
            config.upstream_total_timeout_secs = next.total_secs;
        })?;
        *guard = next;
        self.upstream_timeouts_generation
            .fetch_add(1, Ordering::AcqRel);
        tracing::info!(
            "上游超时已更新: connect={}s, read={}s, total={}s",
            next.connect_secs,
            next.read_secs,
            next.total_secs
        );
        Ok(next)
    }

    /// 自愈与封禁识别配置快照（Admin API）
    pub fn self_heal_settings(&self) -> SelfHealSettings {
        let (max_rounds_observed, total_count) = {
            let entries = self.entries.lock();
            (
                entries
                    .iter()
                    .map(|e| e.self_heal_consecutive_rounds)
                    .max()
                    .unwrap_or(0),
                entries.iter().map(|e| e.self_heal_total_count).sum(),
            )
        };
        SelfHealSettings {
            suspended_detection_enabled: self.suspended_detection_enabled(),
            suspended_ban_keywords: self.suspended_ban_keywords.lock().clone(),
            enabled: self.self_heal_enabled.load(Ordering::Relaxed),
            min_interval_secs: self.self_heal_min_interval_secs.load(Ordering::Relaxed),
            max_consecutive_rounds: self.self_heal_max_consecutive_rounds.load(Ordering::Relaxed),
            consecutive_rounds: max_rounds_observed,
            total_count,
        }
    }

    /// 更新自愈与封禁识别配置并持久化（Admin API）。`None` 表示不修改。
    ///
    /// 范围：最小间隔 0..=86400 秒，连续轮数 0..=1000（0 表示不限），关键词最多 100 条、
    /// 单条不超过 200 字符。持久化失败时回滚内存值。
    pub fn set_self_heal_config(
        &self,
        suspended_detection_enabled: Option<bool>,
        suspended_ban_keywords: Option<Vec<String>>,
        enabled: Option<bool>,
        min_interval_secs: Option<u64>,
        max_consecutive_rounds: Option<u32>,
    ) -> anyhow::Result<()> {
        if let Some(v) = min_interval_secs
            && v > 86400
        {
            anyhow::bail!("minIntervalSecs 必须在 0..=86400 之间");
        }
        if let Some(v) = max_consecutive_rounds
            && v > 1000
        {
            anyhow::bail!("maxConsecutiveRounds 必须在 0..=1000 之间");
        }
        let keywords = match suspended_ban_keywords {
            Some(list) => {
                if list.len() > 100 {
                    anyhow::bail!("suspendedBanKeywords 最多 100 条");
                }
                if list.iter().any(|k| k.trim().chars().count() > 200) {
                    anyhow::bail!("单个封禁关键词不能超过 200 个字符");
                }
                Some(normalize_ban_keywords(&list))
            }
            None => None,
        };

        let prev_detection = self.suspended_detection_enabled.load(Ordering::Relaxed);
        let prev_keywords = self.suspended_ban_keywords.lock().clone();
        let prev_enabled = self.self_heal_enabled.load(Ordering::Relaxed);
        let prev_interval = self.self_heal_min_interval_secs.load(Ordering::Relaxed);
        let prev_rounds = self.self_heal_max_consecutive_rounds.load(Ordering::Relaxed);

        let next_detection = suspended_detection_enabled.unwrap_or(prev_detection);
        let next_keywords = keywords.unwrap_or_else(|| prev_keywords.clone());
        let next_enabled = enabled.unwrap_or(prev_enabled);
        let next_interval = min_interval_secs.unwrap_or(prev_interval);
        let next_rounds = max_consecutive_rounds.unwrap_or(prev_rounds);

        self.suspended_detection_enabled
            .store(next_detection, Ordering::Relaxed);
        *self.suspended_ban_keywords.lock() = next_keywords.clone();
        self.self_heal_enabled.store(next_enabled, Ordering::Relaxed);
        self.self_heal_min_interval_secs
            .store(next_interval, Ordering::Relaxed);
        self.self_heal_max_consecutive_rounds
            .store(next_rounds, Ordering::Relaxed);

        let persisted = self.persist_config("自愈与封禁识别配置", |config| {
            config.suspended_detection_enabled = next_detection;
            config.suspended_ban_keywords = next_keywords.clone();
            config.self_heal_enabled = next_enabled;
            config.self_heal_min_interval_secs = next_interval;
            config.self_heal_max_consecutive_rounds = next_rounds;
        });
        if let Err(err) = persisted {
            self.suspended_detection_enabled
                .store(prev_detection, Ordering::Relaxed);
            *self.suspended_ban_keywords.lock() = prev_keywords;
            self.self_heal_enabled.store(prev_enabled, Ordering::Relaxed);
            self.self_heal_min_interval_secs
                .store(prev_interval, Ordering::Relaxed);
            self.self_heal_max_consecutive_rounds
                .store(prev_rounds, Ordering::Relaxed);
            return Err(err);
        }
        tracing::info!(
            "自愈与封禁识别配置已更新: detection={}, keywords={}, self_heal={}, interval={}s, max_rounds={}",
            next_detection,
            next_keywords.len(),
            next_enabled,
            next_interval,
            next_rounds
        );
        Ok(())
    }

    /// 重新加载 config.json，应用修改后保存。配置路径未知时只在当前进程生效。
    fn persist_config(&self, what: &str, apply: impl FnOnce(&mut Config)) -> anyhow::Result<()> {
        use anyhow::Context;

        let Some(config_path) = self.config.config_path() else {
            tracing::warn!("配置文件路径未知，{}仅在当前进程生效", what);
            return Ok(());
        };
        let mut config = Config::load(config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        apply(&mut config);
        config
            .save()
            .with_context(|| format!("持久化{}失败: {}", what, config_path.display()))
    }

    /// 设置账号级风控配置（Admin API）
    ///
    /// 任一字段为 `None` 表示不修改。写盘失败时回滚内存值。
    pub fn set_account_throttle_config(&self, update: AccountThrottleUpdate) -> anyhow::Result<()> {
        if let Some(secs) = update.cooldown_secs
            && !(1..=86_400).contains(&secs)
        {
            anyhow::bail!("冷却时长必须在 1..=86400 秒内: {}", secs);
        }
        if let Some(secs) = update.rate_limit_cooldown_secs
            && !(1..=3_600).contains(&secs)
        {
            anyhow::bail!("速率类 429 冷却时长必须在 1..=3600 秒内: {}", secs);
        }
        if let Some(hits) = update.min_hits
            && !(1..=100).contains(&hits)
        {
            anyhow::bail!("命中阈值必须在 1..=100 内: {}", hits);
        }
        if let Some(ms) = update.retry_delay_ms
            && ms > 60_000
        {
            anyhow::bail!("退避时长必须在 0..=60000 毫秒内: {}", ms);
        }
        if let Some(secs) = update.hit_window_secs
            && !(1..=3_600).contains(&secs)
        {
            anyhow::bail!("命中窗口必须在 1..=3600 秒内: {}", secs);
        }

        let prev = self.account_throttle_settings();
        let next = AccountThrottleSettings {
            failover: update.failover.unwrap_or(prev.failover),
            cooldown_secs: update.cooldown_secs.unwrap_or(prev.cooldown_secs),
            rate_limit_cooldown_secs: update
                .rate_limit_cooldown_secs
                .unwrap_or(prev.rate_limit_cooldown_secs),
            min_hits: update.min_hits.unwrap_or(prev.min_hits),
            retry_delay_ms: update.retry_delay_ms.unwrap_or(prev.retry_delay_ms),
            hit_window_secs: update.hit_window_secs.unwrap_or(prev.hit_window_secs),
        };
        if next == prev {
            return Ok(());
        }

        self.store_account_throttle_settings(next);
        if let Err(err) = self.persist_account_throttle_config(next) {
            self.store_account_throttle_settings(prev);
            return Err(err);
        }

        tracing::info!(
            "账号级风控配置已更新: failover={}, cooldown_secs={}, rate_limit_cooldown_secs={}, min_hits={}, retry_delay_ms={}, hit_window_secs={}",
            next.failover,
            next.cooldown_secs,
            next.rate_limit_cooldown_secs,
            next.min_hits,
            next.retry_delay_ms,
            next.hit_window_secs
        );
        Ok(())
    }

    fn account_throttle_settings(&self) -> AccountThrottleSettings {
        AccountThrottleSettings {
            failover: self.get_account_throttle_failover(),
            cooldown_secs: self.get_account_throttle_cooldown_secs(),
            rate_limit_cooldown_secs: self.get_account_rate_limit_cooldown_secs(),
            min_hits: self.get_account_throttle_min_hits(),
            retry_delay_ms: self.get_account_throttle_retry_delay_ms(),
            hit_window_secs: self.get_account_throttle_hit_window_secs(),
        }
    }

    fn store_account_throttle_settings(&self, settings: AccountThrottleSettings) {
        self.account_throttle_failover
            .store(settings.failover, Ordering::Relaxed);
        self.account_throttle_cooldown_secs
            .store(settings.cooldown_secs, Ordering::Relaxed);
        self.account_rate_limit_cooldown_secs
            .store(settings.rate_limit_cooldown_secs, Ordering::Relaxed);
        self.account_throttle_min_hits
            .store(settings.min_hits, Ordering::Relaxed);
        self.account_throttle_retry_delay_ms
            .store(settings.retry_delay_ms, Ordering::Relaxed);
        self.account_throttle_hit_window_secs
            .store(settings.hit_window_secs, Ordering::Relaxed);
    }

    fn persist_account_throttle_config(&self, settings: AccountThrottleSettings) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，账号级风控配置仅在当前进程生效");
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.account_throttle_failover = settings.failover;
        config.account_throttle_cooldown_secs = settings.cooldown_secs;
        config.account_rate_limit_cooldown_secs = settings.rate_limit_cooldown_secs;
        config.account_throttle_min_hits = settings.min_hits;
        config.account_throttle_retry_delay_ms = settings.retry_delay_ms;
        config.account_throttle_hit_window_secs = settings.hit_window_secs;
        config
            .save()
            .with_context(|| format!("持久化账号级风控配置失败: {}", config_path.display()))?;

        Ok(())
    }

    /// 更新会话粘性路由配置并持久化到 config.json（Admin API）。
    ///
    /// `None` 表示不修改；TTL 范围 60..=86400。持久化失败时回滚内存值。
    pub fn set_session_affinity_config(
        &self,
        enabled: Option<bool>,
        ttl_secs: Option<u64>,
    ) -> anyhow::Result<()> {
        use anyhow::Context;

        if let Some(ttl) = ttl_secs
            && !(60..=86400).contains(&ttl)
        {
            anyhow::bail!("ttlSecs 必须在 60..=86400 之间");
        }
        let prev_enabled = self.session_affinity.is_enabled();
        let prev_ttl = self.session_affinity.ttl_secs();
        let new_enabled = enabled.unwrap_or(prev_enabled);
        let new_ttl = ttl_secs.unwrap_or(prev_ttl);
        self.session_affinity.set_enabled(new_enabled);
        self.session_affinity.set_ttl_secs(new_ttl);

        let persist = || -> anyhow::Result<()> {
            let Some(config_path) = self.config.config_path() else {
                tracing::warn!("配置文件路径未知，会话粘性配置仅在当前进程生效");
                return Ok(());
            };
            let mut config = Config::load(config_path)
                .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
            config.session_affinity_enabled = new_enabled;
            config.session_affinity_ttl_secs = new_ttl;
            config
                .save()
                .with_context(|| format!("持久化会话粘性配置失败: {}", config_path.display()))
        };
        if let Err(err) = persist() {
            self.session_affinity.set_enabled(prev_enabled);
            self.session_affinity.set_ttl_secs(prev_ttl);
            return Err(err);
        }
        tracing::info!(
            "会话粘性配置已更新: enabled={}, ttl_secs={}",
            new_enabled,
            new_ttl
        );
        Ok(())
    }

    /// 是否允许在上游月度额度重置后自动恢复 QuotaExceeded 凭据（Admin API）
    pub fn quota_reset_recovery_enabled(&self) -> bool {
        self.quota_reset_recovery_enabled.load(Ordering::Relaxed)
    }

    /// 更新月度额度自动恢复开关，并持久化到 config.json（Admin API）
    pub fn set_quota_reset_recovery_enabled(&self, enabled: bool) -> anyhow::Result<()> {
        let previous = self
            .quota_reset_recovery_enabled
            .swap(enabled, Ordering::Relaxed);
        if previous == enabled {
            return Ok(());
        }

        if let Err(err) = self.persist_quota_reset_recovery_enabled(enabled) {
            // 回滚内存值
            self.quota_reset_recovery_enabled
                .store(previous, Ordering::Relaxed);
            return Err(err);
        }

        tracing::info!("月度额度自动恢复配置已更新: enabled={}", enabled);
        Ok(())
    }

    fn persist_quota_reset_recovery_enabled(&self, enabled: bool) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，月度额度自动恢复配置仅在当前进程生效");
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.quota_reset_recovery_enabled = enabled;
        config
            .save()
            .with_context(|| format!("持久化月度额度自动恢复配置失败: {}", config_path.display()))?;

        Ok(())
    }
}

impl MultiTokenManager {
    /// 当前工具兼容模式（请求转换时实时读取，Admin API 切换后立即生效）
    pub fn tool_compatibility_mode(&self) -> ToolCompatibilityMode {
        *self.tool_compatibility_mode.lock()
    }

    /// 热切换工具兼容模式，并持久化到 config.json；持久化失败时内存值不变。
    pub fn set_tool_compatibility_mode(&self, mode: ToolCompatibilityMode) -> anyhow::Result<()> {
        let mut current = self.tool_compatibility_mode.lock();
        if *current == mode {
            return Ok(());
        }
        self.persist_tool_compatibility_mode(mode)?;
        *current = mode;
        tracing::info!("工具兼容模式已更新: {:?}", mode);
        Ok(())
    }

    fn persist_tool_compatibility_mode(&self, mode: ToolCompatibilityMode) -> anyhow::Result<()> {
        use anyhow::Context;

        let config_path = match self.config.config_path() {
            Some(path) => path.to_path_buf(),
            None => {
                tracing::warn!("配置文件路径未知，工具兼容模式仅在当前进程生效");
                return Ok(());
            }
        };

        let mut config = Config::load(&config_path)
            .with_context(|| format!("重新加载配置失败: {}", config_path.display()))?;
        config.tool_compatibility_mode = mode;
        config
            .save()
            .with_context(|| format!("持久化工具兼容模式失败: {}", config_path.display()))?;
        Ok(())
    }
}

impl Drop for MultiTokenManager {
    fn drop(&mut self) {
        if self.stats_dirty.load(Ordering::Relaxed) {
            self.save_stats();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn test_is_token_expired_with_expired_token() {
        let mut credentials = KiroCredentials::default();
        credentials.expires_at = Some("2020-01-01T00:00:00Z".to_string());
        assert!(is_token_expired(&credentials));
    }

    #[test]
    fn test_is_token_expired_with_valid_token() {
        let mut credentials = KiroCredentials::default();
        let future = Utc::now() + Duration::hours(1);
        credentials.expires_at = Some(future.to_rfc3339());
        assert!(!is_token_expired(&credentials));
    }

    #[test]
    fn test_is_token_expired_within_5_minutes() {
        let mut credentials = KiroCredentials::default();
        let expires = Utc::now() + Duration::minutes(3);
        credentials.expires_at = Some(expires.to_rfc3339());
        assert!(is_token_expired(&credentials));
    }

    #[test]
    fn test_is_token_expired_no_expires_at() {
        let credentials = KiroCredentials::default();
        assert!(is_token_expired(&credentials));
    }

    #[test]
    fn test_is_token_expiring_soon_within_10_minutes() {
        let mut credentials = KiroCredentials::default();
        let expires = Utc::now() + Duration::minutes(8);
        credentials.expires_at = Some(expires.to_rfc3339());
        assert!(is_token_expiring_soon(&credentials));
    }

    #[test]
    fn test_is_token_expiring_soon_beyond_10_minutes() {
        let mut credentials = KiroCredentials::default();
        let expires = Utc::now() + Duration::minutes(15);
        credentials.expires_at = Some(expires.to_rfc3339());
        assert!(!is_token_expiring_soon(&credentials));
    }

    #[test]
    fn test_validate_refresh_token_missing() {
        let credentials = KiroCredentials::default();
        let result = validate_refresh_token(&credentials);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_refresh_token_valid() {
        let mut credentials = KiroCredentials::default();
        credentials.refresh_token = Some("a".repeat(150));
        let result = validate_refresh_token(&credentials);
        assert!(result.is_ok());
    }

    #[test]
    fn test_sha256_hex() {
        let result = sha256_hex("test");
        assert_eq!(
            result,
            "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
        );
    }

    #[tokio::test]
    async fn test_refresh_token_rejects_api_key_credential() {
        let config = Config::default();
        let mut credentials = KiroCredentials::default();
        credentials.kiro_api_key = Some("ksk_test_key_123".to_string());
        credentials.auth_method = Some("api_key".to_string());

        let result = refresh_token(&credentials, &config, None).await;

        assert!(result.is_err(), "API Key 凭据应被 refresh_token 拒绝");
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("API Key 凭据不支持刷新"),
            "期望错误消息包含 'API Key 凭据不支持刷新'，实际: {}",
            err_msg
        );
    }

    #[tokio::test]
    async fn test_add_credential_reject_duplicate_refresh_token() {
        let config = Config::default();

        let mut existing = KiroCredentials::default();
        existing.refresh_token = Some("a".repeat(150));

        let manager = MultiTokenManager::new(config, vec![existing], None, None, false).unwrap();

        let mut duplicate = KiroCredentials::default();
        duplicate.refresh_token = Some("a".repeat(150));

        let result = manager.add_credential(duplicate).await;
        assert!(result.is_err());
        assert!(result.err().unwrap().to_string().contains("凭据已存在"));
    }

    #[tokio::test]
    async fn test_add_credential_api_key_success() {
        let config = Config::default();
        let manager = MultiTokenManager::new(config, vec![], None, None, false).unwrap();

        let mut api_key_cred = KiroCredentials::default();
        api_key_cred.kiro_api_key = Some("ksk_test_key_123".to_string());
        api_key_cred.auth_method = Some("api_key".to_string());

        let result = manager.add_credential(api_key_cred).await;
        assert!(result.is_ok());
        let id = result.unwrap();
        assert!(id > 0);
        assert_eq!(manager.snapshot().total, 1);
        assert_eq!(manager.available_count(), 1);
    }

    #[tokio::test]
    async fn test_add_credential_reject_duplicate_api_key() {
        let config = Config::default();

        let mut existing = KiroCredentials::default();
        existing.kiro_api_key = Some("ksk_existing_key".to_string());
        existing.auth_method = Some("api_key".to_string());

        let manager = MultiTokenManager::new(config, vec![existing], None, None, false).unwrap();

        let mut duplicate = KiroCredentials::default();
        duplicate.kiro_api_key = Some("ksk_existing_key".to_string());
        duplicate.auth_method = Some("api_key".to_string());

        let result = manager.add_credential(duplicate).await;
        assert!(result.is_err());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("kiroApiKey 重复")
        );
    }

    #[tokio::test]
    async fn test_add_credential_api_key_empty_rejected() {
        let config = Config::default();
        let manager = MultiTokenManager::new(config, vec![], None, None, false).unwrap();

        let mut cred = KiroCredentials::default();
        cred.kiro_api_key = Some(String::new());
        cred.auth_method = Some("api_key".to_string());

        let result = manager.add_credential(cred).await;
        assert!(result.is_err());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("kiroApiKey 为空")
        );
    }

    #[tokio::test]
    async fn test_add_credential_api_key_missing_key_rejected() {
        let config = Config::default();
        let manager = MultiTokenManager::new(config, vec![], None, None, false).unwrap();

        let mut cred = KiroCredentials::default();
        cred.auth_method = Some("api_key".to_string());
        // kiro_api_key is None

        let result = manager.add_credential(cred).await;
        assert!(result.is_err());
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("缺少 kiroApiKey")
        );
    }

    #[tokio::test]
    async fn test_add_credential_api_key_and_oauth_coexist() {
        let config = Config::default();

        let mut oauth_cred = KiroCredentials::default();
        oauth_cred.refresh_token = Some("a".repeat(150));

        let manager = MultiTokenManager::new(config, vec![oauth_cred], None, None, false).unwrap();

        let mut api_key_cred = KiroCredentials::default();
        api_key_cred.kiro_api_key = Some("ksk_new_key".to_string());
        api_key_cred.auth_method = Some("api_key".to_string());

        let result = manager.add_credential(api_key_cred).await;
        assert!(result.is_ok());
        assert_eq!(manager.snapshot().total, 2);
        assert_eq!(manager.available_count(), 2);
    }

    // MultiTokenManager 测试

    #[test]
    fn test_multi_token_manager_new() {
        let config = Config::default();
        let mut cred1 = KiroCredentials::default();
        cred1.priority = 0;
        let mut cred2 = KiroCredentials::default();
        cred2.priority = 1;

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();
        assert_eq!(manager.snapshot().total, 2);
        assert_eq!(manager.available_count(), 2);
    }

    #[test]
    fn test_multi_token_manager_empty_credentials() {
        let config = Config::default();
        let result = MultiTokenManager::new(config, vec![], None, None, false);
        // 支持 0 个凭据启动（可通过管理面板添加）
        assert!(result.is_ok());
        let manager = result.unwrap();
        assert_eq!(manager.snapshot().total, 0);
        assert_eq!(manager.available_count(), 0);
    }

    #[test]
    fn test_multi_token_manager_duplicate_ids() {
        let config = Config::default();
        let mut cred1 = KiroCredentials::default();
        cred1.id = Some(1);
        let mut cred2 = KiroCredentials::default();
        cred2.id = Some(1); // 重复 ID

        let result = MultiTokenManager::new(config, vec![cred1, cred2], None, None, false);
        assert!(result.is_err());
        let err_msg = result.err().unwrap().to_string();
        assert!(
            err_msg.contains("重复的凭据 ID"),
            "错误消息应包含 '重复的凭据 ID'，实际: {}",
            err_msg
        );
    }

    #[test]
    fn test_multi_token_manager_api_key_missing_kiro_api_key_auto_disabled() {
        let config = Config::default();

        // auth_method=api_key 但缺少 kiro_api_key → 应被自动禁用
        let mut bad_cred = KiroCredentials::default();
        bad_cred.auth_method = Some("api_key".to_string());
        // kiro_api_key 保持 None

        let mut good_cred = KiroCredentials::default();
        good_cred.refresh_token = Some("valid_token".to_string());

        let manager =
            MultiTokenManager::new(config, vec![bad_cred, good_cred], None, None, false).unwrap();
        assert_eq!(manager.snapshot().total, 2);
        assert_eq!(manager.available_count(), 1); // bad_cred 被禁用，只剩 1 个可用
    }

    #[test]
    fn test_multi_token_manager_api_key_with_kiro_api_key_not_disabled() {
        let config = Config::default();

        // auth_method=api_key 且有 kiro_api_key → 不应被禁用
        let mut cred = KiroCredentials::default();
        cred.auth_method = Some("api_key".to_string());
        cred.kiro_api_key = Some("ksk_test123".to_string());

        let manager = MultiTokenManager::new(config, vec![cred], None, None, false).unwrap();
        assert_eq!(manager.snapshot().total, 1);
        assert_eq!(manager.available_count(), 1);
    }

    #[test]
    fn test_multi_token_manager_report_failure() {
        let config = Config::default();
        let cred1 = KiroCredentials::default();
        let cred2 = KiroCredentials::default();

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        // 凭据会自动分配 ID（从 1 开始）
        // 前两次失败不会禁用（使用 ID 1）
        assert!(manager.report_failure(1));
        assert!(manager.report_failure(1));
        assert_eq!(manager.available_count(), 2);

        // 第三次失败会禁用第一个凭据
        assert!(manager.report_failure(1));
        assert_eq!(manager.available_count(), 1);

        // 继续失败第二个凭据（使用 ID 2）
        assert!(manager.report_failure(2));
        assert!(manager.report_failure(2));
        assert!(!manager.report_failure(2)); // 所有凭据都禁用了
        assert_eq!(manager.available_count(), 0);
    }

    #[test]
    fn test_multi_token_manager_report_success() {
        let config = Config::default();
        let cred = KiroCredentials::default();

        let manager = MultiTokenManager::new(config, vec![cred], None, None, false).unwrap();

        // 失败两次（使用 ID 1）
        manager.report_failure(1);
        manager.report_failure(1);

        // 成功后重置计数（使用 ID 1）
        manager.report_success(1);

        // 再失败两次不会禁用
        manager.report_failure(1);
        manager.report_failure(1);
        assert_eq!(manager.available_count(), 1);
    }

    #[test]
    fn refresh_rate_limit_does_not_disable_or_increment_failure_count() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![KiroCredentials::default()],
            None,
            None,
            false,
        )
        .unwrap();

        let error = anyhow::Error::new(UpstreamRateLimitError::new(Some("30".to_string())));
        let returned = manager
            .handle_token_refresh_error(1, error)
            .expect_err("429 应立即返回给调用方");

        assert!(returned.downcast_ref::<UpstreamRateLimitError>().is_some());
        let snapshot = manager.snapshot();
        let entry = &snapshot.entries[0];
        assert_eq!(entry.refresh_failure_count, 0);
        assert!(!entry.disabled);
        assert_eq!(entry.disabled_reason, None);
    }

    #[test]
    fn test_multi_token_manager_switch_to_next() {
        let config = Config::default();
        let mut cred1 = KiroCredentials::default();
        cred1.refresh_token = Some("token1".to_string());
        let mut cred2 = KiroCredentials::default();
        cred2.refresh_token = Some("token2".to_string());

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        let initial_id = manager.snapshot().current_id;

        // 切换到下一个
        assert!(manager.switch_to_next());
        assert_ne!(manager.snapshot().current_id, initial_id);
    }

    #[test]
    fn test_set_load_balancing_mode_persists_to_config_file() {
        let config_path =
            std::env::temp_dir().join(format!("kiro-load-balancing-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&config_path, r#"{"loadBalancingMode":"priority"}"#).unwrap();

        let config = Config::load(&config_path).unwrap();
        let manager =
            MultiTokenManager::new(config, vec![KiroCredentials::default()], None, None, false)
                .unwrap();

        manager
            .set_load_balancing_mode("balanced".to_string())
            .unwrap();

        let persisted = Config::load(&config_path).unwrap();
        assert_eq!(persisted.load_balancing_mode, "balanced");
        assert_eq!(manager.get_load_balancing_mode(), "balanced");

        std::fs::remove_file(&config_path).unwrap();
    }

    #[test]
    fn test_set_load_balancing_mode_least_conn_persists() {
        let config_path =
            std::env::temp_dir().join(format!("kiro-lb-least-conn-{}.json", uuid::Uuid::new_v4()));
        std::fs::write(&config_path, r#"{"loadBalancingMode":"priority"}"#).unwrap();

        let config = Config::load(&config_path).unwrap();
        let manager =
            MultiTokenManager::new(config, vec![KiroCredentials::default()], None, None, false)
                .unwrap();

        manager
            .set_load_balancing_mode("least_conn".to_string())
            .unwrap();

        let persisted = Config::load(&config_path).unwrap();
        assert_eq!(persisted.load_balancing_mode, "least_conn");
        assert_eq!(manager.get_load_balancing_mode(), "least_conn");

        // 非法模式仍应拒绝
        assert!(
            manager
                .set_load_balancing_mode("bogus".to_string())
                .is_err()
        );

        std::fs::remove_file(&config_path).unwrap();
    }

    #[test]
    fn test_set_proxy_balancing_mode_persists() {
        let config_path = std::env::temp_dir().join(format!(
            "kiro-proxy-balancing-{}.json",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&config_path, r#"{"proxyBalancingMode":"sticky"}"#).unwrap();

        let config = Config::load(&config_path).unwrap();
        let manager =
            MultiTokenManager::new(config, vec![KiroCredentials::default()], None, None, false)
                .unwrap();

        manager
            .set_proxy_balancing_mode("least_load".to_string())
            .unwrap();

        let persisted = Config::load(&config_path).unwrap();
        assert_eq!(persisted.proxy_balancing_mode, "least_load");
        assert_eq!(manager.get_proxy_balancing_mode(), "least_load");

        assert!(
            manager
                .set_proxy_balancing_mode("bogus".to_string())
                .is_err()
        );

        std::fs::remove_file(&config_path).unwrap();
    }

    #[test]
    fn test_select_least_conn_picks_min_in_flight() {
        let mut config = Config::default();
        config.load_balancing_mode = "least_conn".to_string();
        let manager = MultiTokenManager::new(
            config,
            vec![grouped_cred("a", &[]), grouped_cred("b", &[])],
            None,
            None,
            false,
        )
        .unwrap();

        // A(id1) 在途 2，B(id2) 在途 0 → 应选 B
        {
            let mut entries = manager.entries.lock();
            entries.iter_mut().find(|e| e.id == 1).unwrap().in_flight = 2;
            entries.iter_mut().find(|e| e.id == 2).unwrap().in_flight = 0;
        }
        let pick = manager.select_next_credential(None, None);
        assert_eq!(
            pick.map(|(id, _)| id),
            Some(2),
            "least_conn 应选在途最少的 B"
        );

        // 在途相等 → 平局按优先级（默认相同则按更小 id 稳定返回 A）
        {
            let mut entries = manager.entries.lock();
            entries.iter_mut().find(|e| e.id == 1).unwrap().in_flight = 1;
            entries.iter_mut().find(|e| e.id == 2).unwrap().in_flight = 1;
        }
        let pick = manager.select_next_credential(None, None);
        assert_eq!(pick.map(|(id, _)| id), Some(1), "平局应按优先级稳定选 A");
    }

    #[test]
    fn test_rpm_window_count_and_expiry() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![grouped_cred("a", &[])],
            None,
            None,
            false,
        )
        .unwrap();
        let now = Instant::now();
        {
            let mut entries = manager.entries.lock();
            let e = entries.iter_mut().find(|e| e.id == 1).unwrap();
            // 3 个过期（70s 前）+ 2 个窗口内
            for _ in 0..3 {
                e.recent_requests
                    .push_back(now - StdDuration::from_secs(70));
            }
            for _ in 0..2 {
                e.recent_requests.push_back(now);
            }
        }
        {
            let entries = manager.entries.lock();
            let e = entries.iter().find(|e| e.id == 1).unwrap();
            // 只数窗口内的 2 个（过期项不计入）
            assert_eq!(rpm_window_count(e, now), 2);
        }
        // record_request 会剔除过期项
        manager.record_request(1);
        {
            let entries = manager.entries.lock();
            let e = entries.iter().find(|e| e.id == 1).unwrap();
            // 过期 3 个被 pop，剩 2 旧窗口内 + 1 新 = 3
            assert_eq!(e.recent_requests.len(), 3);
        }
    }

    #[tokio::test]
    async fn test_local_rpm_limit_is_reported_apart_from_exhaustion() {
        let mut a = grouped_cred("a", &[]);
        a.rpm_limit = 1;
        let mut b = grouped_cred("b", &[]);
        b.rpm_limit = 2;
        let manager =
            MultiTokenManager::new(Config::default(), vec![a, b], None, None, false).unwrap();
        let now = Instant::now();
        {
            let mut entries = manager.entries.lock();
            entries[0]
                .recent_requests
                .push_back(now - StdDuration::from_secs(50));
            entries[1]
                .recent_requests
                .push_back(now - StdDuration::from_secs(20));
            entries[1]
                .recent_requests
                .push_back(now - StdDuration::from_secs(10));
        }

        let Err(err) = manager.acquire_context(None, None).await else {
            panic!("RPM 打满时不应选出凭据");
        };
        let rate_limit = err
            .downcast_ref::<UpstreamRateLimitError>()
            .expect("RPM 打满应回本地限流错误");
        assert!(rate_limit.is_local(), "网关自己的 RPM 限流不能记成上游限流");
        // #1 约 10 秒后可用，#2 约 40 秒后可用，取较早者
        let secs: u64 = rate_limit.retry_after().unwrap().parse().unwrap();
        assert!((9..=11).contains(&secs), "retry_after={secs}");

        // 有凭据是被禁用（而非 RPM）挡住时，仍按凭据耗尽处理
        manager.entries.lock()[0].disabled = true;
        manager.entries.lock()[1].recent_requests.clear();
        manager.entries.lock()[1].disabled = true;
        let Err(err) = manager.acquire_context(None, None).await else {
            panic!("全部禁用时不应选出凭据");
        };
        assert!(err.downcast_ref::<UpstreamRateLimitError>().is_none());
    }

    #[test]
    fn test_is_rpm_exceeded_boundary_and_unlimited() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![grouped_cred("a", &[])],
            None,
            None,
            false,
        )
        .unwrap();
        let now = Instant::now();

        // limit=10：窗口 9 条不超，10 条达限（恰好等于上限算超）
        {
            let mut entries = manager.entries.lock();
            let e = entries.iter_mut().find(|e| e.id == 1).unwrap();
            e.credentials.rpm_limit = 10;
            for _ in 0..9 {
                e.recent_requests.push_back(now);
            }
        }
        {
            let entries = manager.entries.lock();
            let e = entries.iter().find(|e| e.id == 1).unwrap();
            assert!(!is_rpm_exceeded(e, now), "9 条未达上限");
        }
        {
            let mut entries = manager.entries.lock();
            entries
                .iter_mut()
                .find(|e| e.id == 1)
                .unwrap()
                .recent_requests
                .push_back(now);
        }
        {
            let entries = manager.entries.lock();
            let e = entries.iter().find(|e| e.id == 1).unwrap();
            assert!(is_rpm_exceeded(e, now), "10 条达上限");
        }

        // limit=0：不限速，塞 1000 条仍不超
        {
            let mut entries = manager.entries.lock();
            let e = entries.iter_mut().find(|e| e.id == 1).unwrap();
            e.credentials.rpm_limit = 0;
            for _ in 0..1000 {
                e.recent_requests.push_back(now);
            }
        }
        {
            let entries = manager.entries.lock();
            let e = entries.iter().find(|e| e.id == 1).unwrap();
            assert!(!is_rpm_exceeded(e, now), "rpm_limit=0 不限速");
        }
    }

    #[test]
    fn test_select_skips_rpm_exceeded_credential() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![grouped_cred("a", &[]), grouped_cred("b", &[])],
            None,
            None,
            false,
        )
        .unwrap();
        let now = Instant::now();

        // A(id1) 限速 2 且窗口已满 2 → 应跳过，选 B(id2)
        {
            let mut entries = manager.entries.lock();
            let a = entries.iter_mut().find(|e| e.id == 1).unwrap();
            a.credentials.rpm_limit = 2;
            a.recent_requests.push_back(now);
            a.recent_requests.push_back(now);
        }
        let pick = manager.select_next_credential(None, None);
        assert_eq!(pick.map(|(id, _)| id), Some(2), "A 达限应转移到 B");

        // B 也限速 2 且打满 → 两张都达限，返回 None
        {
            let mut entries = manager.entries.lock();
            let b = entries.iter_mut().find(|e| e.id == 2).unwrap();
            b.credentials.rpm_limit = 2;
            b.recent_requests.push_back(now);
            b.recent_requests.push_back(now);
        }
        assert!(
            manager.select_next_credential(None, None).is_none(),
            "全部达限应返回 None"
        );
    }

    #[test]
    fn test_default_credentials_rpm_limit_is_zero() {
        // 决策 5：保留 #[derive(Default)]，default() 的 rpm_limit=0（不限速，仅内部/测试用）。
        // 用户可见的默认 10 由 serde default 与表单 default 保证。
        assert_eq!(KiroCredentials::default().rpm_limit, 0);
    }

    #[tokio::test]
    async fn test_in_flight_increment_and_guard_decrement() {
        let manager = std::sync::Arc::new(
            MultiTokenManager::new(
                Config::default(),
                vec![grouped_cred("t1", &[])],
                None,
                None,
                false,
            )
            .unwrap(),
        );

        let in_flight_of = |id: u64| {
            manager
                .entries
                .lock()
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.in_flight)
                .unwrap()
        };

        assert_eq!(in_flight_of(1), 0);

        let ctx = manager.acquire_context(None, None).await.unwrap();
        // acquire 内部已 +1
        assert_eq!(in_flight_of(1), 1, "交出凭据后 in_flight 应为 1");

        // provider 侧构造 guard；drop 时归还
        let guard = manager.in_flight_guard(ctx.id);
        drop(guard);
        assert_eq!(in_flight_of(1), 0, "guard drop 后 in_flight 应归零");
    }

    #[tokio::test]
    async fn test_in_flight_no_leak_multi() {
        let manager = std::sync::Arc::new(
            MultiTokenManager::new(
                Config::default(),
                vec![grouped_cred("t1", &[]), grouped_cred("t2", &[])],
                None,
                None,
                false,
            )
            .unwrap(),
        );
        // least_conn 才会每次重选不同凭据
        manager
            .set_load_balancing_mode("least_conn".to_string())
            .unwrap();

        let in_flight_of = |id: u64| {
            manager
                .entries
                .lock()
                .iter()
                .find(|e| e.id == id)
                .map(|e| e.in_flight)
                .unwrap()
        };

        // 两次 acquire：least_conn 第二次应转向另一张（首张已 in_flight=1）
        let ctx1 = manager.acquire_context(None, None).await.unwrap();
        let g1 = manager.in_flight_guard(ctx1.id);
        let ctx2 = manager.acquire_context(None, None).await.unwrap();
        let _g2 = manager.in_flight_guard(ctx2.id);

        assert_ne!(ctx1.id, ctx2.id, "least_conn 第二次应选在途更少的另一张");
        assert_eq!(in_flight_of(ctx1.id), 1);
        assert_eq!(in_flight_of(ctx2.id), 1);

        // 仅释放第一张：只它归零，另一张不受影响
        let first = ctx1.id;
        drop(g1);
        assert_eq!(in_flight_of(first), 0, "释放的凭据归零");
        assert_eq!(in_flight_of(ctx2.id), 1, "未释放的凭据保持 1");
    }

    #[tokio::test]
    async fn test_multi_token_manager_acquire_context_auto_recovers_all_disabled() {
        let config = Config::default();
        let mut cred1 = KiroCredentials::default();
        cred1.access_token = Some("t1".to_string());
        cred1.expires_at = Some((Utc::now() + Duration::hours(1)).to_rfc3339());
        let mut cred2 = KiroCredentials::default();
        cred2.access_token = Some("t2".to_string());
        cred2.expires_at = Some((Utc::now() + Duration::hours(1)).to_rfc3339());

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        // 凭据会自动分配 ID（从 1 开始）
        for _ in 0..MAX_FAILURES_PER_CREDENTIAL {
            manager.report_failure(1);
        }
        for _ in 0..MAX_FAILURES_PER_CREDENTIAL {
            manager.report_failure(2);
        }

        assert_eq!(manager.available_count(), 0);

        // 应触发自愈：重置失败计数并重新启用，避免必须重启进程
        let ctx = manager.acquire_context(None, None).await.unwrap();
        assert!(ctx.token == "t1" || ctx.token == "t2");
        assert_eq!(manager.available_count(), 2);
    }

    #[tokio::test]
    async fn test_multi_token_manager_acquire_context_balanced_retries_until_bad_credential_disabled()
     {
        let mut config = Config::default();
        config.load_balancing_mode = "balanced".to_string();

        let mut bad_cred = KiroCredentials::default();
        bad_cred.priority = 0;
        bad_cred.refresh_token = Some("bad".to_string());

        let mut good_cred = KiroCredentials::default();
        good_cred.priority = 1;
        good_cred.access_token = Some("good-token".to_string());
        good_cred.expires_at = Some((Utc::now() + Duration::hours(1)).to_rfc3339());

        let manager =
            MultiTokenManager::new(config, vec![bad_cred, good_cred], None, None, false).unwrap();

        let ctx = manager.acquire_context(None, None).await.unwrap();
        assert_eq!(ctx.id, 2);
        assert_eq!(ctx.token, "good-token");
    }

    #[test]
    fn test_multi_token_manager_report_refresh_failure() {
        let config = Config::default();
        let cred1 = KiroCredentials::default();
        let cred2 = KiroCredentials::default();

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        assert_eq!(manager.available_count(), 2);
        for _ in 0..(MAX_FAILURES_PER_CREDENTIAL - 1) {
            assert!(manager.report_refresh_failure(1));
        }
        assert_eq!(manager.available_count(), 2);

        assert!(manager.report_refresh_failure(1));
        assert_eq!(manager.available_count(), 1);

        let snapshot = manager.snapshot();
        let first = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        assert!(first.disabled);
        assert_eq!(first.refresh_failure_count, MAX_FAILURES_PER_CREDENTIAL);
        assert_eq!(snapshot.current_id, 2);
    }

    #[tokio::test]
    async fn test_multi_token_manager_refresh_failure_disabled_is_not_auto_recovered() {
        let config = Config::default();
        let cred1 = KiroCredentials::default();
        let cred2 = KiroCredentials::default();

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        for _ in 0..MAX_FAILURES_PER_CREDENTIAL {
            manager.report_refresh_failure(1);
            manager.report_refresh_failure(2);
        }
        assert_eq!(manager.available_count(), 0);

        let err = manager
            .acquire_context(None, None)
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("所有凭据均已禁用"),
            "错误应提示所有凭据禁用，实际: {}",
            err
        );
    }

    #[test]
    fn test_multi_token_manager_report_quota_exhausted() {
        let config = Config::default();
        let cred1 = KiroCredentials::default();
        let cred2 = KiroCredentials::default();

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        // 凭据会自动分配 ID（从 1 开始）
        assert_eq!(manager.available_count(), 2);
        assert!(manager.report_quota_exhausted(1));
        assert_eq!(manager.available_count(), 1);

        // 再禁用第二个后，无可用凭据
        assert!(!manager.report_quota_exhausted(2));
        assert_eq!(manager.available_count(), 0);
    }

    #[tokio::test]
    async fn test_multi_token_manager_quota_disabled_is_not_auto_recovered() {
        let config = Config::default();
        let cred1 = KiroCredentials::default();
        let cred2 = KiroCredentials::default();

        let manager =
            MultiTokenManager::new(config, vec![cred1, cred2], None, None, false).unwrap();

        manager.report_quota_exhausted(1);
        manager.report_quota_exhausted(2);
        assert_eq!(manager.available_count(), 0);

        let err = manager
            .acquire_context(None, None)
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("所有凭据均已禁用"),
            "错误应提示所有凭据禁用，实际: {}",
            err
        );
        assert_eq!(manager.available_count(), 0);
    }

    // ============ 凭据级 Region 优先级测试 ============

    #[test]
    fn test_credential_region_priority_uses_credential_auth_region() {
        // 凭据配置了 auth_region 时，应使用凭据的 auth_region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.auth_region = Some("eu-west-1".to_string());

        let region = credentials.effective_auth_region(&config);
        assert_eq!(region, "eu-west-1");
    }

    #[test]
    fn test_credential_region_priority_fallback_to_credential_region() {
        // 凭据未配置 auth_region 但配置了 region 时，应回退到凭据.region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.region = Some("eu-central-1".to_string());

        let region = credentials.effective_auth_region(&config);
        assert_eq!(region, "eu-central-1");
    }

    #[test]
    fn test_credential_region_priority_fallback_to_config() {
        // 凭据未配置 auth_region 和 region 时，应回退到 config
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let credentials = KiroCredentials::default();
        assert!(credentials.auth_region.is_none());
        assert!(credentials.region.is_none());

        let region = credentials.effective_auth_region(&config);
        assert_eq!(region, "us-west-2");
    }

    #[test]
    fn test_multiple_credentials_use_respective_regions() {
        // 多凭据场景下，不同凭据使用各自的 auth_region
        let mut config = Config::default();
        config.region = "ap-northeast-1".to_string();

        let mut cred1 = KiroCredentials::default();
        cred1.auth_region = Some("us-east-1".to_string());

        let mut cred2 = KiroCredentials::default();
        cred2.region = Some("eu-west-1".to_string());

        let cred3 = KiroCredentials::default(); // 无 region，使用 config

        assert_eq!(cred1.effective_auth_region(&config), "us-east-1");
        assert_eq!(cred2.effective_auth_region(&config), "eu-west-1");
        assert_eq!(cred3.effective_auth_region(&config), "ap-northeast-1");
    }

    #[test]
    fn test_idc_oidc_endpoint_uses_credential_auth_region() {
        // 验证 IdC OIDC endpoint URL 使用凭据 auth_region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.auth_region = Some("eu-central-1".to_string());

        let region = credentials.effective_auth_region(&config);
        let refresh_url = format!("https://oidc.{}.amazonaws.com/token", region);

        assert_eq!(refresh_url, "https://oidc.eu-central-1.amazonaws.com/token");
    }

    #[test]
    fn test_social_refresh_endpoint_uses_credential_auth_region() {
        // 验证 Social refresh endpoint URL 使用凭据 auth_region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.auth_region = Some("ap-southeast-1".to_string());

        let region = credentials.effective_auth_region(&config);
        let refresh_url = format!("https://prod.{}.auth.desktop.kiro.dev/refreshToken", region);

        assert_eq!(
            refresh_url,
            "https://prod.ap-southeast-1.auth.desktop.kiro.dev/refreshToken"
        );
    }

    #[test]
    fn test_api_call_uses_effective_api_region() {
        // 验证 API 调用使用 effective_api_region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.region = Some("eu-west-1".to_string());

        // 凭据.region 不参与 api_region 回退链
        let api_region = credentials.effective_api_region(&config);
        let api_host = format!("q.{}.amazonaws.com", api_region);

        assert_eq!(api_host, "q.us-west-2.amazonaws.com");
    }

    #[test]
    fn test_enterprise_api_call_uses_resolved_profile_region() {
        let config = Config::default(); // 默认 region = us-east-1

        let credentials = KiroCredentials {
            auth_method: Some("idc".to_string()),
            provider: Some("Enterprise".to_string()),
            auth_region: Some("eu-central-1".to_string()),
            profile_arn: Some(
                "arn:aws:codewhisperer:eu-central-1:123456789012:profile/PROFILE".to_string(),
            ),
            ..Default::default()
        };

        let api_region = credentials.effective_api_region(&config);
        let api_host = format!("q.{}.amazonaws.com", api_region);

        assert_eq!(api_host, "q.eu-central-1.amazonaws.com");
    }

    #[test]
    fn test_api_call_uses_credential_api_region() {
        // 凭据配置了 api_region 时，API 调用应使用凭据的 api_region
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.api_region = Some("eu-central-1".to_string());

        let api_region = credentials.effective_api_region(&config);
        let api_host = format!("q.{}.amazonaws.com", api_region);

        assert_eq!(api_host, "q.eu-central-1.amazonaws.com");
    }

    #[test]
    fn test_rest_api_region_candidates_us_default() {
        // 非 EU 区域 → 主端点 us-east-1，回退 eu-central-1
        assert_eq!(
            rest_api_region_candidates("us-east-1"),
            ["us-east-1", "eu-central-1"]
        );
        assert_eq!(
            rest_api_region_candidates("us-east-2"),
            ["us-east-1", "eu-central-1"]
        );
        assert_eq!(
            rest_api_region_candidates("ap-southeast-1"),
            ["us-east-1", "eu-central-1"]
        );
    }

    #[test]
    fn test_rest_api_region_candidates_eu() {
        // EU 区域 → 主端点 eu-central-1，回退 us-east-1
        assert_eq!(
            rest_api_region_candidates("eu-central-1"),
            ["eu-central-1", "us-east-1"]
        );
        assert_eq!(
            rest_api_region_candidates("eu-west-1"),
            ["eu-central-1", "us-east-1"]
        );
        assert_eq!(
            rest_api_region_candidates("eu-north-1"),
            ["eu-central-1", "us-east-1"]
        );
    }

    #[test]
    fn test_rest_api_region_candidates_uses_credential_auth_region() {
        // Enterprise/IdC 账号导入时仅带 SSO region 字段（无 api_region），
        // effective_auth_region 会回退到 credential.region，进而选对端点。
        let config = Config::default(); // 默认 region = us-east-1

        let mut eu_cred = KiroCredentials::default();
        eu_cred.region = Some("eu-west-1".to_string());
        let sso_region = eu_cred.effective_auth_region(&config);
        assert_eq!(
            rest_api_region_candidates(sso_region),
            ["eu-central-1", "us-east-1"]
        );

        // 未配置任何 region 的凭据回退到 config 默认 us-east-1
        let plain_cred = KiroCredentials::default();
        let sso_region = plain_cred.effective_auth_region(&config);
        assert_eq!(
            rest_api_region_candidates(sso_region),
            ["us-east-1", "eu-central-1"]
        );
    }

    #[test]
    fn test_usage_rest_urls_include_resolved_profile_arn() {
        let credentials = KiroCredentials {
            profile_arn: Some(
                "arn:aws:codewhisperer:us-east-1:123456789012:profile/REAL123".to_string(),
            ),
            ..Default::default()
        };
        let host = "q.us-east-1.amazonaws.com";

        assert_eq!(usage_limits_url(host, &credentials), "https://q.us-east-1.amazonaws.com/getUsageLimits?origin=AI_EDITOR&resourceType=AGENTIC_REQUEST&isEmailRequired=true&profileArn=arn%3Aaws%3Acodewhisperer%3Aus-east-1%3A123456789012%3Aprofile%2FREAL123");
        assert_eq!(
            available_models_url(host, &credentials),
            "https://q.us-east-1.amazonaws.com/ListAvailableModels?origin=AI_EDITOR&profileArn=arn%3Aaws%3Acodewhisperer%3Aus-east-1%3A123456789012%3Aprofile%2FREAL123"
        );
    }

    #[test]
    fn test_credential_region_empty_string_treated_as_set() {
        // 空字符串 auth_region 被视为已设置（虽然不推荐，但行为应一致）
        let mut config = Config::default();
        config.region = "us-west-2".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.auth_region = Some("".to_string());

        let region = credentials.effective_auth_region(&config);
        // 空字符串被视为已设置，不会回退到 config
        assert_eq!(region, "");
    }

    #[test]
    fn test_auth_and_api_region_independent() {
        // auth_region 和 api_region 互不影响
        let mut config = Config::default();
        config.region = "default".to_string();

        let mut credentials = KiroCredentials::default();
        credentials.auth_region = Some("auth-only".to_string());
        credentials.api_region = Some("api-only".to_string());

        assert_eq!(credentials.effective_auth_region(&config), "auth-only");
        assert_eq!(credentials.effective_api_region(&config), "api-only");
    }

    // ── is_multiple_format 自动升级 ──────────────────────────────────────────

    fn tmp_creds_path(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("kiro_test_{}.json", name));
        p
    }

    /// 单凭据格式（is_multiple_format=false）启动时自动迁移为数组格式，
    /// 迁移后 persist_credentials 能正确写盘，token rotation 不再丢失。
    #[test]
    fn test_single_format_auto_migrates_to_multiple_on_startup() {
        let path = tmp_creds_path("single_migrate");
        let mut cred = KiroCredentials::default();
        cred.kiro_api_key = Some("ksk_test_migrate_key".to_string());
        cred.auth_method = Some("api_key".to_string());
        let single_json = serde_json::to_string(&cred).unwrap();
        std::fs::write(&path, &single_json).unwrap();

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            false,
        )
        .unwrap();

        assert!(
            manager.is_multiple_format.load(Ordering::Relaxed),
            "单凭据格式应在启动时自动升级为 true"
        );

        let content = std::fs::read_to_string(&path).unwrap();
        assert!(
            content.trim_start().starts_with('['),
            "迁移后文件应为数组格式，实际: {}",
            &content[..content.len().min(50)]
        );

        let _ = std::fs::remove_file(&path);
    }

    /// 空凭据列表时不触发迁移
    #[test]
    fn test_empty_credentials_no_migration() {
        let path = tmp_creds_path("empty_no_migrate");
        std::fs::write(&path, "{}").unwrap();

        let manager =
            MultiTokenManager::new(Config::default(), vec![], None, Some(path.clone()), false)
                .unwrap();

        assert!(
            !manager.is_multiple_format.load(Ordering::Relaxed),
            "无凭据时不应触发格式升级"
        );

        let _ = std::fs::remove_file(&path);
    }

    /// add_credential 后 is_multiple_format 必须升级为 true，文件写为数组格式
    #[tokio::test(flavor = "multi_thread")]
    async fn test_add_credential_upgrades_multiple_format() {
        let path = tmp_creds_path("add_cred_upgrade");
        std::fs::write(&path, "[]").unwrap();

        let manager =
            MultiTokenManager::new(Config::default(), vec![], None, Some(path.clone()), false)
                .unwrap();

        assert!(!manager.is_multiple_format.load(Ordering::Relaxed));

        let mut cred = KiroCredentials::default();
        cred.kiro_api_key = Some("ksk_test_upgrade_key".to_string());
        cred.auth_method = Some("api_key".to_string());

        manager.add_credential(cred).await.unwrap();

        assert!(
            manager.is_multiple_format.load(Ordering::Relaxed),
            "add_credential 后 is_multiple_format 应升级为 true"
        );

        let content = std::fs::read_to_string(&path).unwrap();
        assert!(
            content.trim_start().starts_with('['),
            "add_credential 后文件应为数组格式"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_add_credential_does_not_reuse_deleted_id() {
        let path = tmp_creds_path("add_cred_no_reuse_deleted_id");
        let mut cred1 = KiroCredentials::default();
        cred1.id = Some(1);
        cred1.kiro_api_key = Some("ksk_existing_1".to_string());
        cred1.auth_method = Some("api_key".to_string());

        let mut cred2 = KiroCredentials::default();
        cred2.id = Some(2);
        cred2.kiro_api_key = Some("ksk_existing_2".to_string());
        cred2.auth_method = Some("api_key".to_string());

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred1, cred2],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        manager.delete_credential(2).unwrap();

        let mut new_cred = KiroCredentials::default();
        new_cred.kiro_api_key = Some("ksk_new_3".to_string());
        new_cred.auth_method = Some("api_key".to_string());

        let new_id = manager.add_credential(new_cred).await.unwrap();
        assert_eq!(
            new_id, 3,
            "new credential IDs must not reuse deleted IDs, otherwise historical failure logs attach to the new account"
        );

        let _ = std::fs::remove_file(&path);
    }

    // ── 并发去重（TOCTOU 回归守卫） ───────────────────────────────────────────

    /// 并发添加多个相同的 API Key 凭据，必须只插入一条。
    ///
    /// `add_credential` 的去重预检（步骤 2）与插入（步骤 5）不在同一临界区，
    /// token 刷新（网络）在锁外完成。8 个并发任务极易有多个同时通过预检，
    /// 此时不带"插入点权威重检"的实现会让重复凭据全部插入。本测试即为此回归守卫。
    /// 选用 API Key 凭据是为了跳过网络刷新，使竞态可在纯本地复现。
    #[tokio::test(flavor = "multi_thread")]
    async fn test_concurrent_add_same_api_key_inserts_once() {
        let path = tmp_creds_path("concurrent_dedup");
        let manager = Arc::new(
            MultiTokenManager::new(Config::default(), vec![], None, Some(path.clone()), true)
                .unwrap(),
        );

        const N: usize = 8;
        let mut handles = Vec::with_capacity(N);
        for _ in 0..N {
            let m = Arc::clone(&manager);
            handles.push(tokio::spawn(async move {
                let mut c = KiroCredentials::default();
                c.kiro_api_key = Some("ksk_duplicate".to_string());
                c.auth_method = Some("api_key".to_string());
                m.add_credential(c).await
            }));
        }

        let mut ok_count = 0_usize;
        for h in handles {
            if h.await.unwrap().is_ok() {
                ok_count += 1;
            }
        }
        assert_eq!(
            ok_count, 1,
            "并发添加同一凭据应只成功一次，实际成功 {ok_count} 次"
        );

        let snapshot = manager.snapshot();
        assert_eq!(
            snapshot.entries.len(),
            1,
            "应只插入一条相同凭据，实际 {} 条",
            snapshot.entries.len()
        );

        let _ = std::fs::remove_file(&path);
    }

    // ── try_reload_credential_from_file ─────────────────────────────────────

    /// 文件中有新 refreshToken 时，reload 返回 true 并更新内存凭据
    #[test]
    fn test_reload_from_file_succeeds_when_token_rotated() {
        let path = tmp_creds_path("reload_rotated");

        // 初始 token
        let mut cred = KiroCredentials::default();
        cred.id = Some(1);
        cred.refresh_token = Some("original_token_aaaa".repeat(10));
        let initial_json = serde_json::to_vec_pretty(&[&cred]).unwrap();
        std::fs::write(&path, &initial_json).unwrap();

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        // 模拟 IDE rotation：文件写入新 token
        let mut updated_cred = KiroCredentials::default();
        updated_cred.id = Some(1);
        updated_cred.refresh_token = Some("rotated_token_bbbb".repeat(10));
        updated_cred.access_token = Some("new_access".to_string());
        let updated_json = serde_json::to_vec_pretty(&[&updated_cred]).unwrap();
        std::fs::write(&path, &updated_json).unwrap();

        let reloaded = manager.try_reload_credential_from_file(1);
        assert!(reloaded, "文件中有新 token，reload 应返回 true");

        let snapshot = manager.snapshot();
        let entry = snapshot.entries.iter().find(|e| e.id == 1).unwrap();
        assert!(!entry.disabled, "reload 后凭据应重新启用");
        assert_eq!(entry.failure_count, 0);

        let _ = std::fs::remove_file(&path);
    }

    /// 文件 token 与内存相同时，reload 返回 false（无更新可用）
    #[test]
    fn test_reload_from_file_returns_false_when_token_unchanged() {
        let path = tmp_creds_path("reload_unchanged");

        let mut cred = KiroCredentials::default();
        cred.id = Some(1);
        cred.refresh_token = Some("same_token".repeat(15));
        let json = serde_json::to_vec_pretty(&[&cred]).unwrap();
        std::fs::write(&path, &json).unwrap();

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        let reloaded = manager.try_reload_credential_from_file(1);
        assert!(!reloaded, "token 未变化，reload 应返回 false");

        let _ = std::fs::remove_file(&path);
    }

    /// 未配置 credentials_path 时，reload 返回 false
    #[test]
    fn test_reload_from_file_returns_false_without_path() {
        let mut cred = KiroCredentials::default();
        cred.id = Some(1);
        cred.refresh_token = Some("some_token".repeat(15));

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            None, // 无文件路径
            false,
        )
        .unwrap();

        let reloaded = manager.try_reload_credential_from_file(1);
        assert!(!reloaded, "无 credentials_path 时应返回 false");
    }

    /// 单凭据文件无 ID 字段时，通过单凭据规则匹配
    #[test]
    fn test_reload_from_file_single_credential_no_id() {
        let path = tmp_creds_path("reload_single_no_id");

        // 初始：无 ID 字段
        let mut cred = KiroCredentials::default();
        cred.refresh_token = Some("original_no_id".repeat(10));
        let initial_json = serde_json::to_vec_pretty(&[&cred]).unwrap();
        std::fs::write(&path, &initial_json).unwrap();

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        // 文件更新为新 token（无 ID）
        let mut updated = KiroCredentials::default();
        updated.refresh_token = Some("rotated_no_id".repeat(10));
        let updated_json = serde_json::to_vec_pretty(&[&updated]).unwrap();
        std::fs::write(&path, &updated_json).unwrap();

        // 获取实际 ID（manager 自动分配）
        let actual_id = manager.snapshot().entries[0].id;
        let reloaded = manager.try_reload_credential_from_file(actual_id);
        assert!(reloaded, "单凭据无 ID 时仍应能匹配并 reload");

        let _ = std::fs::remove_file(&path);
    }

    /// issue #23 修复：persist_credentials 原子落盘——写盘成功、内容为合法 JSON、
    /// 且不残留临时文件（tmp+rename）。
    #[test]
    fn persist_credentials_writes_atomically_no_tmp_residue() {
        let path = tmp_creds_path("persist_atomic");
        let mut cred = KiroCredentials::default();
        cred.id = Some(1);
        cred.refresh_token = Some("tok_aaaa".repeat(5));
        std::fs::write(&path, serde_json::to_vec_pretty(&[&cred]).unwrap()).unwrap();
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        assert!(manager.persist_credentials().unwrap(), "persist 应写盘成功");

        // 文件为合法 JSON 数组
        let content = std::fs::read_to_string(&path).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert!(parsed.is_array(), "凭据文件应为 JSON 数组");
        // 原子落盘后不应残留临时文件
        let tmp = path.with_extension("json.tmp");
        assert!(!tmp.exists(), "原子落盘后不应残留临时文件");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn quota_exceeded_recovers_only_from_quota_disabled_state() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![KiroCredentials::default(), KiroCredentials::default()],
            None,
            None,
            false,
        )
        .unwrap();
        let entry_of = |id: u64| {
            manager
                .snapshot()
                .entries
                .into_iter()
                .find(|entry| entry.id == id)
                .unwrap()
        };

        // 额度耗尽禁用的凭据可以恢复，并清零失败计数
        manager.report_quota_exhausted(1);
        assert_eq!(entry_of(1).disabled_reason.as_deref(), Some("QuotaExceeded"));
        assert!(manager.recover_quota_exceeded(1).unwrap());
        let first = entry_of(1);
        assert!(!first.disabled);
        assert_eq!(first.disabled_reason, None);
        assert_eq!(first.failure_count, 0);

        // 已经可用的凭据不做任何修改
        assert!(!manager.recover_quota_exceeded(1).unwrap());

        // 手动禁用的凭据不受影响
        manager.set_disabled(2, true).unwrap();
        assert!(!manager.recover_quota_exceeded(2).unwrap());
        let second = entry_of(2);
        assert!(second.disabled);
        assert_eq!(second.disabled_reason.as_deref(), Some("Manual"));

        assert!(manager.recover_quota_exceeded(99).is_err());
    }

    /// QuotaExceeded 禁用原因随凭据文件落盘，重启后仍能和手动禁用区分开；
    /// 恢复或改为手动禁用后，文件里的原因随之清除。
    #[test]
    fn quota_exceeded_reason_survives_restart() {
        let path = tmp_creds_path("quota_reason");
        let cred = |id: u64| {
            let mut cred = KiroCredentials::default();
            cred.id = Some(id);
            cred.refresh_token = Some(format!("tok_{id}").repeat(10));
            cred
        };
        let load = || -> Vec<KiroCredentials> {
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
        };
        let reason_of = |manager: &MultiTokenManager, id: u64| {
            manager
                .snapshot()
                .entries
                .into_iter()
                .find(|entry| entry.id == id)
                .unwrap()
                .disabled_reason
        };

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred(1), cred(2)],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();
        manager.disable_quota_exceeded(1).unwrap();
        manager.set_disabled(2, true).unwrap();

        let saved = load();
        assert_eq!(saved[0].disabled_reason.as_deref(), Some("QuotaExceeded"));
        assert_eq!(saved[1].disabled_reason, None);

        // 模拟重启
        let manager =
            MultiTokenManager::new(Config::default(), saved, None, Some(path.clone()), true)
                .unwrap();
        assert_eq!(reason_of(&manager, 1).as_deref(), Some("QuotaExceeded"));
        assert_eq!(reason_of(&manager, 2).as_deref(), Some("Manual"));

        assert!(manager.recover_quota_exceeded(1).unwrap());
        assert!(!manager.recover_quota_exceeded(2).unwrap());
        let saved = load();
        assert!(!saved[0].disabled);
        assert_eq!(saved[0].disabled_reason, None);
        assert!(saved[1].disabled);

        // 额度禁用后被管理员改为手动禁用：原因不再是 QuotaExceeded
        manager.disable_quota_exceeded(1).unwrap();
        manager.set_disabled(1, true).unwrap();
        assert_eq!(load()[0].disabled_reason, None);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn quota_reset_recovery_toggle_persists_to_config_file() {
        let path = std::env::temp_dir().join(format!(
            "kiro_rs_quota_recovery_{}_{}.json",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        std::fs::write(&path, r#"{"port": 18091}"#).unwrap();
        let config = Config::load(&path).unwrap();
        let manager = MultiTokenManager::new(config, vec![], None, None, false).unwrap();

        assert!(!manager.quota_reset_recovery_enabled());
        manager.set_quota_reset_recovery_enabled(true).unwrap();
        assert!(manager.quota_reset_recovery_enabled());

        let reloaded = Config::load(&path).unwrap();
        assert!(reloaded.quota_reset_recovery_enabled);
        // 其它配置项不受影响
        assert_eq!(reloaded.port, 18091);

        manager.set_quota_reset_recovery_enabled(false).unwrap();
        assert!(!Config::load(&path).unwrap().quota_reset_recovery_enabled);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn tool_compatibility_mode_hot_switch_persists_to_config_file() {
        let path = std::env::temp_dir().join(format!(
            "kiro_rs_tool_compat_{}_{}.json",
            std::process::id(),
            Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        std::fs::write(&path, r#"{"port": 18092}"#).unwrap();
        let config = Config::load(&path).unwrap();
        let manager = MultiTokenManager::new(config, vec![], None, None, false).unwrap();

        // 默认值保持 claude-code
        assert_eq!(manager.tool_compatibility_mode(), ToolCompatibilityMode::ClaudeCode);
        manager
            .set_tool_compatibility_mode(ToolCompatibilityMode::Raw)
            .unwrap();
        assert_eq!(manager.tool_compatibility_mode(), ToolCompatibilityMode::Raw);

        let reloaded = Config::load(&path).unwrap();
        assert_eq!(reloaded.tool_compatibility_mode, ToolCompatibilityMode::Raw);
        assert_eq!(reloaded.port, 18092);

        manager
            .set_tool_compatibility_mode(ToolCompatibilityMode::ClaudeCode)
            .unwrap();
        assert_eq!(
            Config::load(&path).unwrap().tool_compatibility_mode,
            ToolCompatibilityMode::ClaudeCode
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_retry_policy_presets_and_validation() {
        let failover = RetryPolicy::preset(RetryMode::Failover);
        assert_eq!(failover.rate_limit_cooldown_ms, 0);
        assert_eq!(failover.max_request_retries, 3);
        assert!(failover.credential_switch_on_429);

        let turbo = RetryPolicy::preset(RetryMode::Turbo);
        assert_eq!(turbo.rate_limit_cooldown_ms, 1_000);
        assert_eq!(turbo.max_request_retries, 12);

        let polite = RetryPolicy::preset(RetryMode::Polite);
        assert!(!polite.credential_switch_on_429);
        assert!(polite.respect_retry_after);

        let custom = RetryPolicy {
            rate_limit_cooldown_ms: 500,
            max_request_retries: 2,
            base_backoff_ms: 100,
            max_backoff_ms: 1_000,
            credential_switch_on_429: true,
            respect_retry_after: true,
        };
        assert_eq!(
            RetryPolicy::effective(RetryMode::Custom, Some(&custom)).unwrap(),
            custom
        );

        let invalid = RetryPolicy {
            max_request_retries: 31,
            ..RetryPolicy::preset(RetryMode::Fast)
        };
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn test_report_rate_limited_skips_credential_without_disabling() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![grouped_cred("a", &[]), grouped_cred("b", &[])],
            None,
            None,
            false,
        )
        .unwrap();

        assert_eq!(
            manager.select_next_credential(None, None).map(|(id, _)| id),
            Some(1)
        );
        assert!(manager.report_rate_limited(1, StdDuration::from_millis(1_000)));
        assert_eq!(
            manager.select_next_credential(None, None).map(|(id, _)| id),
            Some(2)
        );

        let snapshot = manager.snapshot();
        let first = snapshot.entries.iter().find(|entry| entry.id == 1).unwrap();
        assert!(!first.disabled);
        assert!(first.rate_limited_remaining_ms.is_some());

        manager.clear_throttle(1).unwrap();
        assert_eq!(
            manager.select_next_credential(None, None).map(|(id, _)| id),
            Some(1)
        );
    }

    #[test]
    fn test_set_retry_policy_persists_to_config_file() {
        let path = tmp_creds_path("retry_policy_config");
        let config = Config::load(&path).unwrap();
        config.save().unwrap();

        let manager = MultiTokenManager::new(config, Vec::new(), None, None, false).unwrap();
        let custom = RetryPolicy {
            rate_limit_cooldown_ms: 750,
            max_request_retries: 2,
            base_backoff_ms: 100,
            max_backoff_ms: 1_000,
            credential_switch_on_429: false,
            respect_retry_after: true,
        };

        manager
            .set_retry_policy(RetryMode::Custom, Some(custom.clone()))
            .unwrap();
        let persisted = Config::load(&path).unwrap();
        assert_eq!(persisted.retry_mode, RetryMode::Custom);
        assert_eq!(persisted.retry_policy, Some(custom));

        let _ = std::fs::remove_file(&path);
    }

    // ===== 账号分组隔离回归测试 =====

    /// 构造一个带 token、属于指定分组的可用凭据
    fn grouped_cred(token: &str, groups: &[&str]) -> KiroCredentials {
        let mut c = KiroCredentials::default();
        c.access_token = Some(token.to_string());
        c.expires_at = Some((Utc::now() + Duration::hours(1)).to_rfc3339());
        c.groups = groups.iter().map(|s| s.to_string()).collect();
        c
    }

    #[test]
    fn test_group_matches_helper() {
        // 未绑定分组(None)匹配任何账号
        assert!(group_matches(&[], None));
        assert!(group_matches(&["g1".to_string()], None));
        // 绑定分组时只匹配 groups 含该名的账号
        assert!(group_matches(
            &["g1".to_string(), "g2".to_string()],
            Some("g1")
        ));
        assert!(!group_matches(&["g2".to_string()], Some("g1")));
        assert!(!group_matches(&[], Some("g1")));
    }

    #[test]
    fn test_select_next_credential_filters_by_group() {
        // A∈g1, B∈g2, C∈无分组
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![
                grouped_cred("a", &["g1"]),
                grouped_cred("b", &["g2"]),
                grouped_cred("c", &[]),
            ],
            None,
            None,
            false,
        )
        .unwrap();

        // g1 只能选到 A(id=1)
        let g1 = manager.select_next_credential(None, Some("g1"));
        assert_eq!(g1.map(|(id, _)| id), Some(1));
        // g2 只能选到 B(id=2)
        let g2 = manager.select_next_credential(None, Some("g2"));
        assert_eq!(g2.map(|(id, _)| id), Some(2));
        // 不存在的分组 → 无可用账号
        assert!(manager.select_next_credential(None, Some("nope")).is_none());
        // 未绑定分组(None) → 可选到账号
        assert!(manager.select_next_credential(None, None).is_some());
    }

    #[tokio::test]
    async fn test_acquire_context_priority_current_respects_model_support() {
        let mut free_cred = grouped_cred("free", &[]);
        free_cred.subscription_title = Some("KIRO FREE".to_string());

        let mut pro_cred = grouped_cred("pro", &[]);
        pro_cred.subscription_title = Some("KIRO PRO".to_string());
        pro_cred.priority = 10;

        let manager = MultiTokenManager::new(
            Config::default(),
            vec![free_cred, pro_cred],
            None,
            None,
            false,
        )
        .unwrap();

        // Warm current_id with the highest-priority Free account.
        let current = manager.acquire_context(None, None).await.unwrap();
        assert_eq!(current.id, 1);

        let opus = manager
            .acquire_context(Some("claude-opus-4.6"), None)
            .await
            .unwrap();
        assert_eq!(
            opus.id, 2,
            "priority current_id must not bypass Opus subscription filtering"
        );
    }

    #[tokio::test]
    async fn test_acquire_context_excluding_skips_current_priority_credential() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![grouped_cred("a", &[]), grouped_cred("b", &[])],
            None,
            None,
            false,
        )
        .unwrap();

        let first = manager.acquire_context(None, None).await.unwrap();
        assert_eq!(first.id, 1);

        let excluded = HashSet::from([first.id]);
        assert!(manager.has_available_excluding(None, None, &excluded));
        let next = manager
            .acquire_context_excluding(None, None, &excluded)
            .await
            .unwrap();
        assert_eq!(next.id, 2);
    }

    #[test]
    fn test_total_count_in_group() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![
                grouped_cred("a", &["g1"]),
                grouped_cred("b", &["g1", "g2"]),
                grouped_cred("c", &[]),
            ],
            None,
            None,
            false,
        )
        .unwrap();

        assert_eq!(manager.total_count_in_group(Some("g1")), 2); // A,B
        assert_eq!(manager.total_count_in_group(Some("g2")), 1); // B
        assert_eq!(manager.total_count_in_group(None), 3); // 全部
        assert_eq!(manager.total_count_in_group(Some("none")), 0);

        // available_count_in_group 与 total 在全可用时一致
        assert_eq!(manager.available_count_in_group(Some("g1")), 2);
        assert_eq!(manager.available_count_in_group(None), 3);

        // 禁用一个凭据后：total 不变，available 回落——这是重试预算的正确基数
        manager.set_disabled(1, true).unwrap();
        assert_eq!(manager.total_count_in_group(None), 3, "total 仍含禁用凭据");
        assert_eq!(
            manager.available_count_in_group(None),
            2,
            "available 应排除禁用凭据"
        );
        assert_eq!(manager.available_count_in_group(Some("g1")), 1, "g1 少了被禁用的 A");
    }

    #[test]
    fn test_available_count_for_request_respects_group_throttle() {
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![
                grouped_cred("a", &["g1"]),
                grouped_cred("b", &["g2"]),
            ],
            None,
            None,
            false,
        )
        .unwrap();

        assert_eq!(
            manager
                .select_next_credential(None, Some("g1"))
                .map(|(id, _)| id),
            Some(1)
        );
        // g1 的唯一凭据进入冷却后，即使全局还有 g2，g1 也必须视为无可用账号。
        assert_eq!(
            manager.report_account_throttled_for_request(
                1,
                AccountThrottleKind::RiskControl,
                StdDuration::from_secs(60),
                None,
                Some("g1"),
            ),
            0
        );
        assert!(manager.select_next_credential(None, Some("g1")).is_none());
        assert_eq!(
            manager
                .select_next_credential(None, Some("g2"))
                .map(|(id, _)| id),
            Some(2)
        );
        assert_eq!(manager.snapshot().available, 1);
    }

    #[test]
    fn test_balanced_mode_independent_per_group() {
        let mut config = Config::default();
        config.load_balancing_mode = "balanced".to_string();
        // g1: A(id1),B(id2)；g2: C(id3)
        let manager = MultiTokenManager::new(
            config,
            vec![
                grouped_cred("a", &["g1"]),
                grouped_cred("b", &["g1"]),
                grouped_cred("c", &["g2"]),
            ],
            None,
            None,
            false,
        )
        .unwrap();

        // SWRR：同权重下 g1 内 A、B 交替
        let picks: Vec<u64> = (0..4)
            .filter_map(|_| manager.select_next_credential(None, Some("g1")).map(|(id, _)| id))
            .collect();
        assert_eq!(picks, vec![1, 2, 1, 2]);
        // g2 不受 g1 影响，仍只会选到 C(id3)
        let pick_g2 = manager.select_next_credential(None, Some("g2"));
        assert_eq!(pick_g2.map(|(id, _)| id), Some(3));
    }

    #[test]
    fn test_balanced_swrr_follows_load_factor() {
        let mut config = Config::default();
        config.load_balancing_mode = "balanced".to_string();
        let mut a = grouped_cred("a", &[]);
        a.load_factor = 30;
        let mut b = grouped_cred("b", &[]);
        b.load_factor = 10;
        let manager = MultiTokenManager::new(config, vec![a, b], None, None, false).unwrap();

        let picks: Vec<u64> = (0..8)
            .filter_map(|_| manager.select_next_credential(None, None).map(|(id, _)| id))
            .collect();
        assert_eq!(picks.iter().filter(|&&id| id == 1).count(), 6);
        assert_eq!(picks.iter().filter(|&&id| id == 2).count(), 2);
        // 平滑：B 不会被连续选中
        assert!(!picks.windows(2).any(|w| w[0] == 2 && w[1] == 2));
    }

    #[test]
    fn test_balanced_avoids_busy_credentials() {
        let mut config = Config::default();
        config.load_balancing_mode = "balanced".to_string();
        let mut a = grouped_cred("a", &[]);
        a.load_factor = 100;
        let manager = MultiTokenManager::new(
            config,
            vec![a, grouped_cred("b", &[])],
            None,
            None,
            false,
        )
        .unwrap();
        // A 权重高但有在途请求时，先避让到空闲的 B
        manager.inc_in_flight(1);
        for _ in 0..3 {
            assert_eq!(
                manager.select_next_credential(None, None).map(|(id, _)| id),
                Some(2)
            );
        }
    }

    #[test]
    fn test_invert_priority_and_group_override() {
        let mut config = Config::default();
        config.load_balancing_mode = "priority".to_string();
        let mut a = grouped_cred("a", &["g1"]);
        a.priority = 1;
        let mut b = grouped_cred("b", &["g1"]);
        b.priority = 5;
        let manager = MultiTokenManager::new(config, vec![a, b], None, None, false).unwrap();

        assert_eq!(
            manager.select_next_credential(None, None).map(|(id, _)| id),
            Some(1)
        );
        manager.set_invert_priority(true).unwrap();
        assert_eq!(
            manager.select_next_credential(None, None).map(|(id, _)| id),
            Some(2),
            "反转后 priority 数值大者优先"
        );

        // 分组覆盖：g1 不反转，全局反转不影响 g1
        let mut overrides = HashMap::new();
        overrides.insert(
            "g1".to_string(),
            GroupDispatchOverride {
                load_balancing_mode: None,
                invert_priority: Some(false),
            },
        );
        manager.set_group_dispatch_overrides(overrides);
        assert_eq!(
            manager
                .select_next_credential(None, Some("g1"))
                .map(|(id, _)| id),
            Some(1)
        );
        assert_eq!(
            manager.resolve_dispatch(Some("g1")),
            ("priority".to_string(), false)
        );
        assert_eq!(
            manager.resolve_dispatch(Some("other")),
            ("priority".to_string(), true)
        );
    }

    #[test]
    fn test_load_factor_serde_aliases() {
        let c: KiroCredentials = serde_json::from_str(r#"{"weight":25}"#).unwrap();
        assert_eq!(c.load_factor, 25);
        let c: KiroCredentials = serde_json::from_str(r#"{"loadFactor":7}"#).unwrap();
        assert_eq!(c.load_factor, 7);
        let c: KiroCredentials = serde_json::from_str("{}").unwrap();
        assert_eq!(c.load_factor, 10);
        let v = serde_json::to_value(&c).unwrap();
        assert!(v.get("loadFactor").is_none(), "默认值不写入文件");
        assert_eq!(KiroCredentials::default().effective_load_factor(), 10);
    }

    #[tokio::test]
    async fn test_acquire_context_strict_isolation_fails_when_group_empty() {
        // g1 只有一个账号 A(id1)，禁用后绑定 g1 的请求应直接失败，不回退到 g2/无分组
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![
                grouped_cred("a", &["g1"]),
                grouped_cred("b", &["g2"]),
                grouped_cred("c", &[]),
            ],
            None,
            None,
            false,
        )
        .unwrap();

        // 正常情况下 g1 能拿到 context
        assert!(manager.acquire_context(None, Some("g1")).await.is_ok());

        // 手动禁用 g1 内唯一账号 A(id1)
        manager.set_disabled(1, true).unwrap();

        // 严格隔离：g1 无可用账号 → Err，且不会选到 B/C
        let res = manager.acquire_context(None, Some("g1")).await;
        assert!(res.is_err(), "g1 内全部账号禁用后应失败，不回退到其他分组");

        // 但 g2 仍可用
        assert!(manager.acquire_context(None, Some("g2")).await.is_ok());
    }

    fn api_key_credential(id: u64) -> KiroCredentials {
        KiroCredentials {
            id: Some(id),
            kiro_api_key: Some(format!("ksk_test_{id}")),
            ..KiroCredentials::default()
        }
    }

    fn manager_with_config(config: serde_json::Value, ids: &[u64]) -> MultiTokenManager {
        let config: Config = serde_json::from_value(config).unwrap();
        let creds = ids.iter().map(|id| api_key_credential(*id)).collect();
        MultiTokenManager::new(config, creds, None, None, false).unwrap()
    }

    fn disable_for_failures(manager: &MultiTokenManager, id: u64) {
        for _ in 0..MAX_FAILURES_PER_CREDENTIAL {
            manager.report_failure(id);
        }
    }

    fn reason_of(manager: &MultiTokenManager, id: u64) -> Option<String> {
        manager
            .snapshot()
            .entries
            .into_iter()
            .find(|e| e.id == id)
            .and_then(|e| e.disabled_reason)
    }

    #[test]
    fn account_throttle_hits_cool_only_after_threshold() {
        let manager = manager_with_config(serde_json::json!({"accountThrottleMinHits": 3}), &[1]);
        assert_eq!(manager.record_account_throttle_hit(1), (1, false));
        assert_eq!(manager.record_account_throttle_hit(1), (2, false));
        assert_eq!(manager.record_account_throttle_hit(1), (3, true));
        // 进入冷却后计数清零
        assert_eq!(manager.record_account_throttle_hit(1), (1, false));
    }

    #[test]
    fn account_throttle_min_hits_one_cools_immediately() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        assert_eq!(manager.get_account_throttle_min_hits(), 1);
        assert_eq!(manager.record_account_throttle_hit(1), (1, true));
    }

    #[test]
    fn account_throttle_hits_reset_on_success() {
        let manager = manager_with_config(serde_json::json!({"accountThrottleMinHits": 2}), &[1]);
        assert_eq!(manager.record_account_throttle_hit(1), (1, false));
        manager.report_success(1);
        assert_eq!(manager.record_account_throttle_hit(1), (1, false));
    }

    #[tokio::test]
    async fn self_heal_respects_min_interval_and_success_resets_streak() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        disable_for_failures(&manager, 1);

        // 第一次：作用域内无可用凭据，自愈恢复
        let ctx = manager.acquire_context(None, None).await.unwrap();
        assert_eq!(ctx.id, 1);
        assert_eq!(manager.snapshot().entries[0].self_heal_consecutive_rounds, 1);

        // 再次失败到禁用：最小间隔内不再自愈
        disable_for_failures(&manager, 1);
        assert!(manager.acquire_context(None, None).await.is_err());

        // 手动启用并成功后清零连续轮数
        manager.set_disabled(1, false).unwrap();
        manager.report_success(1);
        assert_eq!(manager.snapshot().entries[0].self_heal_consecutive_rounds, 0);
        assert_eq!(manager.snapshot().entries[0].self_heal_total_count, 1);
    }

    #[tokio::test]
    async fn self_heal_stops_at_max_consecutive_rounds() {
        let manager = manager_with_config(
            serde_json::json!({"selfHealMinIntervalSecs": 0, "selfHealMaxConsecutiveRounds": 2}),
            &[1],
        );
        for _ in 0..2 {
            disable_for_failures(&manager, 1);
            assert!(manager.acquire_context(None, None).await.is_ok());
        }
        disable_for_failures(&manager, 1);
        assert!(
            manager.acquire_context(None, None).await.is_err(),
            "连续自愈达到上限后应保持禁用"
        );
        assert_eq!(reason_of(&manager, 1).as_deref(), Some("TooManyFailures"));
    }

    #[tokio::test]
    async fn self_heal_can_be_disabled() {
        let manager = manager_with_config(serde_json::json!({"selfHealEnabled": false}), &[1]);
        disable_for_failures(&manager, 1);
        assert!(manager.acquire_context(None, None).await.is_err());
    }

    #[tokio::test]
    async fn self_heal_only_touches_requested_group() {
        let config: Config = serde_json::from_value(serde_json::json!({})).unwrap();
        let mut a = api_key_credential(1);
        a.groups = vec!["g1".to_string()];
        let mut b = api_key_credential(2);
        b.groups = vec!["g2".to_string()];
        let manager = MultiTokenManager::new(config, vec![a, b], None, None, false).unwrap();
        disable_for_failures(&manager, 1);
        disable_for_failures(&manager, 2);

        assert_eq!(manager.acquire_context(None, Some("g1")).await.unwrap().id, 1);
        assert_eq!(reason_of(&manager, 2).as_deref(), Some("TooManyFailures"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn suspended_credentials_never_self_heal_and_persist_reason() {
        let path = tmp_creds_path("suspended_persist");
        let cred = api_key_credential(1);
        std::fs::write(&path, serde_json::to_vec_pretty(&[&cred]).unwrap()).unwrap();
        let manager = MultiTokenManager::new(
            Config::default(),
            vec![cred],
            None,
            Some(path.clone()),
            true,
        )
        .unwrap();

        assert!(!manager.report_suspended(1, None, None));
        assert_eq!(reason_of(&manager, 1).as_deref(), Some("Suspended"));
        assert!(manager.acquire_context(None, None).await.is_err(), "封禁凭据不应自愈");

        let saved: Vec<KiroCredentials> =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(saved[0].disabled);
        assert_eq!(saved[0].disabled_reason.as_deref(), Some("Suspended"));

        let reloaded =
            MultiTokenManager::new(Config::default(), saved, None, Some(path.clone()), true)
                .unwrap();
        assert_eq!(reason_of(&reloaded, 1).as_deref(), Some("Suspended"));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn suspended_ban_keywords_are_normalized_and_case_insensitive() {
        let manager = manager_with_config(
            serde_json::json!({"suspendedBanKeywords": ["  Account Banned ", "", "account banned"]}),
            &[1],
        );
        assert_eq!(*manager.suspended_ban_keywords.lock(), vec!["account banned".to_string()]);
        assert!(manager.matches_suspended_ban_keywords("Your ACCOUNT BANNED today"));
        assert!(!manager.matches_suspended_ban_keywords("rate limited"));
        assert!(!manager_with_config(serde_json::json!({}), &[1]).matches_suspended_ban_keywords("anything"));
    }

    #[test]
    fn self_heal_config_hot_switch_validates_and_applies() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        assert!(manager.set_self_heal_config(None, None, None, Some(86401), None).is_err());
        assert!(manager.set_self_heal_config(None, None, None, None, Some(1001)).is_err());
        manager
            .set_self_heal_config(
                Some(false),
                Some(vec![" Banned ".to_string(), "banned".to_string()]),
                Some(false),
                Some(10),
                Some(3),
            )
            .unwrap();
        let settings = manager.self_heal_settings();
        assert!(!settings.suspended_detection_enabled);
        assert_eq!(settings.suspended_ban_keywords, vec!["banned".to_string()]);
        assert!(!settings.enabled);
        assert_eq!(settings.min_interval_secs, 10);
        assert_eq!(settings.max_consecutive_rounds, 3);
        assert!(manager.matches_suspended_ban_keywords("you are BANNED"));
        // 自愈关闭后不再恢复 TooManyFailures 凭据
        disable_for_failures(&manager, 1);
        assert!(!manager.try_self_heal(None, None));
    }

    #[test]
    fn upstream_timeouts_validate_and_bump_generation() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        let gen0 = manager.upstream_timeouts_generation();
        assert!(manager.set_upstream_timeouts(Some(0), None, None).is_err());
        assert!(manager.set_upstream_timeouts(None, Some(3601), None).is_err());
        assert!(manager.set_upstream_timeouts(None, None, Some(5)).is_err());
        assert_eq!(manager.upstream_timeouts_generation(), gen0);
        let next = manager.set_upstream_timeouts(Some(5), Some(60), Some(0)).unwrap();
        assert_eq!(next, UpstreamTimeouts { connect_secs: 5, read_secs: 60, total_secs: 0 });
        assert_eq!(manager.upstream_timeouts_generation(), gen0 + 1);
        // 值不变时不递增
        manager.set_upstream_timeouts(Some(5), None, None).unwrap();
        assert_eq!(manager.upstream_timeouts_generation(), gen0 + 1);
    }

    #[test]
    fn model_api_429_retry_hot_switch() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        assert!(manager.model_api_429_retry_enabled());
        manager.set_model_api_429_retry_enabled(false).unwrap();
        assert!(!manager.model_api_429_retry_enabled());
    }

    /// priority 模式的管理器：凭据 id 即优先级，便于断言选号结果
    fn prioritized_manager(config: serde_json::Value, ids: &[u64]) -> MultiTokenManager {
        let mut config: Config = serde_json::from_value(config).unwrap();
        config.load_balancing_mode = "priority".to_string();
        let creds = ids
            .iter()
            .map(|id| {
                let mut c = api_key_credential(*id);
                c.priority = *id as u32;
                c
            })
            .collect();
        MultiTokenManager::new(config, creds, None, None, false).unwrap()
    }

    async fn routed(
        manager: &MultiTokenManager,
        model: Option<&str>,
        session: Option<&str>,
    ) -> (u64, StickyOutcome, Option<u64>) {
        let (ctx, route) = manager
            .acquire_context_routed(model, None, &HashSet::new(), session)
            .await
            .unwrap();
        (ctx.id, route.sticky_outcome, route.previous_credential_id)
    }

    #[tokio::test]
    async fn session_affinity_sticks_and_falls_back() {
        let manager = prioritized_manager(serde_json::json!({}), &[1, 2]);

        // 首轮无绑定：miss_first，按 priority 选 #1
        assert_eq!(routed(&manager, None, Some("s-A")).await, (1, StickyOutcome::MissFirst, None));

        // 会话被绑定到 #2 后，即便 #1 优先级更高也沿用 #2
        manager.bind_session("s-A", 2);
        assert_eq!(routed(&manager, None, Some("s-A")).await, (2, StickyOutcome::Hit, Some(2)));
        // 不带会话的请求仍按 priority
        assert_eq!(routed(&manager, None, None).await, (1, StickyOutcome::Off, None));
        // 粘性命中不改写 current_id
        assert_eq!(manager.snapshot().current_id, 1);

        // 绑定凭据被禁用：miss_unavailable，回落 #1，previous 报 #2
        manager.set_disabled(2, true).unwrap();
        assert_eq!(
            routed(&manager, None, Some("s-A")).await,
            (1, StickyOutcome::MissUnavailable, Some(2))
        );

        // 关闭粘性：off，不读绑定
        manager.set_disabled(2, false).unwrap();
        manager.session_affinity().set_enabled(false);
        assert_eq!(routed(&manager, None, Some("s-A")).await, (1, StickyOutcome::Off, None));

        let stats = manager.session_affinity().stats();
        assert_eq!((stats.hits, stats.misses), (0, 0), "统计由 provider 通过 record_route 计入");
    }

    #[tokio::test]
    async fn session_affinity_respects_excluded_and_rpm() {
        let manager = prioritized_manager(serde_json::json!({}), &[1, 2]);
        manager.bind_session("s", 2);

        // 本请求已把 #2 排除（如账号级 429 后切号）：不得粘回 #2
        let excluded: HashSet<u64> = [2].into_iter().collect();
        let (ctx, route) = manager
            .acquire_context_routed(None, None, &excluded, Some("s"))
            .await
            .unwrap();
        assert_eq!(ctx.id, 1);
        assert_eq!(route.sticky_outcome, StickyOutcome::MissUnavailable);

        // #2 RPM 打满：粘性不可用，回落 #1
        manager.entries.lock().iter_mut().find(|e| e.id == 2).unwrap().credentials.rpm_limit = 1;
        manager.record_request(2);
        assert_eq!(
            routed(&manager, None, Some("s")).await,
            (1, StickyOutcome::MissUnavailable, Some(2))
        );
    }

    #[test]
    fn model_cache_support_classification() {
        let manager = manager_with_config(serde_json::json!({}), &[1, 2, 3]);
        manager.set_model_cache_for_test(1, &["claude-opus-4.6", "claude-sonnet-4.5"]);
        manager.set_model_cache_for_test(2, &["claude-sonnet-4.5"]);

        assert_eq!(manager.cached_model_support(1, Some("CLAUDE-OPUS-4.6")), CachedModelSupport::Confirmed);
        assert_eq!(manager.cached_model_support(2, Some("claude-opus-4.6")), CachedModelSupport::Unsupported);
        // 无缓存条目
        assert_eq!(manager.cached_model_support(3, Some("claude-opus-4.6")), CachedModelSupport::Unknown);
        // 任何凭据的列表都未出现的模型（如 auto）不足以判定
        assert_eq!(manager.cached_model_support(2, Some("auto")), CachedModelSupport::Unknown);
        assert_eq!(manager.cached_model_support(1, None), CachedModelSupport::Unknown);

        // 空列表不覆盖旧缓存
        manager.store_model_cache(2, &ListAvailableModelsResponse { models: vec![] });
        assert_eq!(manager.cached_model_support(2, Some("claude-sonnet-4.5")), CachedModelSupport::Confirmed);

        // 删除凭据同时清缓存，并重建模型并集
        manager.delete_credential(1).unwrap();
        assert_eq!(manager.cached_model_support(2, Some("claude-opus-4.6")), CachedModelSupport::Unknown);
    }

    #[tokio::test]
    async fn model_aware_routing_overrides_subscription_heuristic() {
        let manager = prioritized_manager(serde_json::json!({}), &[1, 2, 3]);
        {
            let mut entries = manager.entries.lock();
            // #1 订阅名含 FREE，但模型列表确认支持 Opus：缓存优先，允许
            entries[0].credentials.subscription_title = Some("KIRO FREE".to_string());
            // #3 订阅名含 FREE 且无缓存：回退订阅判断，排除
            entries[2].credentials.subscription_title = Some("KIRO FREE".to_string());
        }
        manager.set_model_cache_for_test(1, &["claude-opus-4.6"]);
        manager.set_model_cache_for_test(2, &["claude-sonnet-4.5"]);

        let opus = Some("claude-opus-4.6");
        assert_eq!(routed(&manager, opus, None).await.0, 1);

        // #1 禁用后：#2 缓存确认不支持，#3 FREE 回退排除 → 无可用凭据
        manager.set_disabled(1, true).unwrap();
        assert!(!manager.has_available_excluding(opus, None, &HashSet::new()));
        assert!(manager
            .acquire_context_routed(opus, None, &HashSet::new(), None)
            .await
            .is_err());

        // Sonnet 不受影响：#2 确认支持
        assert_eq!(routed(&manager, Some("claude-sonnet-4.5"), None).await.0, 2);
    }

    #[test]
    fn session_affinity_config_validates_ttl() {
        let manager = manager_with_config(serde_json::json!({}), &[1]);
        assert!(manager.set_session_affinity_config(None, Some(10)).is_err());
        manager.set_session_affinity_config(Some(false), Some(120)).unwrap();
        let stats = manager.session_affinity().stats();
        assert!(!stats.enabled);
        assert_eq!(stats.ttl_secs, 120);
    }
}
