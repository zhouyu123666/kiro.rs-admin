use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TlsBackend {
    Rustls,
    NativeTls,
}

impl Default for TlsBackend {
    fn default() -> Self {
        Self::Rustls
    }
}

/// 工具兼容模式。
///
/// - `ClaudeCode`（默认）：把 Claude Code 内置工具（Write/Edit/Bash/Read/Glob/Grep/LS/WebSearch）
///   的工具名与入参双向适配为 Kiro 内置工具（fs_write/str_replace/... ），并替换为 Kiro 内置 schema。
/// - `Raw`：保留旧行为，直接透传客户端工具名/schema，用于排障。
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ToolCompatibilityMode {
    #[default]
    ClaudeCode,
    Raw,
}

/// 普通 429 的重试策略模式。
///
/// `Failover` 是本项目默认策略：普通 429 先用同一凭据切换 q/runtime 独立限流桶，
/// 备用端点仍失败时再在本次请求内换凭据，且不给凭据施加跨请求冷却。其它模式来自
/// Kiro-RS-Tool，用于按需切换为更激进或更保守的普通 429 冷却与重试节奏。
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "camelCase")]
pub enum RetryMode {
    #[default]
    Failover,
    Turbo,
    Fast,
    Balanced,
    Steady,
    Polite,
    Custom,
}

impl std::fmt::Display for RetryMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Failover => "failover",
            Self::Turbo => "turbo",
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::Steady => "steady",
            Self::Polite => "polite",
            Self::Custom => "custom",
        };
        f.write_str(value)
    }
}

impl std::str::FromStr for RetryMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "failover" | "current" | "default" => Ok(Self::Failover),
            "turbo" => Ok(Self::Turbo),
            "fast" => Ok(Self::Fast),
            "balanced" => Ok(Self::Balanced),
            "steady" => Ok(Self::Steady),
            "polite" => Ok(Self::Polite),
            "custom" => Ok(Self::Custom),
            _ => anyhow::bail!("无效的重试模式: {}", value),
        }
    }
}

/// 普通 429 的可配置重试策略。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RetryPolicy {
    /// 普通 429 后的跨请求冷却时间；0 表示不进入跨请求冷却。
    pub rate_limit_cooldown_ms: u64,
    /// 每个凭据的请求重试预算。非默认策略会按账号数放大，并受全局上限保护。
    pub max_request_retries: usize,
    /// 指数退避基础时长。
    pub base_backoff_ms: u64,
    /// 指数退避最大时长。
    pub max_backoff_ms: u64,
    /// 普通 429 后是否优先切换其它凭据。
    pub credential_switch_on_429: bool,
    /// 是否尊重上游 Retry-After 头。
    pub respect_retry_after: bool,
}

impl RetryPolicy {
    pub fn preset(mode: RetryMode) -> Self {
        match mode {
            RetryMode::Failover => Self {
                rate_limit_cooldown_ms: 0,
                max_request_retries: 3,
                base_backoff_ms: 1_000,
                max_backoff_ms: 8_000,
                credential_switch_on_429: true,
                respect_retry_after: false,
            },
            RetryMode::Turbo => Self {
                rate_limit_cooldown_ms: 1_000,
                max_request_retries: 12,
                base_backoff_ms: 100,
                max_backoff_ms: 1_000,
                credential_switch_on_429: true,
                respect_retry_after: false,
            },
            RetryMode::Fast => Self {
                rate_limit_cooldown_ms: 3_000,
                max_request_retries: 9,
                base_backoff_ms: 200,
                max_backoff_ms: 2_000,
                credential_switch_on_429: true,
                respect_retry_after: false,
            },
            RetryMode::Balanced => Self {
                rate_limit_cooldown_ms: 10_000,
                max_request_retries: 9,
                base_backoff_ms: 500,
                max_backoff_ms: 5_000,
                credential_switch_on_429: true,
                respect_retry_after: false,
            },
            RetryMode::Steady => Self {
                rate_limit_cooldown_ms: 30_000,
                max_request_retries: 6,
                base_backoff_ms: 1_000,
                max_backoff_ms: 10_000,
                credential_switch_on_429: true,
                respect_retry_after: true,
            },
            RetryMode::Polite => Self {
                rate_limit_cooldown_ms: 60_000,
                max_request_retries: 4,
                base_backoff_ms: 2_000,
                max_backoff_ms: 30_000,
                credential_switch_on_429: false,
                respect_retry_after: true,
            },
            RetryMode::Custom => Self::preset(RetryMode::Fast),
        }
    }

    pub fn effective(mode: RetryMode, custom: Option<&RetryPolicy>) -> anyhow::Result<Self> {
        let policy = if mode == RetryMode::Custom {
            custom
                .cloned()
                .unwrap_or_else(|| Self::preset(RetryMode::Fast))
        } else {
            Self::preset(mode)
        };

        policy.validate()?;
        Ok(policy)
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        if self.rate_limit_cooldown_ms > 120_000 {
            anyhow::bail!("rateLimitCooldownMs 必须在 0..=120000 之间");
        }
        if !(1..=30).contains(&self.max_request_retries) {
            anyhow::bail!("maxRequestRetries 必须在 1..=30 之间");
        }
        if !(50..=30_000).contains(&self.base_backoff_ms) {
            anyhow::bail!("baseBackoffMs 必须在 50..=30000 之间");
        }
        if self.max_backoff_ms < self.base_backoff_ms || self.max_backoff_ms > 120_000 {
            anyhow::bail!("maxBackoffMs 必须在 baseBackoffMs..=120000 之间");
        }
        Ok(())
    }
}

/// KNA 应用配置
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Config {
    #[serde(default = "default_host")]
    pub host: String,

    #[serde(default = "default_port")]
    pub port: u16,

    #[serde(default = "default_region")]
    pub region: String,

    /// Auth Region（用于 Token 刷新），未配置时回退到 region
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auth_region: Option<String>,

    /// API Region（用于 API 请求），未配置时回退到 region
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_region: Option<String>,

    #[serde(default = "default_kiro_version")]
    pub kiro_version: String,

    #[serde(default)]
    pub machine_id: Option<String>,

    #[serde(default)]
    pub api_key: Option<String>,

    #[serde(default = "default_system_version")]
    pub system_version: String,

    #[serde(default = "default_node_version")]
    pub node_version: String,

    #[serde(default = "default_tls_backend")]
    pub tls_backend: TlsBackend,

    /// 与上游 API 建立连接的截止时间（秒）。
    #[serde(default = "default_upstream_connect_timeout_secs")]
    pub upstream_connect_timeout_secs: u64,

    /// 等待上游响应头或下一次 body 读取的最长静默时间（秒）。
    #[serde(default = "default_upstream_read_timeout_secs")]
    pub upstream_read_timeout_secs: u64,

    /// 整个上游请求（含 body）的截止时间（秒）。持续输出的流无法重置它，
    /// 因此它同时限制了单次回复的最长时长。默认 0（不设）：仍在输出的流不会
    /// 被中途切断，卡死的上游由 `upstream_read_timeout_secs` 切断。
    #[serde(default = "default_upstream_total_timeout_secs")]
    pub upstream_total_timeout_secs: u64,

    /// 外部 count_tokens API 地址（可选）
    #[serde(default)]
    pub count_tokens_api_url: Option<String>,

    /// count_tokens API 密钥（可选）
    #[serde(default)]
    pub count_tokens_api_key: Option<String>,

    /// count_tokens API 认证类型（可选，"x-api-key" 或 "bearer"，默认 "x-api-key"）
    #[serde(default = "default_count_tokens_auth_type")]
    pub count_tokens_auth_type: String,

    /// HTTP 代理地址（可选）
    /// 支持格式: http://host:port, https://host:port, socks5://host:port
    #[serde(default)]
    pub proxy_url: Option<String>,

    /// 代理认证用户名（可选）
    #[serde(default)]
    pub proxy_username: Option<String>,

    /// 代理认证密码（可选）
    #[serde(default)]
    pub proxy_password: Option<String>,

    /// Admin API 密钥（可选，启用 Admin API 功能）
    #[serde(default)]
    pub admin_api_key: Option<String>,

    /// 上一次成功更新前正在运行的版本号，用于在前端展示「回退到 vX.Y.Z」按钮。
    /// 实际回退动作通过 `<exe>.backup` 文件完成，无需访问网络。
    #[serde(default)]
    pub update_previous_version: Option<String>,

    /// GitHub Personal Access Token（可选）。设置后 GitHub Releases 接口会带上
    /// `Authorization: Bearer <token>`，把限流从匿名 60/h 提到认证 5000/h。
    /// 仅需 `public_repo` 读取权限即可。
    #[serde(default)]
    pub github_token: Option<String>,

    /// 上一次成功完成在线更新的时间（RFC3339）。前端用于显示「上次更新于 …」。
    #[serde(default)]
    pub update_last_applied_at: Option<String>,

    /// 是否启用无人值守自动更新。开启后服务会在每天的 `update_auto_apply_time`
    /// 时刻检查 GitHub Releases，发现新版本即自动下载二进制并替换重启。
    #[serde(default)]
    pub update_auto_apply: bool,

    /// 自动更新的每日触发时间（本地时区，`HH:MM` 24 小时制）。
    /// 默认 03:00 凌晨执行，对在线服务影响最小。
    #[serde(default = "default_update_auto_apply_time")]
    pub update_auto_apply_time: String,

    /// 负载均衡模式（"priority" / "balanced" / "least_conn"，默认 "least_conn" 最少负载）
    #[serde(default = "default_load_balancing_mode")]
    pub load_balancing_mode: String,

    /// 余额后台刷新间隔（秒）。缺省时读环境变量 KIRO_RS_BALANCE_REFRESH_INTERVAL_SECS，
    /// 都未配置时为 300；0 表示关闭后台刷新。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_refresh_interval_secs: Option<u64>,

    /// 代理健康检查后是否自动轮换凭据代理（默认 true）
    #[serde(default = "default_true_flag")]
    pub proxy_auto_rotate_enabled: bool,

    /// 自动轮换找不到可用代理时是否把凭据回退为直连（默认 false）
    #[serde(default)]
    pub proxy_direct_fallback_enabled: bool,

    /// 反转优先级：开启后 priority 数值越大越优先（默认 false）
    #[serde(default)]
    pub invert_priority: bool,

    /// 代理均衡模式（"sticky" / "round_robin" / "least_load"）
    #[serde(default = "default_proxy_balancing_mode")]
    pub proxy_balancing_mode: String,

    /// 账号级 429 触发时是否对当前凭据进入冷却并故障转移（默认 true）。
    ///
    /// 关闭后：账号级 429 按普通瞬态错误重试，不冷却、不切换凭据。
    /// 开启后：suspicious activity 风控冷却 `account_throttle_cooldown_secs` 秒，
    /// 速率类限流（`USER_REQUEST_RATE_EXCEEDED` 等）冷却 `account_rate_limit_cooldown_secs` 秒，
    /// 并立即切换到下一个可用凭据。
    #[serde(default = "default_account_throttle_failover")]
    pub account_throttle_failover: bool,

    /// 账号级风控（suspicious activity）冷却时长（秒，默认 1800 = 30 分钟）。
    #[serde(default = "default_account_throttle_cooldown_secs")]
    pub account_throttle_cooldown_secs: u64,

    /// 账号级速率类 429（`USER_REQUEST_RATE_EXCEEDED` 等）冷却时长（秒，默认 30）。
    ///
    /// 这类限流通常几秒内自行恢复，且常在多个账号上同时出现；沿用风控的长冷却
    /// 会把整个号池一次性冷却掉。
    #[serde(default = "default_account_rate_limit_cooldown_secs")]
    pub account_rate_limit_cooldown_secs: u64,

    /// 账号级 429 在命中窗口内累计多少次才冷却并切换凭据（默认 1，即首次命中就切换）。
    ///
    /// 大于 1 时，未达阈值的命中只在原凭据上退避 `account_throttle_retry_delay_ms` 后重试，
    /// 用于容忍上游偶发的账号级 429。
    #[serde(default = "default_account_throttle_min_hits")]
    pub account_throttle_min_hits: u32,

    /// 账号级 429 未达冷却阈值时，原凭据重试前的退避毫秒数（默认 800）。
    #[serde(default = "default_account_throttle_retry_delay_ms")]
    pub account_throttle_retry_delay_ms: u64,

    /// 账号级 429 命中计数的时间窗口（秒，默认 60）。窗口过期后从 1 重新计数。
    #[serde(default = "default_account_throttle_hit_window_secs")]
    pub account_throttle_hit_window_secs: u64,

    /// 非账号级 429（如 `INSUFFICIENT_MODEL_CAPACITY`）是否在网关内重试（默认 true）。
    ///
    /// 关闭后这类 429 直接返回客户端，由客户端自行退避。
    #[serde(default = "default_true")]
    pub model_api_429_retry_enabled: bool,

    /// 当前请求作用域没有可用凭据时，是否恢复因连续失败（`TooManyFailures`）禁用的凭据（默认 true）。
    #[serde(default = "default_true")]
    pub self_heal_enabled: bool,

    /// 同一凭据两次自愈之间的最小间隔秒数（默认 300）。
    #[serde(default = "default_self_heal_min_interval_secs")]
    pub self_heal_min_interval_secs: u64,

    /// 同一凭据连续自愈后仍无成功调用的最大轮数（默认 5，0 表示不限）。
    /// 达到上限后保持禁用，等待人工处理。
    #[serde(default = "default_self_heal_max_consecutive_rounds")]
    pub self_heal_max_consecutive_rounds: u32,

    /// 是否识别上游的账号封禁（suspended）响应并以 `Suspended` 原因禁用凭据（默认 true）。
    #[serde(default = "default_true")]
    pub suspended_detection_enabled: bool,

    /// 额外的封禁关键词（大小写不敏感，任一命中即视为封禁）。
    #[serde(default)]
    pub suspended_ban_keywords: Vec<String>,

    /// 会话粘性路由：同一 conversationId 的后续请求优先沿用上一轮成功的凭据（默认 true）。
    #[serde(default = "default_true")]
    pub session_affinity_enabled: bool,

    /// 会话绑定有效期秒数（默认 3600，下限 60）。
    #[serde(default = "default_session_affinity_ttl_secs")]
    pub session_affinity_ttl_secs: u64,

    /// 自定义响应头规则（/v1 与 /cc/v1 响应统一注入，Admin 可热更新）。
    #[serde(default = "crate::model::custom_headers::default_custom_headers")]
    pub custom_headers: Vec<crate::model::custom_headers::CustomHeaderRule>,

    /// 缓存计量模拟总开关（默认 true，Admin 可热切换）。关闭时不查不写，全部计入 input。
    #[serde(default = "default_true")]
    pub cache_metering_enabled: bool,

    /// 缓存计量条目容量（默认 262144，钳到 1024..=8388608，修改后需重启）。
    #[serde(default = "default_cache_metering_capacity")]
    pub cache_metering_capacity: usize,

    /// 是否把缓存计量表落盘到 cache_dir/cache_metering.json（默认 false，修改后需重启）。
    #[serde(default)]
    pub cache_metering_persist_enabled: bool,

    /// 是否记录 miss 归因（过期 / 容量淘汰墓碑表，默认 true，修改后需重启）。
    #[serde(default = "default_true")]
    pub cache_metering_miss_diagnostics: bool,

    /// 逐凭据模型列表缓存有效期秒数（默认 3600）。
    ///
    /// 缓存用于模型感知路由：凭据的模型列表中不含请求模型时跳过该凭据；
    /// 缓存缺失时回退到按订阅名（FREE 不支持 Opus）判断。
    #[serde(default = "default_model_cache_ttl_secs")]
    pub model_cache_ttl_secs: u64,

    /// 月度额度重置后是否自动恢复因额度耗尽（`QuotaExceeded`）而禁用的凭据（默认 false）。
    ///
    /// 开启后：后台余额刷新任务会在凭据自身的 `nextResetAt` 到期后复查一次余额，
    /// 确认订阅额度恢复为正数才重新启用；手动禁用、Token 失效等其它原因禁用的凭据不受影响。
    #[serde(default)]
    pub quota_reset_recovery_enabled: bool,

    /// 普通 429 重试策略模式。默认 `failover` 保持当前项目行为。
    #[serde(default = "default_retry_mode")]
    pub retry_mode: RetryMode,

    /// `retry_mode = custom` 时使用的普通 429 自定义策略。
    #[serde(default)]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_policy: Option<RetryPolicy>,

    /// 是否开启非流式响应的 thinking 块提取（默认 true）
    ///
    /// 启用后，非流式响应中的 `<thinking>...</thinking>` 标签会被解析为
    /// 独立的 `{"type": "thinking", ...}` 内容块,与流式响应行为一致。
    #[serde(default = "default_extract_thinking")]
    pub extract_thinking: bool,

    /// 工具兼容模式。默认 `claude-code`：把 Claude Code 内置工具名/入参双向适配为
    /// Kiro 内置工具；`raw` 保留旧行为、直接透传客户端工具 schema，用于排障。
    #[serde(default = "default_tool_compatibility_mode")]
    pub tool_compatibility_mode: ToolCompatibilityMode,

    /// 默认端点名称（凭据未显式指定 endpoint 时使用，默认 "ide"）
    #[serde(default = "default_endpoint")]
    pub default_endpoint: String,

    /// 是否启用请求链路追踪（写 traces.db）。默认 true。
    ///
    /// 关闭后：不再写入 trace 记录、不走 TraceSink，但 `GET /api/admin/traces`
    /// 仍可查询历史已存记录。适合隐私敏感或磁盘紧张的场景。
    #[serde(default = "default_trace_enabled")]
    pub trace_enabled: bool,

    /// 请求链路追踪记录保留天数（默认 7）。后台任务每天清理超期记录。
    #[serde(default = "default_trace_retention_days")]
    pub trace_retention_days: u32,

    /// 请求用量日志（usage_log.*.jsonl + 聚合桶）保留天数（默认 31）。
    #[serde(default = "default_usage_log_retention_days")]
    pub usage_log_retention_days: u32,

    /// 端点特定的配置
    ///
    /// 键为端点名（如 "ide" / "cli"），值为该端点自由定义的参数对象。
    /// 未在此表出现的端点沿用实现内置默认值。
    #[serde(default)]
    pub endpoints: HashMap<String, serde_json::Value>,

    /// 配置文件路径（运行时元数据，不写入 JSON）
    #[serde(skip)]
    config_path: Option<PathBuf>,
}

fn default_host() -> String {
    "127.0.0.1".to_string()
}

fn default_port() -> u16 {
    8080
}

fn default_region() -> String {
    "us-east-1".to_string()
}

fn default_kiro_version() -> String {
    "2.3.0".to_string()
}

fn default_system_version() -> String {
    "macos".to_string()
}

fn default_node_version() -> String {
    "22.22.0".to_string()
}

fn default_count_tokens_auth_type() -> String {
    "x-api-key".to_string()
}

fn default_tls_backend() -> TlsBackend {
    TlsBackend::Rustls
}

fn default_upstream_connect_timeout_secs() -> u64 {
    15
}

fn default_upstream_read_timeout_secs() -> u64 {
    120
}

fn default_upstream_total_timeout_secs() -> u64 {
    // 不设整请求截止时间，静默由读超时（默认 120 秒）负责。
    0
}

fn default_true_flag() -> bool {
    true
}

fn default_load_balancing_mode() -> String {
    // 默认最少负载：把请求优先分给当前在途请求数最少的凭据，避免高优先级凭据被打爆。
    "least_conn".to_string()
}

fn default_proxy_balancing_mode() -> String {
    "sticky".to_string()
}

fn default_account_throttle_failover() -> bool {
    true
}

fn default_account_throttle_cooldown_secs() -> u64 {
    30 * 60
}

fn default_account_rate_limit_cooldown_secs() -> u64 {
    30
}

fn default_true() -> bool {
    true
}

fn default_account_throttle_min_hits() -> u32 {
    1
}

fn default_account_throttle_retry_delay_ms() -> u64 {
    800
}

fn default_account_throttle_hit_window_secs() -> u64 {
    60
}

fn default_self_heal_min_interval_secs() -> u64 {
    300
}

fn default_session_affinity_ttl_secs() -> u64 {
    3600
}

fn default_cache_metering_capacity() -> usize {
    262_144
}

fn default_model_cache_ttl_secs() -> u64 {
    3600
}

fn default_self_heal_max_consecutive_rounds() -> u32 {
    5
}

fn default_retry_mode() -> RetryMode {
    RetryMode::Failover
}

fn default_update_auto_apply_time() -> String {
    "03:00".to_string()
}

fn default_extract_thinking() -> bool {
    true
}

fn default_tool_compatibility_mode() -> ToolCompatibilityMode {
    ToolCompatibilityMode::ClaudeCode
}

fn default_endpoint() -> String {
    crate::kiro::endpoint::ide::IDE_ENDPOINT_NAME.to_string()
}

fn default_trace_enabled() -> bool {
    true
}

fn default_trace_retention_days() -> u32 {
    7
}

fn default_usage_log_retention_days() -> u32 {
    31
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            region: default_region(),
            auth_region: None,
            api_region: None,
            kiro_version: default_kiro_version(),
            machine_id: None,
            api_key: None,
            system_version: default_system_version(),
            node_version: default_node_version(),
            tls_backend: default_tls_backend(),
            upstream_connect_timeout_secs: default_upstream_connect_timeout_secs(),
            upstream_read_timeout_secs: default_upstream_read_timeout_secs(),
            upstream_total_timeout_secs: default_upstream_total_timeout_secs(),
            count_tokens_api_url: None,
            count_tokens_api_key: None,
            count_tokens_auth_type: default_count_tokens_auth_type(),
            proxy_url: None,
            proxy_username: None,
            proxy_password: None,
            admin_api_key: None,
            update_previous_version: None,
            github_token: None,
            update_last_applied_at: None,
            update_auto_apply: false,
            update_auto_apply_time: default_update_auto_apply_time(),
            load_balancing_mode: default_load_balancing_mode(),
            invert_priority: false,
            proxy_auto_rotate_enabled: true,
            proxy_direct_fallback_enabled: false,
            balance_refresh_interval_secs: None,
            proxy_balancing_mode: default_proxy_balancing_mode(),
            account_throttle_failover: default_account_throttle_failover(),
            account_throttle_cooldown_secs: default_account_throttle_cooldown_secs(),
            account_rate_limit_cooldown_secs: default_account_rate_limit_cooldown_secs(),
            account_throttle_min_hits: default_account_throttle_min_hits(),
            account_throttle_retry_delay_ms: default_account_throttle_retry_delay_ms(),
            account_throttle_hit_window_secs: default_account_throttle_hit_window_secs(),
            model_api_429_retry_enabled: true,
            self_heal_enabled: true,
            self_heal_min_interval_secs: default_self_heal_min_interval_secs(),
            self_heal_max_consecutive_rounds: default_self_heal_max_consecutive_rounds(),
            suspended_detection_enabled: true,
            suspended_ban_keywords: Vec::new(),
            session_affinity_enabled: true,
            session_affinity_ttl_secs: default_session_affinity_ttl_secs(),
            custom_headers: crate::model::custom_headers::default_custom_headers(),
            cache_metering_enabled: true,
            cache_metering_capacity: default_cache_metering_capacity(),
            cache_metering_persist_enabled: false,
            cache_metering_miss_diagnostics: true,
            model_cache_ttl_secs: default_model_cache_ttl_secs(),
            quota_reset_recovery_enabled: false,
            retry_mode: default_retry_mode(),
            retry_policy: None,
            extract_thinking: default_extract_thinking(),
            tool_compatibility_mode: default_tool_compatibility_mode(),
            default_endpoint: default_endpoint(),
            trace_enabled: default_trace_enabled(),
            trace_retention_days: default_trace_retention_days(),
            usage_log_retention_days: default_usage_log_retention_days(),
            endpoints: HashMap::new(),
            config_path: None,
        }
    }
}

impl Config {
    /// 获取默认配置文件路径
    /// 解析余额后台刷新间隔：配置字段优先，其次环境变量，缺省 300 秒；0 表示关闭
    pub fn resolve_balance_refresh_interval(
        &self,
        env_value: Result<String, std::env::VarError>,
    ) -> anyhow::Result<std::time::Duration> {
        let seconds = if let Some(seconds) = self.balance_refresh_interval_secs {
            seconds
        } else {
            match env_value {
                Ok(value) => value.trim().parse::<u64>().context(
                    "KIRO_RS_BALANCE_REFRESH_INTERVAL_SECS 必须是非负整数（秒，0 表示关闭）",
                )?,
                Err(std::env::VarError::NotPresent) => 300,
                Err(std::env::VarError::NotUnicode(_)) => {
                    anyhow::bail!(
                        "KIRO_RS_BALANCE_REFRESH_INTERVAL_SECS 必须是有效的 Unicode 字符串"
                    )
                }
            }
        };
        Ok(std::time::Duration::from_secs(seconds))
    }

    pub fn default_config_path() -> &'static str {
        "config.json"
    }

    /// 获取有效的 Auth Region（用于 Token 刷新）
    /// 优先使用 auth_region，未配置时回退到 region
    pub fn effective_auth_region(&self) -> &str {
        self.auth_region.as_deref().unwrap_or(&self.region)
    }

    /// 获取有效的 API Region（用于 API 请求）
    /// 优先使用 api_region，未配置时回退到 region
    pub fn effective_api_region(&self) -> &str {
        self.api_region.as_deref().unwrap_or(&self.region)
    }

    /// 从文件加载配置
    pub fn load<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        let path = path.as_ref();
        if !path.exists() {
            // 配置文件不存在，返回默认配置
            let mut config = Self::default();
            config.config_path = Some(path.to_path_buf());
            return Ok(config);
        }

        let content = fs::read_to_string(path)?;
        let mut config: Config = serde_json::from_str(&content)?;
        config.config_path = Some(path.to_path_buf());

        // 用户手工把字符串字段清空（如 `"updateAutoApplyTime": ""`）时，serde 默认值不会
        // 介入；这里把"看起来像空"的关键字段回退到默认值，避免后续业务用到
        // 空字符串导致难以诊断的错误。
        if config.update_auto_apply_time.trim().is_empty() {
            config.update_auto_apply_time = default_update_auto_apply_time();
        }

        Ok(config)
    }

    /// 获取配置文件路径（如果有）
    pub fn config_path(&self) -> Option<&Path> {
        self.config_path.as_deref()
    }

    /// 将当前配置写回原始配置文件
    pub fn save(&self) -> anyhow::Result<()> {
        let path = self
            .config_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("配置文件路径未知，无法保存配置"))?;

        let content = serde_json::to_string_pretty(self).context("序列化配置失败")?;
        fs::write(path, content)
            .with_context(|| format!("写入配置文件失败: {}", path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_deadlines_default_for_existing_configs() {
        let config: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(config.upstream_connect_timeout_secs, 15);
        assert_eq!(config.upstream_read_timeout_secs, 120);
        assert_eq!(Config::default().upstream_connect_timeout_secs, 15);
        assert_eq!(Config::default().upstream_read_timeout_secs, 120);
    }

    /// 默认不设整请求截止时间，仍在输出的长回复不会被切断。
    #[test]
    fn upstream_total_timeout_defaults_to_disabled() {
        let config: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(config.upstream_total_timeout_secs, 0);
        assert_eq!(Config::default().upstream_total_timeout_secs, 0);
    }

    #[test]
    fn upstream_deadlines_accept_explicit_values() {
        let config: Config = serde_json::from_str(
            r#"{"upstreamConnectTimeoutSecs":7,"upstreamReadTimeoutSecs":45,"upstreamTotalTimeoutSecs":1800}"#,
        )
        .unwrap();
        assert_eq!(config.upstream_connect_timeout_secs, 7);
        assert_eq!(config.upstream_read_timeout_secs, 45);
        assert_eq!(config.upstream_total_timeout_secs, 1800);
    }

    #[test]
    fn quota_reset_recovery_is_disabled_by_default() {
        assert!(!Config::default().quota_reset_recovery_enabled);

        let config: Config = serde_json::from_str("{}").unwrap();
        assert!(!config.quota_reset_recovery_enabled);

        let config: Config =
            serde_json::from_str(r#"{"quotaResetRecoveryEnabled": true}"#).unwrap();
        assert!(config.quota_reset_recovery_enabled);
    }
}
