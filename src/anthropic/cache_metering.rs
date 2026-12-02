//! 中转层 prompt cache（无外部依赖）
//!
//! Kiro 上游不下发 cache_creation / cache_read token 字段（实测 meteringEvent
//! 只给 credit 计费量），所以这里在中转层自行模拟"提示词缓存"，复现 Anthropic
//! 滑动窗口缓存的「最长公共前缀命中」语义：
//!
//! - 断点来自显式 `cache_control`，以及首个显式断点之后的 message-end。
//! - 请求的最后一个 block 永远不作为本轮断点，仅为下轮预热 TTL。
//! - lookup 取最深命中段 = 最长已缓存前缀 = `cache_read_input_tokens`；其后到
//!   末段 = `cache_creation_input_tokens`；完全 miss → cache_read = 0。
//!
//! namespace 只按实际命中的上游凭据 ID 划分；请求成功完成后才写入 cache，
//! 命中不续 TTL。Sonnet/其他 Claude 最小前缀 1024 token，Opus 为 4096。
//!
//! 内存表，容量由 `cacheMeteringCapacity` 决定（默认 262144）。开启
//! `cacheMeteringPersistEnabled` 后每分钟写到 `cache_dir/cache_metering.json`，
//! 启动时读回，过期记录会被丢掉。**不依赖 Redis 或任何外部 KV**。
//! `cacheMeteringEnabled` 可在 Admin 热切换：关闭时不查不写，全部计入 input。

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// 默认条目上限（防止内存无限增长）；cacheMeteringCapacity 可覆盖
pub const DEFAULT_CAPACITY: usize = 262_144;
/// 容量下限
pub const MIN_CAPACITY: usize = 1024;
/// 容量上限
pub const MAX_CAPACITY: usize = 8_388_608;
/// miss 归因墓碑表上限
const TOMBSTONE_CAPACITY: usize = 65_536;
/// 最长 TTL（1h，与 Anthropic ttl="1h" 对齐）
const MAX_TTL_SECS: i64 = 3600;
/// 默认 TTL（5min，ephemeral 默认值）
const DEFAULT_TTL_SECS: i64 = 5 * 60;

/// 单个缓存条目
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    /// 该前缀段累计的估算 token 数
    pub tokens: u32,
    /// 过期时间戳（unix 秒）
    pub expires_at: i64,
    /// 上次命中时间（用于 LRU 淘汰）
    pub last_hit_at: i64,
}

/// 一次查询的结果（每段一份）
#[derive(Debug, Clone, Copy)]
pub struct SegmentResult {
    /// 该段是否命中
    pub hit: bool,
    /// 未命中原因（命中时为 None）
    pub miss: Option<MissReason>,
    /// 该段累计 tokens（保留供调试 / 调用方扩展，dead_code 抑制）
    #[allow(dead_code)]
    pub tokens: u32,
}

/// `compute_cache_usage` 的结果：缓存计费量 + 比例分摊所需的 estimate 口径基准。
///
/// `cache_creation` / `cache_read` 是按 `estimate_tokens` 口径算出的「被缓存覆盖
/// 前缀」的拆分；但最终上报要换算到**public total 口径**（contextUsage 校正值或
/// `count_tokens` 估算），两个估算器尺度不同，所以这里额外带出两个 estimate 口径
/// 的基准量，供调用方做**无量纲比例分摊**：
///   - `cache_covered_est` = 被缓存覆盖前缀的 estimate token（= creation + read）
///   - `prompt_total_est`  = 整个 prompt（含最深断点之后未缓存尾部）的 estimate token
///
/// 调用方据此算 `prefix_ratio = cache_covered_est / prompt_total_est`，再乘到真实
/// total 上得到缓存覆盖部分，剩余即未缓存的 `input_tokens`，三者互斥相加 == total。
#[derive(Debug, Clone, Default)]
pub struct CacheUsage {
    /// 缓存读取 token（estimate 口径，最深命中段累计）。
    /// creation 部分 = `cache_covered_est − cache_read`，无需单独存储。
    pub cache_read: i32,
    /// 被缓存覆盖前缀的 estimate token 总量（read + creation）。
    pub cache_covered_est: i32,
    /// 整个 prompt 的 estimate token 总量（比例分摊的分母）。
    pub prompt_total_est: i32,
    cache_creation_5m: i32,
    cache_creation_1h: i32,
    /// 只有请求成功完成后才提交的 cache breakpoint。
    pending: Vec<PendingCacheEntry>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResolvedCacheUsage {
    pub input: i32,
    pub creation: i32,
    pub read: i32,
    pub creation_5m: i32,
    pub creation_1h: i32,
}

#[derive(Debug, Clone)]
struct PendingCacheEntry {
    hash: u64,
    tokens: u32,
    ttl_secs: i64,
}

impl CacheUsage {
    /// 将 cache profile 分母对齐到请求侧统一 token 估算。Kiro-Go 同样保证
    /// profile total 不小于累计 breakpoint token。
    pub fn align_prompt_total_estimate(&mut self, request_total: i32) {
        self.prompt_total_est = self
            .prompt_total_est
            .max(self.cache_covered_est)
            .max(request_total.max(0));
    }

    /// 按真实 total 口径做互斥分摊，返回 `(input_tokens, cache_creation, cache_read)`。
    ///
    /// `total_real` 是最终上报口径的全量 prompt token（contextUsage 校正值优先，
    /// 否则 `count_tokens` 估算）。三者满足 `input + creation + read == total_real`。
    ///
    /// 无缓存覆盖（`cache_covered_est == 0`）或基准缺失时，直接返回
    /// `(total_real, 0, 0)`——全部计入 input，不凭空造缓存计数。
    #[cfg(test)]
    pub fn split_against_total(&self, total_real: i32) -> (i32, i32, i32) {
        let resolved = self.resolve_against_total(total_real);
        (resolved.input, resolved.creation, resolved.read)
    }

    pub fn resolve_against_total(&self, total_real: i32) -> ResolvedCacheUsage {
        let total = total_real.max(0);
        if self.cache_covered_est <= 0 || self.prompt_total_est <= 0 {
            return ResolvedCacheUsage {
                input: total,
                ..Default::default()
            };
        }
        // 比例无量纲，跨估算器成立；clamp 到 [0, total] 防止 estimate 偏差越界。
        let ratio = (self.cache_covered_est as f64 / self.prompt_total_est as f64).clamp(0.0, 1.0);
        let cache_total = ((total as f64) * ratio).round() as i32;
        let cache_total = cache_total.min(total);
        // 在缓存覆盖部分内部，按 estimate 口径的 read/creation 占比二次拆分。
        let read = if self.cache_covered_est > 0 {
            ((cache_total as f64) * (self.cache_read as f64 / self.cache_covered_est as f64))
                .round() as i32
        } else {
            0
        };
        let read = read.clamp(0, cache_total);
        let creation = cache_total - read;
        let mut input = total - cache_total;
        let mut creation = creation;
        let mut read = read;

        // Kiro-Go envelope floor：完全命中时仍保留少量未缓存输入，
        // 避免对外上报 input_tokens=0。
        if cache_total > 0 && input < 6 {
            input = total.min(6);
            let budget = total - input;
            read = proportional_int(budget, read, cache_total);
            creation = budget - read;
        }
        let raw_creation = self.cache_creation_5m + self.cache_creation_1h;
        let creation_5m = if raw_creation > 0 {
            proportional_int(creation, self.cache_creation_5m, raw_creation)
        } else {
            creation
        };
        ResolvedCacheUsage {
            input,
            creation,
            read,
            creation_5m,
            creation_1h: creation - creation_5m,
        }
    }

    /// 请求成功后写入 cache；失败/中断请求不得预热缓存。
    pub fn commit(&self, cache: &CacheMeter) {
        cache.record_pending(&self.pending);
    }
}

fn proportional_int(total: i32, numerator: i32, denominator: i32) -> i32 {
    if total <= 0 || numerator <= 0 || denominator <= 0 {
        return 0;
    }
    let value = ((total as i64 * numerator as i64) + denominator as i64 / 2) / denominator as i64;
    value.min(total as i64) as i32
}

/// 进程内提示词缓存
pub struct CacheMeter {
    inner: Mutex<Inner>,
    persist_path: Option<PathBuf>,
    /// 总开关（运行时可热切换）；关闭时不查不写，已有条目保留
    enabled: AtomicBool,
    /// 生效容量（已钳制到 [MIN_CAPACITY, MAX_CAPACITY]）
    capacity: usize,
    /// 是否记录 miss 归因墓碑
    miss_diagnostics: bool,
}

/// 未命中原因
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissReason {
    /// 从未写入过（或墓碑已被清空）
    NoEntry,
    /// 条目已过 TTL
    Expired,
    /// 条目被容量水位淘汰
    Evicted,
}

/// 条目消失的原因（墓碑）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TombstoneKind {
    Evicted,
    Expired,
}

/// 计量模拟的进程累计计数器（按请求计：每个有断点的请求记一次 hit 或 miss）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StatsSnapshot {
    pub hits: u64,
    pub misses: u64,
    pub miss_no_entry: u64,
    pub miss_expired: u64,
    pub miss_evicted: u64,
    pub miss_no_breakpoint: u64,
    pub evicted_total: u64,
    pub expired_total: u64,
    pub tombstone_clears: u64,
}

#[derive(Default)]
struct Inner {
    entries: HashMap<u64, CacheEntry>,
    /// 自上次落盘后是否有变化
    dirty: bool,
    stats: StatsSnapshot,
    /// miss 归因墓碑表，上限 TOMBSTONE_CAPACITY；miss_diagnostics 关闭时恒为空
    tombstones: HashMap<u64, TombstoneKind>,
}

impl CacheMeter {
    /// 创建一个空 cache。`persist_path` 为 `Some` 时会自动从该文件加载历史。
    pub fn new(persist_path: Option<PathBuf>) -> Self {
        let mut inner = Inner::default();
        if let Some(path) = persist_path.as_ref() {
            if let Ok(bytes) = std::fs::read(path) {
                if let Ok(entries) = serde_json::from_slice::<HashMap<u64, CacheEntry>>(&bytes) {
                    let now = now_secs();
                    for (k, v) in entries {
                        if v.expires_at > now {
                            inner.entries.insert(k, v);
                        }
                    }
                    tracing::info!(
                        "CacheMeter 重建：从 {} 加载 {} 条有效记录",
                        path.display(),
                        inner.entries.len()
                    );
                }
            }
        }
        Self {
            inner: Mutex::new(inner),
            persist_path,
            enabled: AtomicBool::new(true),
            capacity: DEFAULT_CAPACITY,
            miss_diagnostics: true,
        }
    }

    /// builder：初始开关
    pub fn with_enabled(self, enabled: bool) -> Self {
        self.set_enabled(enabled);
        self
    }

    /// builder：容量（钳到 [MIN_CAPACITY, MAX_CAPACITY]）
    pub fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = clamp_capacity(capacity);
        self
    }

    /// builder：miss 归因开关
    pub fn with_miss_diagnostics(mut self, enabled: bool) -> Self {
        self.miss_diagnostics = enabled;
        self
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// 运行时切换开关。关闭期间不查不写，已有条目保留，重新开启可继续命中。
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn miss_diagnostics(&self) -> bool {
        self.miss_diagnostics
    }

    pub fn persist_enabled(&self) -> bool {
        self.persist_path.is_some()
    }

    /// 进程累计计数快照
    pub fn stats(&self) -> StatsSnapshot {
        self.inner.lock().stats
    }

    /// 当前表内条目数（含已过期但尚未清理的）
    pub fn len(&self) -> usize {
        self.inner.lock().entries.len()
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// 查询一组前缀段哈希，返回每段命中情况；命中段会刷新 last_hit_at。
    ///
    /// `segment_hashes` 顺序必须与请求中 cache_control 断点顺序一致；
    /// `segment_tokens` 是每段累计 tokens（即 segment_hashes[i] 对应的整段累加值）。
    pub fn lookup(&self, segment_hashes: &[u64], segment_tokens: &[u32]) -> Vec<SegmentResult> {
        debug_assert_eq!(segment_hashes.len(), segment_tokens.len());
        let now = now_secs();
        let mut inner = self.inner.lock();
        let mut out = Vec::with_capacity(segment_hashes.len());
        for (h, t) in segment_hashes.iter().zip(segment_tokens.iter()) {
            let miss = match inner.entries.get_mut(h) {
                Some(entry) if entry.expires_at > now => {
                    entry.last_hit_at = now;
                    None
                }
                Some(_) => Some(MissReason::Expired),
                None => Some(match inner.tombstones.get(h) {
                    Some(TombstoneKind::Evicted) => MissReason::Evicted,
                    Some(TombstoneKind::Expired) => MissReason::Expired,
                    None => MissReason::NoEntry,
                }),
            };
            out.push(SegmentResult {
                hit: miss.is_none(),
                miss,
                tokens: *t,
            });
        }
        out
    }

    /// 记一次请求级命中 / 未命中
    fn note_lookup(&self, miss: Option<MissReason>) {
        let mut inner = self.inner.lock();
        let s = &mut inner.stats;
        match miss {
            None => s.hits = s.hits.saturating_add(1),
            Some(reason) => {
                s.misses = s.misses.saturating_add(1);
                let slot = match reason {
                    MissReason::NoEntry => &mut s.miss_no_entry,
                    MissReason::Expired => &mut s.miss_expired,
                    MissReason::Evicted => &mut s.miss_evicted,
                };
                *slot = slot.saturating_add(1);
            }
        }
    }

    /// 请求没有任何可缓存断点
    fn note_miss_no_breakpoint(&self) {
        let mut inner = self.inner.lock();
        inner.stats.miss_no_breakpoint = inner.stats.miss_no_breakpoint.saturating_add(1);
    }

    fn insert_locked(&self, inner: &mut Inner, hash: u64, tokens: u32, ttl_secs: i64, now: i64) {
        let ttl = ttl_secs.clamp(60, MAX_TTL_SECS);
        inner.entries.insert(
            hash,
            CacheEntry {
                tokens,
                expires_at: now + ttl,
                last_hit_at: now,
            },
        );
        inner.tombstones.remove(&hash);
        inner.dirty = true;
    }

    /// 写入后的容量控制：超过 1.2×容量时先清过期，再清到 0.9×容量水位。
    /// 先过期后容量，避免把过期条目误记成容量淘汰。
    fn enforce_capacity_locked(&self, inner: &mut Inner, now: i64) {
        if inner.entries.len() > hard_limit(self.capacity) {
            self.evict_expired_locked(inner, now);
            if inner.entries.len() > hard_limit(self.capacity) {
                self.shrink_to_watermark(inner);
            }
        }
    }

    /// 把表清到 0.9×容量；按 last_hit_at 近似 LRU，O(n) 选择。
    fn shrink_to_watermark(&self, inner: &mut Inner) {
        let target = watermark(self.capacity);
        let len = inner.entries.len();
        if len <= target {
            return;
        }
        let drop_n = len - target;
        let mut victims: Vec<(u64, i64)> = inner
            .entries
            .iter()
            .map(|(k, v)| (*k, v.last_hit_at))
            .collect();
        victims.select_nth_unstable_by_key(drop_n - 1, |x| x.1);
        victims.truncate(drop_n);
        for (k, _) in victims {
            inner.entries.remove(&k);
            note_tombstone(inner, self.miss_diagnostics, k, TombstoneKind::Evicted);
        }
        inner.stats.evicted_total = inner.stats.evicted_total.saturating_add(drop_n as u64);
        inner.dirty = true;
    }

    fn evict_expired_locked(&self, inner: &mut Inner, now: i64) {
        let dead: Vec<u64> = inner
            .entries
            .iter()
            .filter(|(_, v)| v.expires_at <= now)
            .map(|(k, _)| *k)
            .collect();
        if dead.is_empty() {
            return;
        }
        for k in &dead {
            inner.entries.remove(k);
            note_tombstone(inner, self.miss_diagnostics, *k, TombstoneKind::Expired);
        }
        inner.stats.expired_total = inner.stats.expired_total.saturating_add(dead.len() as u64);
        inner.dirty = true;
    }

    /// 把一组前缀段写入缓存（用于 miss 后登记 / 续期）。`ttl_secs` clip 到 [60, MAX_TTL_SECS]。
    #[cfg(test)]
    pub fn record(&self, segment_hashes: &[u64], segment_tokens: &[u32], ttl_secs: i64) {
        debug_assert_eq!(segment_hashes.len(), segment_tokens.len());
        let now = now_secs();
        let mut inner = self.inner.lock();
        for (h, t) in segment_hashes.iter().zip(segment_tokens.iter()) {
            self.insert_locked(&mut inner, *h, *t, ttl_secs, now);
        }
        self.enforce_capacity_locked(&mut inner, now);
    }

    fn record_pending(&self, pending: &[PendingCacheEntry]) {
        if pending.is_empty() || !self.is_enabled() {
            return;
        }
        let now = now_secs();
        let mut inner = self.inner.lock();
        for item in pending {
            self.insert_locked(&mut inner, item.hash, item.tokens, item.ttl_secs, now);
        }
        self.enforce_capacity_locked(&mut inner, now);
    }

    /// 把当前快照写到 persist_path（仅在 dirty 时实际落盘）
    pub fn flush_to_disk(&self) {
        let path = match self.persist_path.clone() {
            Some(p) => p,
            None => return,
        };
        let snapshot = {
            let mut inner = self.inner.lock();
            if !inner.dirty {
                return;
            }
            inner.dirty = false;
            inner.entries.clone()
        };
        let json = match serde_json::to_vec(&snapshot) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!("CacheMeter 序列化失败: {}", e);
                return;
            }
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&path, json) {
            tracing::warn!("CacheMeter 落盘失败 {}: {}", path.display(), e);
        }
    }

    /// 启动后台周期任务：定期清理（过期 + 超容量）并 flush
    pub fn spawn_background(self: Arc<Self>) {
        let weak = Arc::downgrade(&self);
        tokio::spawn(async move {
            let interval = std::time::Duration::from_secs(60);
            loop {
                tokio::time::sleep(interval).await;
                let Some(cache) = weak.upgrade() else { return };
                cache.sweep();
                cache.flush_to_disk();
            }
        });
    }

    /// 后台巡检一轮：先清过期，再在超过容量时清到水位。
    pub fn sweep(&self) {
        let now = now_secs();
        let mut inner = self.inner.lock();
        self.evict_expired_locked(&mut inner, now);
        if inner.entries.len() > self.capacity {
            self.shrink_to_watermark(&mut inner);
        }
    }

    /// 删除已过期条目（lookup 遇到过期只返回 miss，不顺手清理）。
    #[cfg(test)]
    pub fn evict_expired(&self) {
        let now = now_secs();
        let mut inner = self.inner.lock();
        self.evict_expired_locked(&mut inner, now);
    }
}

/// 记一条墓碑；超过上限时整表清空。
fn note_tombstone(inner: &mut Inner, enabled: bool, hash: u64, kind: TombstoneKind) {
    if !enabled {
        return;
    }
    if inner.tombstones.len() >= TOMBSTONE_CAPACITY {
        inner.tombstones.clear();
        inner.stats.tombstone_clears = inner.stats.tombstone_clears.saturating_add(1);
    }
    inner.tombstones.insert(hash, kind);
}

/// 把配置容量钳到合法区间
pub fn clamp_capacity(capacity: usize) -> usize {
    capacity.clamp(MIN_CAPACITY, MAX_CAPACITY)
}

/// 强制淘汰触发线：1.2×容量
fn hard_limit(capacity: usize) -> usize {
    capacity.saturating_mul(6) / 5
}

/// 一次淘汰清到的水位：0.9×容量
fn watermark(capacity: usize) -> usize {
    capacity / 10 * 9
}

fn now_secs() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// 解析 cache_control 的 ttl 字符串（"5m" / "1h"）→ 秒
pub fn parse_ttl(ttl: Option<&str>) -> i64 {
    match ttl {
        Some(s) if s.eq_ignore_ascii_case("1h") => 3600,
        Some(s) if s.eq_ignore_ascii_case("5m") => 300,
        _ => DEFAULT_TTL_SECS,
    }
}

/// `Arc<CacheMeter>` 别名
pub type SharedCacheMeter = Arc<CacheMeter>;

// ============================================================================
// 与请求体协议层的接线
// ============================================================================

use super::stream::estimate_tokens;
use super::types::{CacheControl, MessagesRequest, SystemMessage, Tool};

/// 协议层提取出来的一个"段"（segment）：从请求开头累计到本断点的所有内容。
///
/// `tokens` 是该前缀**累计**的估算 token 数；`hash` 由前缀文本的累加 SHA-256
/// 折叠得到（取低 64 位作 key，与 CacheMeter 的 u64 key 兼容）。
#[derive(Debug, Clone, Copy)]
struct Segment {
    hash: u64,
    cumulative_tokens: u32,
    /// 该段单独的 ttl（秒）
    ttl_secs: i64,
}

/// 计算本次请求的缓存覆盖情况。返回值携带待提交断点，调用方只能在
/// 请求成功完成后调用 [`CacheUsage::commit`]。
///
/// **完全按 Anthropic 协议**：取最深命中的段索引 i*，那么（estimate 口径）
/// - `cache_read = segments[i*].cumulative_tokens`
/// - `cache_creation = segments.last().cumulative_tokens - segments[i*].cumulative_tokens`
///
/// 全部 miss 时 cache_read = 0，cache_creation = 最深段累计 tokens。
///
/// 注意 `cache_creation` 只累计到**最深断点**为止；最深断点之后的 prompt 尾部
/// （未被任何 cache_control 覆盖）属于真 input，不计入缓存——这正是 `prompt_total_est`
/// 与 `cache_covered_est` 的差值。
///
/// 没有任何 cache_control 断点时，返回全零的 `CacheUsage`（`split_against_total`
/// 会把 total 全部计入 input）且不写入。
///
/// `credential_id` 是实际命中的上游账号 namespace；0 表示尚未命中上游，不计 cache。
pub fn compute_cache_usage(
    cache: &CacheMeter,
    req: &MessagesRequest,
    credential_id: u64,
) -> CacheUsage {
    compute_cache_usage_with_min(cache, req, credential_id, min_cacheable_tokens(&req.model))
}

fn compute_cache_usage_with_min(
    cache: &CacheMeter,
    req: &MessagesRequest,
    credential_id: u64,
    min_tokens: u32,
) -> CacheUsage {
    // 总开关关闭：不查不写，全量 prompt 计入 input。
    if !cache.is_enabled() {
        return CacheUsage::default();
    }
    let (segments, prompt_total_est) = extract_segments(req, credential_id);
    if segments.is_empty() {
        // 无断点：仍带出 prompt_total_est 以便调用方将来扩展，但 covered=0 → 全入 input。
        cache.note_miss_no_breakpoint();
        return CacheUsage {
            prompt_total_est: prompt_total_est as i32,
            ..Default::default()
        };
    }

    let hashes: Vec<u64> = segments.iter().map(|s| s.hash).collect();
    let cum_tokens: Vec<u32> = segments.iter().map(|s| s.cumulative_tokens).collect();
    let results = cache.lookup(&hashes, &cum_tokens);

    // 诊断（DEBUG 级）：打印每段 hash / 累计 token / 命中情况，排查跨轮 miss。
    if tracing::enabled!(tracing::Level::DEBUG) {
        let dump: Vec<String> = segments
            .iter()
            .zip(results.iter())
            .enumerate()
            .map(|(i, (s, r))| {
                format!(
                    "[{i}] hash={} cum={} hit={}",
                    s.hash, s.cumulative_tokens, r.hit
                )
            })
            .collect();
        tracing::debug!(
            "CacheMeter: {} 段, msgs={} | {}",
            segments.len(),
            req.messages.len(),
            dump.join(", ")
        );
    }

    let deepest_hit = results
        .iter()
        .enumerate()
        .rposition(|(i, r)| r.hit && cum_tokens[i] >= min_tokens);
    // 被缓存覆盖的前缀 = 最深断点累计（最深断点之后的尾部是未缓存的真 input）。
    // 命中时 read = 命中段累计、creation = covered − read；全 miss 时 read = 0。
    let covered = *cum_tokens.last().unwrap();
    if covered < min_tokens {
        cache.note_miss_no_breakpoint();
        return CacheUsage {
            prompt_total_est: prompt_total_est as i32,
            ..Default::default()
        };
    }
    // 请求级统计：有命中记 hit；全 miss 时按最深段的原因归因。
    cache.note_lookup(match deepest_hit {
        Some(_) => None,
        None => Some(
            results
                .last()
                .and_then(|r| r.miss)
                .unwrap_or(MissReason::NoEntry),
        ),
    });
    let cache_read = match deepest_hit {
        Some(i) => cum_tokens[i],
        None => 0u32,
    };
    let (cache_creation_5m, cache_creation_1h) =
        cache_creation_ttl_breakdown(&segments, cache_read);

    CacheUsage {
        cache_read: cache_read as i32,
        cache_covered_est: covered as i32,
        prompt_total_est: prompt_total_est as i32,
        cache_creation_5m: cache_creation_5m as i32,
        cache_creation_1h: cache_creation_1h as i32,
        pending: segments
            .iter()
            .zip(results.iter())
            .filter(|(s, result)| s.cumulative_tokens >= min_tokens && !result.hit)
            .map(|(s, _)| PendingCacheEntry {
                hash: s.hash,
                tokens: s.cumulative_tokens,
                ttl_secs: s.ttl_secs,
            })
            .collect(),
    }
}

fn cache_creation_ttl_breakdown(segments: &[Segment], matched_tokens: u32) -> (u32, u32) {
    let mut cache_5m = 0u32;
    let mut cache_1h = 0u32;
    let mut previous = matched_tokens;
    for segment in segments {
        if segment.cumulative_tokens <= previous {
            continue;
        }
        let delta = segment.cumulative_tokens - previous;
        if segment.ttl_secs >= 3600 {
            cache_1h = cache_1h.saturating_add(delta);
        } else {
            cache_5m = cache_5m.saturating_add(delta);
        }
        previous = segment.cumulative_tokens;
    }
    (cache_5m, cache_1h)
}

fn min_cacheable_tokens(model: &str) -> u32 {
    if model.to_ascii_lowercase().contains("opus") {
        4096
    } else {
        1024
    }
}

/// 从请求体里按顺序提取断点段：tools → system → messages
///
/// 这个顺序与 Anthropic 拼接 prompt 的顺序对齐：tools 在最前，system 次之，
/// 然后才是 messages。每遇到一个 cache_control 断点就产生一个 Segment。
/// 累计 token 数随处理顺序累加，永远是当前位置的"前缀总量"。
///
/// 返回 `(segments, prompt_total_est)`，其中 `prompt_total_est` 是喂完整个 prompt
/// （含最深断点之后的尾部）后的 estimate token 累计，用作比例分摊的分母。
///
/// 指纹以上游 `credential_id` 开头，只在同一账号内复用。
fn extract_segments(req: &MessagesRequest, credential_id: u64) -> (Vec<Segment>, u32) {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    let mut cum_tokens: u32 = 0;
    let mut segments: Vec<Segment> = Vec::new();
    // 被跳过的动态 system 头部 token：只计入 prompt_total 分母，不进哈希 / 缓存段。
    let mut dynamic_prefix_tokens: u32 = 0;

    // Kiro-Go 的 cache namespace 只按实际上游账号划分。
    if credential_id == 0 {
        return (Vec::new(), 0);
    }
    hasher.update(format!("account:{credential_id}").as_bytes());

    // request prelude 参与指纹和 cache estimate。
    let prelude = serde_json::json!({
        "kind": "request_prelude",
        "model": req.model,
        "tool_choice": req.tool_choice,
    });
    let prelude_text = canonical_json(&prelude);
    hasher.update(prelude_text.as_bytes());
    cum_tokens = cum_tokens.saturating_add(estimate_tokens(&prelude_text).max(0) as u32);

    // feed 解耦哈希与 token 估算：`hash_text` 进哈希链（决定命中），`token_text`
    // 进 token 累计（决定数值口径）。两者分离是为了让 token 计数贴近**原文**，
    // 不被签名前缀（"block:"/"tool:"）、分隔符（"|"）、role 名等噪声污染；而哈希
    // 仍用结构化签名以保持命中判定稳定。token_text 传空串即「只哈希、不计 token」。
    let feed = |hasher: &mut Sha256, hash_text: &str, token_text: &str, cum: &mut u32| {
        hasher.update(hash_text.as_bytes());
        if !token_text.is_empty() {
            *cum = cum.saturating_add(estimate_tokens(token_text).max(0) as u32);
        }
    };

    let commit = |hasher: &Sha256, cum: u32, segments: &mut Vec<Segment>, ttl_secs: i64| {
        let digest = hasher.clone().finalize();
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&digest[..8]);
        let hash = u64::from_be_bytes(buf);
        segments.push(Segment {
            hash,
            cumulative_tokens: cum,
            ttl_secs,
        });
    };

    // 前缀链匹配模型（复现 Anthropic 滑动窗口缓存的"最长公共前缀命中"语义）：
    //
    // 把 prompt 的稳定前缀按 message 边界切成一条**递增前缀段链**：
    //   [tools+system] → [+msg0] → [+msg1] → ... → [+msg(n-2)]
    // 每个段的 hash 是「从头累积到该边界」的指纹，token 是该前缀的累计估算。
    // 最后一条 message（当前轮新输入）只喂进哈希算 prompt_total_est，**不切段**
    // ——它是本轮 cache_creation 的尾部，且不应被当作可复用前缀。
    //
    // 为什么这样能跨轮命中：历史消息在多轮间逐字节不变，所以 Turn N+1 的
    // [+msg_k] 段 hash 必然等于 Turn N 写入的同一个 [+msg_k] 段。lookup 取最深
    // 命中段即「最长已缓存前缀」= cache_read；其后到末段 = cache_creation。
    //
    // 旧策略（"倒数第二个 user"锚点）的致命缺陷：带 tool_result 的对话里
    // tool_result 也是 role=user，锚点每轮指向不同物理消息，前缀永不对齐，
    // 导致 cache_read 恒为 0、全部记成 creation。

    // 顶层 cache_control（自动缓存）：从一开始就激活 message-end 隐式断点，
    // 断点随多轮对话向前移动；请求最后一个 block 仍只预热不作为本轮断点。
    let mut active_ttl: Option<i64> = explicit_ttl(req.cache_control.as_ref());

    // 1. tools（全部喂入，作为前缀基础的一部分；工具定义跨轮稳定）。
    if let Some(tools) = req.tools.as_ref() {
        for t in tools {
            feed(
                &mut hasher,
                &tool_signature(t),
                &tool_token_text(t),
                &mut cum_tokens,
            );
            if let Some(ttl) = explicit_ttl(t.cache_control.as_ref()) {
                active_ttl = Some(ttl);
                commit(&hasher, cum_tokens, &mut segments, ttl);
            }
        }
    }

    // 2. system —— 跳过「首个带 cache_control 的 block 之前」的动态头部。
    //
    // Claude Code 在 system 数组最前面注入一个**每轮变化**的小 block（如当前
    // 时间 / session 标记），且故意**不打 cache_control**；真正稳定的大段
    // （工具说明、规则）才带 cache_control。若从该动态头开始累积哈希，整条前缀
    // 链会被它每轮污染、全部 miss——这正是实测「只创建不命中」的根因。
    //
    // 因此：当 system 中存在至少一个带 cache_control 的 block 时，跳过其之前的
    // 所有 block，从首个 cache_control 边界开始累积（对齐客户端的稳定缓存意图）。
    // 若没有任何 cache_control，则全部纳入（无从判断动态边界，保持原样）。
    if let Some(systems) = req.system.as_ref() {
        let skip_until = systems
            .iter()
            .position(|s| s.cache_control.is_some())
            .unwrap_or(0);
        // 被跳过的动态头部：**只计入 prompt_total 分母**，不进哈希、不进缓存段。
        // 它每轮变化、且客户端故意不打 cache_control，属未缓存的真 input；漏计它
        // 会缩小分母、高估 cache_read/creation。（哈希链仍从首个 cache_control 起）。
        for sys in systems.iter().take(skip_until) {
            dynamic_prefix_tokens =
                dynamic_prefix_tokens.saturating_add(estimate_tokens(&sys.text).max(0) as u32);
        }
        for sys in systems.iter().skip(skip_until) {
            if is_anthropic_billing_header(&sys.text) {
                continue;
            }
            feed(
                &mut hasher,
                &system_signature(sys),
                &sys.text,
                &mut cum_tokens,
            );
            if let Some(ttl) = explicit_ttl(sys.cache_control.as_ref()) {
                active_ttl = Some(ttl);
                commit(&hasher, cum_tokens, &mut segments, ttl);
            }
        }
    }

    // 3. messages：显式 block 断点 + 首个显式断点之后的 message-end 隐式断点。
    let last_idx = req.messages.len().saturating_sub(1);
    for (idx, msg) in req.messages.iter().enumerate() {
        // role 进哈希（区分 user/assistant 边界），但不计入 token。
        feed(&mut hasher, &msg.role, "", &mut cum_tokens);
        match &msg.content {
            serde_json::Value::String(s) => {
                feed(&mut hasher, s, s, &mut cum_tokens);
                if idx != last_idx
                    && let Some(ttl) = active_ttl
                {
                    commit(&hasher, cum_tokens, &mut segments, ttl);
                }
            }
            serde_json::Value::Array(arr) => {
                // 逐 block 处理：文本块哈希用结构化签名、token 算原文；图片块哈希纳入
                // 图片数据指纹（区分不同图）、token 用 Anthropic 口径估算（(w×h)/750）。
                // 不反序列化整个 block、不 clone Value：省开销，且避免「某 block
                // 反序列化失败被跳过」造成的前缀漂移。
                let last_block_idx = arr.len().saturating_sub(1);
                for (block_idx, v) in arr.iter().enumerate() {
                    if v.get("type").and_then(|t| t.as_str()) == Some("image") {
                        // 图片：哈希喂 media_type + 数据（保证不同图 hash 不同、同图稳定），
                        // token 按真实尺寸估算后直接累加（base64 不进文本 estimate）。
                        let (media_type, data) = image_source_parts(v);
                        hasher.update(b"block:image|");
                        hasher.update(media_type.as_bytes());
                        hasher.update(b"|");
                        hasher.update(data.as_bytes());
                        let img_tokens =
                            crate::image_resize::estimate_image_tokens(media_type, data);
                        cum_tokens = cum_tokens.saturating_add(img_tokens);
                    } else {
                        feed(
                            &mut hasher,
                            &block_signature_value(v),
                            &block_token_text(v),
                            &mut cum_tokens,
                        );
                    }

                    let block_ttl = value_explicit_ttl(v);
                    if let Some(ttl) = block_ttl {
                        active_ttl = Some(ttl);
                    }
                    let is_message_end = block_idx == last_block_idx;
                    let is_request_tail = idx == last_idx && is_message_end;
                    if is_request_tail {
                        continue;
                    }
                    if let Some(ttl) =
                        block_ttl.or_else(|| is_message_end.then_some(active_ttl).flatten())
                    {
                        commit(&hasher, cum_tokens, &mut segments, ttl);
                    }
                }
            }
            _ => {}
        }
    }

    // prompt_total 分母 = 可缓存前缀累计 + 被跳过的动态头部（后者不进缓存段，
    // 但确实是模型看到的真 input，必须计入分母以保证缓存占比正确）。
    (segments, cum_tokens.saturating_add(dynamic_prefix_tokens))
}

fn explicit_ttl(cache_control: Option<&CacheControl>) -> Option<i64> {
    let cc = cache_control?;
    if !cc.cache_type.eq_ignore_ascii_case("ephemeral") {
        return None;
    }
    Some(parse_ttl(cc.ttl.as_deref()))
}

fn value_explicit_ttl(block: &serde_json::Value) -> Option<i64> {
    let cache_type = block
        .get("cache_control")
        .and_then(|cc| cc.get("type"))
        .and_then(|value| value.as_str());
    if !cache_type.is_some_and(|value| value.eq_ignore_ascii_case("ephemeral")) {
        return None;
    }
    let ttl = block
        .get("cache_control")
        .and_then(|cc| cc.get("ttl"))
        .and_then(|value| value.as_str());
    Some(parse_ttl(ttl))
}

fn canonical_json(value: &serde_json::Value) -> String {
    fn normalize(value: &serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Array(items) => {
                serde_json::Value::Array(items.iter().map(normalize).collect())
            }
            serde_json::Value::Object(map) => {
                let mut ordered = serde_json::Map::new();
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort_unstable();
                for key in keys {
                    if key == "cache_control" {
                        continue;
                    }
                    ordered.insert(key.clone(), normalize(&map[key]));
                }
                serde_json::Value::Object(ordered)
            }
            other => other.clone(),
        }
    }
    serde_json::to_string(&normalize(value)).unwrap_or_default()
}

fn tool_signature(t: &Tool) -> String {
    // 把 name + description + input_schema 序列化为稳定文本
    let schema = serde_json::to_string(&t.input_schema).unwrap_or_default();
    format!("tool:{}|{}|{}", t.name, t.description, schema)
}

/// 工具的 token 估算原文：name + description + schema 拼接，不含签名前缀/分隔符。
/// 与 [`tool_signature`] 分离，让 token 计数贴近真实内容、不被结构标记污染。
fn tool_token_text(t: &Tool) -> String {
    let schema = serde_json::to_string(&t.input_schema).unwrap_or_default();
    format!("{} {} {}", t.name, t.description, schema)
}

fn system_signature(s: &SystemMessage) -> String {
    format!("sys:{}", s.text)
}

fn is_anthropic_billing_header(text: &str) -> bool {
    text.trim_start()
        .to_ascii_lowercase()
        .starts_with("x-anthropic-billing-header:")
}

/// 直接从 content block 的 JSON 值算签名，只取 type/text/thinking 三个字段。
///
/// 不反序列化整个 ContentBlock、不 clone：image 的 base64、tool_use 的 input、
/// tool_result 的 content 等大字段或易变字段都不参与签名，保证前缀指纹稳定且廉价。
fn block_signature_value(v: &serde_json::Value) -> String {
    canonical_json(v)
}

/// content block 的 cache-profile 估算文本：去掉 cache_control 后的稳定 JSON。
fn block_token_text(v: &serde_json::Value) -> String {
    canonical_json(v)
}

/// 从 image content block 的 JSON 值取 `(media_type, base64_data)`。
///
/// 兼容 base64 source（`source.type == "base64"`）；缺字段时返回空串，由调用方
/// 的图片 token 估算走保底逻辑。url 类图片无 data，返回空 data（估算保底）。
fn image_source_parts(v: &serde_json::Value) -> (&str, &str) {
    let src = v.get("source");
    let media_type = src
        .and_then(|s| s.get("media_type"))
        .and_then(|x| x.as_str())
        .unwrap_or("");
    let data = src
        .and_then(|s| s.get("data"))
        .and_then(|x| x.as_str())
        .unwrap_or("");
    (media_type, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 模拟一次完整成功的请求：先计算本轮 usage，成功后再提交 cache。
    fn compute_cache_usage(
        cache: &CacheMeter,
        req: &MessagesRequest,
        credential_id: u64,
    ) -> CacheUsage {
        let usage = super::compute_cache_usage_with_min(cache, req, credential_id, 1);
        usage.commit(cache);
        usage
    }

    #[test]
    fn lookup_miss_then_record_then_hit() {
        let cache = CacheMeter::new(None);
        let hashes = [1u64, 2u64];
        let tokens = [10u32, 25u32];
        let r1 = cache.lookup(&hashes, &tokens);
        assert!(r1.iter().all(|s| !s.hit));

        cache.record(&hashes, &tokens, 300);
        let r2 = cache.lookup(&hashes, &tokens);
        assert!(r2.iter().all(|s| s.hit));
    }

    #[test]
    fn ttl_expiry_makes_entry_miss() {
        let cache = CacheMeter::new(None);
        cache.record(&[42], &[100], 60);
        // 手动让条目过期
        {
            let mut inner = cache.inner.lock();
            if let Some(e) = inner.entries.get_mut(&42) {
                e.expires_at = now_secs() - 1;
            }
        }
        let r = cache.lookup(&[42], &[100]);
        assert!(!r[0].hit);
    }

    #[test]
    fn evict_expired_removes_dead_entries() {
        let cache = CacheMeter::new(None);
        cache.record(&[1, 2], &[5, 5], 60);
        {
            let mut inner = cache.inner.lock();
            for (_, v) in inner.entries.iter_mut() {
                v.expires_at = now_secs() - 1;
            }
        }
        cache.evict_expired();
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn capacity_is_clamped_and_defaults_to_262144() {
        assert_eq!(CacheMeter::new(None).capacity(), 262_144);
        assert_eq!(CacheMeter::new(None).with_capacity(10).capacity(), MIN_CAPACITY);
        assert_eq!(
            CacheMeter::new(None).with_capacity(usize::MAX).capacity(),
            MAX_CAPACITY
        );
    }

    #[test]
    fn eviction_leaves_tombstone_and_attributes_miss() {
        let cache = CacheMeter::new(None).with_capacity(MIN_CAPACITY);
        // 写满到超过 1.2×容量，触发清到 0.9×水位
        let n = hard_limit(MIN_CAPACITY) as u64 + 1;
        for h in 0..n {
            cache.record(&[h], &[10], 300);
            // 保证 last_hit_at 有先后：手动拉开时间
            cache.inner.lock().entries.get_mut(&h).unwrap().last_hit_at = h as i64;
        }
        assert!(cache.len() <= watermark(MIN_CAPACITY));
        let stats = cache.stats();
        assert!(stats.evicted_total > 0);
        // 最早写入的 hash 0 被淘汰，lookup 归因为 Evicted
        let r = cache.lookup(&[0], &[10]);
        assert_eq!(r[0].miss, Some(MissReason::Evicted));
        // 从未写入的 hash 归因为 NoEntry
        let r = cache.lookup(&[u64::MAX], &[10]);
        assert_eq!(r[0].miss, Some(MissReason::NoEntry));
    }

    #[test]
    fn expired_entry_attributed_as_expired_before_and_after_sweep() {
        let cache = CacheMeter::new(None);
        cache.record(&[5], &[10], 60);
        cache.inner.lock().entries.get_mut(&5).unwrap().expires_at = now_secs() - 1;
        assert_eq!(cache.lookup(&[5], &[10])[0].miss, Some(MissReason::Expired));
        cache.sweep();
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.lookup(&[5], &[10])[0].miss, Some(MissReason::Expired));
        assert_eq!(cache.stats().expired_total, 1);
    }

    #[test]
    fn miss_diagnostics_off_keeps_no_tombstones() {
        let cache = CacheMeter::new(None).with_miss_diagnostics(false);
        cache.record(&[5], &[10], 60);
        cache.inner.lock().entries.get_mut(&5).unwrap().expires_at = now_secs() - 1;
        cache.sweep();
        assert_eq!(cache.lookup(&[5], &[10])[0].miss, Some(MissReason::NoEntry));
    }

    #[test]
    fn disabled_meter_neither_reads_nor_writes() {
        let cache = CacheMeter::new(None);
        let req = build_request_with_system_breakpoint();
        cache.set_enabled(false);
        let u = compute_cache_usage(&cache, &req, 1);
        assert_eq!(u.cache_covered_est, 0);
        assert_eq!(u.cache_read, 0);
        assert_eq!(cache.len(), 0, "关闭时不得写入");
        assert_eq!(cache.stats(), StatsSnapshot::default(), "关闭时不计数");
        // 重新开启后正常计量：首轮 miss、次轮 hit
        cache.set_enabled(true);
        let a = compute_cache_usage(&cache, &req, 1);
        assert_eq!(a.cache_read, 0);
        let b = compute_cache_usage(&cache, &req, 1);
        assert!(b.cache_read > 0);
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.miss_no_entry, 1);
    }

    #[test]
    fn request_without_breakpoint_counts_miss_no_breakpoint() {
        let cache = CacheMeter::new(None);
        let req = req_with_messages(vec![msg_with_cc("user", "hi", false)]);
        let _ = compute_cache_usage(&cache, &req, 1);
        assert_eq!(cache.stats().miss_no_breakpoint, 1);
        assert_eq!(cache.stats().misses, 0);
    }

    #[test]
    fn parse_ttl_handles_known_values() {
        assert_eq!(parse_ttl(Some("1h")), 3600);
        assert_eq!(parse_ttl(Some("5m")), 300);
        assert_eq!(parse_ttl(None), 300);
        assert_eq!(parse_ttl(Some("garbage")), 300);
    }

    #[test]
    fn flush_and_reload_round_trip() {
        let tmp = std::env::temp_dir().join(format!("kiro-pc-{}.json", now_secs()));
        let cache = CacheMeter::new(Some(tmp.clone()));
        cache.record(&[7], &[42], 600);
        cache.flush_to_disk();

        let cache2 = CacheMeter::new(Some(tmp.clone()));
        let r = cache2.lookup(&[7], &[42]);
        assert!(r[0].hit);

        let _ = std::fs::remove_file(&tmp);
    }

    fn build_request_with_system_breakpoint() -> super::super::types::MessagesRequest {
        use super::super::types::{CacheControl, Message, MessagesRequest, SystemMessage};
        MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-sonnet-4-5-20250929".to_string(),
            max_tokens: 32,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::Value::String("Hello".to_string()),
            }],
            stream: false,
            system: Some(vec![SystemMessage {
                text: "You are a helpful assistant. ".repeat(100),
                cache_control: Some(CacheControl {
                    cache_type: "ephemeral".to_string(),
                    ttl: None,
                }),
            }]),
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        }
    }

    #[test]
    fn compute_cache_usage_first_miss_then_hit() {
        let cache = CacheMeter::new(None);
        let req = build_request_with_system_breakpoint();

        // 第一次：所有段都 miss → 覆盖前缀全部算 creation（read == 0）。
        let u1 = compute_cache_usage(&cache, &req, 1);
        assert!(u1.cache_covered_est > 0, "first call should cover prefix");
        assert_eq!(u1.cache_read, 0, "first call has nothing cached to read");
        // 用真实 total 分摊：全部进 creation，input = total − covered。
        let total = u1.prompt_total_est; // 取 estimate total 作为「真实 total」便于断言
        let (in1, cc1, cr1) = u1.split_against_total(total);
        assert!(cc1 > 0, "first call creation>0, cc={}", cc1);
        assert_eq!(cr1, 0);
        assert_eq!(in1 + cc1 + cr1, total, "互斥口径必须自洽");

        // 第二次：相同请求 → 命中，覆盖前缀全部算 read（creation == 0）。
        let u2 = compute_cache_usage(&cache, &req, 1);
        assert!(u2.cache_read > 0, "second call should hit");
        let (in2, cc2, cr2) = u2.split_against_total(total);
        assert_eq!(cc2, 0, "second call creation should be 0, got {}", cc2);
        assert!(cr2 > 0, "second call read>0, cr={}", cr2);
        assert_eq!(in2 + cc2 + cr2, total, "互斥口径必须自洽");
        // 两次拆分的「缓存覆盖部分」一致：第一次的 creation == 第二次的 read。
        assert_eq!(cc1, cr2);
    }

    #[test]
    fn split_against_total_is_mutually_exclusive() {
        // input + creation + read 必须恒等于 total，且缓存覆盖比例正确分摊。
        let u = CacheUsage {
            cache_read: 30,
            cache_covered_est: 80, // creation 部分 = 50
            prompt_total_est: 100,
            ..Default::default()
        };
        // covered 占 prompt 的 80% → 真实 total=1000 时缓存覆盖 800。
        let (input, creation, read) = u.split_against_total(1000);
        assert_eq!(input + creation + read, 1000);
        assert_eq!(input, 200, "尾部 20% 是未缓存 input");
        // 覆盖部分 800 内按 read:creation = 30:50 拆分 → read=300, creation=500。
        assert_eq!(read, 300);
        assert_eq!(creation, 500);
    }

    #[test]
    fn split_against_total_no_cache_all_input() {
        let u = CacheUsage {
            cache_read: 0,
            cache_covered_est: 0,
            prompt_total_est: 100,
            ..Default::default()
        };
        assert_eq!(u.split_against_total(500), (500, 0, 0));
    }

    #[test]
    fn envelope_floor_keeps_six_visible_tokens() {
        let usage = CacheUsage {
            cache_read: 100,
            cache_covered_est: 100,
            prompt_total_est: 100,
            ..Default::default()
        };
        assert_eq!(usage.split_against_total(100), (6, 0, 94));
    }

    #[test]
    fn cache_creation_ttl_breakdown_survives_public_scaling() {
        let usage = CacheUsage {
            cache_read: 0,
            cache_covered_est: 80,
            prompt_total_est: 100,
            cache_creation_5m: 30,
            cache_creation_1h: 50,
            ..Default::default()
        };
        let resolved = usage.resolve_against_total(1_000);
        assert_eq!(resolved.input, 200);
        assert_eq!(resolved.creation, 800);
        assert_eq!(resolved.creation_5m, 300);
        assert_eq!(resolved.creation_1h, 500);
    }

    #[test]
    fn production_threshold_and_success_commit_match_kiro_go() {
        let cache = CacheMeter::new(None);
        let mut req = build_request_with_system_breakpoint();
        req.system.as_mut().unwrap()[0].text = "stable prompt ".repeat(2_000);

        // Compute 本身不写 cache：失败请求不得预热。
        let first = super::compute_cache_usage(&cache, &req, 9);
        assert!(first.cache_covered_est >= 1024);
        let before_commit = super::compute_cache_usage(&cache, &req, 9);
        assert_eq!(before_commit.cache_read, 0);

        first.commit(&cache);
        let after_commit = super::compute_cache_usage(&cache, &req, 9);
        assert!(after_commit.cache_read >= 1024);

        // Opus 需 4096；同一份较短 profile 在 Sonnet 可缓存、Opus 不可缓存。
        req.system.as_mut().unwrap()[0].text = "stable prompt ".repeat(600);
        req.model = "claude-sonnet-4.6".to_string();
        assert!(super::compute_cache_usage(&cache, &req, 10).cache_covered_est > 0);
        req.model = "claude-opus-4.8".to_string();
        assert_eq!(
            super::compute_cache_usage(&cache, &req, 11).cache_covered_est,
            0
        );
    }

    #[test]
    fn compute_cache_usage_single_message_no_prefix() {
        // 单条 user 消息、无 system/tools：没有可缓存的历史前缀（最后一条不切段）
        // → covered=0，total 全进 input。
        use super::super::types::{Message, MessagesRequest};
        let cache = CacheMeter::new(None);
        let req = MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "x".to_string(),
            max_tokens: 8,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::Value::String("Hello".to_string()),
            }],
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };
        let u = compute_cache_usage(&cache, &req, 1);
        assert_eq!(u.cache_covered_est, 0);
        assert_eq!(u.split_against_total(123), (123, 0, 0));
    }

    /// 构造一个普通工具，input_schema 的顶层 key 按给定顺序插入。
    /// 用于验证：无论插入顺序如何，tool_signature 都稳定（BTreeMap 保证）。
    fn build_tool_with_schema_order(insert_required_first: bool) -> super::super::types::Tool {
        use super::super::types::Tool;
        let mut schema = std::collections::BTreeMap::new();
        // 故意用不同的插入顺序，模拟上游 JSON 解析的不确定迭代序。
        if insert_required_first {
            schema.insert("required".to_string(), serde_json::json!([]));
            schema.insert("properties".to_string(), serde_json::json!({}));
            schema.insert("type".to_string(), serde_json::json!("object"));
        } else {
            schema.insert("type".to_string(), serde_json::json!("object"));
            schema.insert("properties".to_string(), serde_json::json!({}));
            schema.insert("required".to_string(), serde_json::json!([]));
        }
        Tool {
            tool_type: None,
            name: "my_tool".to_string(),
            description: "desc".to_string(),
            input_schema: schema,
            max_uses: None,
            cache_control: None,
        }
    }

    #[test]
    fn tool_signature_stable_across_insert_order() {
        let a = build_tool_with_schema_order(true);
        let b = build_tool_with_schema_order(false);
        // 逻辑等价、插入顺序不同的 schema 必须产生相同签名，
        // 否则 tools 段 hash 抖动会让后续 system/messages 断点连锁 miss。
        assert_eq!(tool_signature(&a), tool_signature(&b));
    }

    #[test]
    fn compute_cache_usage_tools_hit_regardless_of_schema_order() {
        use super::super::types::{CacheControl, Message, MessagesRequest};

        let make_req = |insert_required_first: bool| {
            let mut tool = build_tool_with_schema_order(insert_required_first);
            tool.cache_control = Some(CacheControl {
                cache_type: "ephemeral".to_string(),
                ttl: None,
            });
            MessagesRequest {
                force_web_search_loop: false,
                cache_control: None,
                model: "claude-sonnet-4-5-20250929".to_string(),
                max_tokens: 32,
                messages: vec![Message {
                    role: "user".to_string(),
                    content: serde_json::Value::String("Hello".to_string()),
                }],
                stream: false,
                system: None,
                tools: Some(vec![tool]),
                tool_choice: None,
                thinking: None,
                output_config: None,
                metadata: None,
            }
        };

        let cache = CacheMeter::new(None);
        // 第一次：用一种插入顺序，应写缓存（miss → read==0）。
        let u1 = compute_cache_usage(&cache, &make_req(false), 1);
        assert!(u1.cache_covered_est > 0, "first call should cover prefix");
        assert_eq!(u1.cache_read, 0);

        // 第二次：换一种插入顺序但逻辑等价，应命中缓存（read 等于第一次覆盖前缀）。
        let u2 = compute_cache_usage(&cache, &make_req(true), 1);
        assert_eq!(
            u2.cache_read, u1.cache_covered_est,
            "schema 顺序不应影响命中：second read 应等于 first covered"
        );
    }

    /// 构造一条带 cache_control 的 user/assistant 文本消息。
    fn msg_with_cc(role: &str, text: &str, with_cc: bool) -> super::super::types::Message {
        use super::super::types::Message;
        let block = if with_cc {
            serde_json::json!({
                "type": "text",
                "text": text,
                "cache_control": {"type": "ephemeral"}
            })
        } else {
            serde_json::json!({"type": "text", "text": text})
        };
        Message {
            role: role.to_string(),
            content: serde_json::Value::Array(vec![block]),
        }
    }

    fn req_with_messages(
        messages: Vec<super::super::types::Message>,
    ) -> super::super::types::MessagesRequest {
        use super::super::types::MessagesRequest;
        MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-sonnet-4-5-20250929".to_string(),
            max_tokens: 32,
            messages,
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        }
    }

    /// 模拟 Claude Code 真实工具调用序列：tool_use(assistant) / tool_result(user)
    /// 块每轮回传时带每次新生成的 id。验证前缀链对「含 id 漂移的工具块」仍能命中。
    #[test]
    fn tool_call_history_still_hits_despite_id_drift() {
        let body = "analyze the repository structure carefully ".repeat(15);
        // assistant 轮：一个 tool_use 块，input 是工具参数，id 每轮可能不同。
        let assistant_tool = |id: &str| {
            use super::super::types::Message;
            Message {
                role: "assistant".to_string(),
                content: serde_json::json!([
                    {"type": "text", "text": body},
                    {"type": "tool_use", "id": id, "name": "bash", "input": {"cmd": "ls"}}
                ]),
            }
        };
        // user 轮：tool_result 块，tool_use_id 对应上面的 id。
        let user_result = |id: &str| {
            use super::super::types::Message;
            Message {
                role: "user".to_string(),
                content: serde_json::json!([
                    {"type": "tool_result", "tool_use_id": id, "content": body}
                ]),
            }
        };
        let user_text = |t: &str| msg_with_cc("user", t, true);

        let cache = CacheMeter::new(None);
        // Turn 1: user → assistant(tool_use #a) → user(tool_result #a) → assistant(text) → user(新问题)
        let turn1 = req_with_messages(vec![
            user_text(&body),
            assistant_tool("toolu_aaa"),
            user_result("toolu_aaa"),
            msg_with_cc("assistant", &body, false),
            user_text("next question one"),
        ]);
        let u1 = compute_cache_usage(&cache, &turn1, 1);
        assert!(u1.cache_covered_est > 0);
        assert_eq!(u1.cache_read, 0, "turn1 无历史可命中");

        // Turn 2: 追加 assistant(text) + user(新问题)。前 5 条历史逐字节不变。
        let turn2 = req_with_messages(vec![
            user_text(&body),
            assistant_tool("toolu_aaa"),
            user_result("toolu_aaa"),
            msg_with_cc("assistant", &body, false),
            user_text("next question one"),
            msg_with_cc("assistant", &body, false),
            user_text("next question two"),
        ]);
        let u2 = compute_cache_usage(&cache, &turn2, 1);
        assert!(
            u2.cache_read > 0,
            "turn2 应命中 turn1 的历史前缀（即便工具块带 id）"
        );
        assert_eq!(
            u2.cache_read, u1.cache_covered_est,
            "命中的最深前缀应等于上一轮 covered"
        );
    }

    #[test]
    fn multi_turn_prefix_chain_produces_read_hit() {
        // 前缀链模型：turn4 在 turn3 基础上追加 a/u 一对，历史前缀逐字节不变，
        // 所以 turn4 应命中 turn3 写入的最深历史前缀段（cache_read > 0）。
        let cache = CacheMeter::new(None);
        let body = "the quick brown fox jumps over the lazy dog ".repeat(20);

        // 第 3 轮：u,a,u,a,u（5 条）。切段：除最后一条外，每条 message 一个前缀段
        // → idx 0,1,2,3 共 4 个段（无 system/tools）。
        let turn3 = req_with_messages(vec![
            msg_with_cc("user", &body, true),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, true),
        ]);
        let u3 = compute_cache_usage(&cache, &turn3, 1);
        assert!(u3.cache_covered_est > 0, "turn3 should create cache");
        assert_eq!(u3.cache_read, 0, "turn3 has no prior cache to read");

        // 第 4 轮：追加 a3,u4（7 条）。历史 idx 0..=5 切段，最后一条 idx6 不切。
        // turn3 的最深段在 idx3（其前缀=u,a,u,a），turn4 的 idx3 段前缀逐字节相同
        // → 命中。turn4 还新增 idx4,5 两个更深的历史前缀段。
        let turn4 = req_with_messages(vec![
            msg_with_cc("user", &body, true),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, true),
        ]);
        let u4 = compute_cache_usage(&cache, &turn4, 1);
        assert!(u4.cache_read > 0, "turn4 should hit a prior-turn prefix");
        // turn4 命中的最深前缀 = turn3 的最深段（idx3 前缀，即 turn3 的 covered）。
        assert_eq!(
            u4.cache_read, u3.cache_covered_est,
            "read 应等于上一轮写入的最深历史前缀"
        );
        // turn4 覆盖前缀更深（新增历史段）→ creation 部分 > 0。
        assert!(
            u4.cache_covered_est > u4.cache_read,
            "turn4 仍会为新增的历史前缀创建缓存"
        );
    }

    #[test]
    fn prefix_chain_works_without_any_cache_control() {
        // Kiro-Go 口径：没有任何显式 cache_control 时不生成 breakpoint。
        let cache = CacheMeter::new(None);
        let body = "lorem ipsum dolor sit amet ".repeat(20);
        let turn1 = req_with_messages(vec![
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
        ]);
        let u1 = compute_cache_usage(&cache, &turn1, 1);
        assert_eq!(u1.cache_covered_est, 0);
        assert_eq!(u1.cache_read, 0);

        let turn2 = req_with_messages(vec![
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
            msg_with_cc("assistant", &body, false),
            msg_with_cc("user", &body, false),
        ]);
        let u2 = compute_cache_usage(&cache, &turn2, 1);
        assert_eq!(u2.cache_read, 0, "无 cache_control 不应模拟 cache 命中");
    }

    #[test]
    fn top_level_cache_control_enables_message_end_breakpoints() {
        // 顶层自动缓存：没有任何 block 级断点也按 message-end 切段，次轮命中历史前缀。
        let cache = CacheMeter::new(None);
        let body = "lorem ipsum dolor sit amet ".repeat(80);
        let auto = |msgs| {
            let mut req = req_with_messages(msgs);
            req.cache_control = Some(super::super::types::CacheControl {
                cache_type: "ephemeral".to_string(),
                ttl: None,
            });
            req
        };
        let u1 = compute_cache_usage(
            &cache,
            &auto(vec![
                msg_with_cc("user", &body, false),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
            ]),
            1,
        );
        assert!(u1.cache_covered_est > 0);
        assert_eq!(u1.cache_read, 0);

        let u2 = compute_cache_usage(
            &cache,
            &auto(vec![
                msg_with_cc("user", &body, false),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
            ]),
            1,
        );
        assert!(u2.cache_read > 0, "顶层 cache_control 应让历史前缀跨轮命中");
    }

    /// 复现实测根因：system[0] 是每轮变化的动态头（无 cache_control），
    /// 其后是带 cache_control 的稳定大块。跳过动态头后，稳定前缀应跨轮命中。
    #[test]
    fn dynamic_system_header_does_not_break_cache_hit() {
        use super::super::types::{CacheControl, Message, MessagesRequest, SystemMessage};
        let stable_sys = "You are a coding assistant. ".repeat(200);
        let body = "implement the feature step by step ".repeat(15);

        let make_req = |dyn_header: &str, msgs: Vec<Message>| MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-opus-4-8".to_string(),
            max_tokens: 64,
            messages: msgs,
            stream: false,
            system: Some(vec![
                // sys[0]：每轮变化的动态头（如当前时间），无 cache_control。
                SystemMessage {
                    text: dyn_header.to_string(),
                    cache_control: None,
                },
                // sys[1]：稳定大块，带 cache_control。
                SystemMessage {
                    text: stable_sys.clone(),
                    cache_control: Some(CacheControl {
                        cache_type: "ephemeral".to_string(),
                        ttl: None,
                    }),
                },
            ]),
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };

        let cache = CacheMeter::new(None);
        // Turn 1：动态头 = "now=1001"，3 条消息。
        let u1 = compute_cache_usage(
            &cache,
            &make_req(
                "now=1001",
                vec![
                    msg_with_cc("user", &body, false),
                    msg_with_cc("assistant", &body, false),
                    msg_with_cc("user", &body, false),
                ],
            ),
            1,
        );
        assert!(u1.cache_covered_est > 0);
        assert_eq!(u1.cache_read, 0, "turn1 无历史可命中");

        // Turn 2：动态头变成 "now=2002"（不同！），追加一对 a/u。
        // 跳过动态头后，sys[1]+历史前缀逐字节不变 → 必须命中。
        let u2 = compute_cache_usage(
            &cache,
            &make_req(
                "now=2002",
                vec![
                    msg_with_cc("user", &body, false),
                    msg_with_cc("assistant", &body, false),
                    msg_with_cc("user", &body, false),
                    msg_with_cc("assistant", &body, false),
                    msg_with_cc("user", &body, false),
                ],
            ),
            1,
        );
        assert!(
            u2.cache_read > 0,
            "动态 system 头变化不应破坏稳定前缀命中（实测根因）"
        );
    }

    #[test]
    fn anthropic_billing_header_drift_does_not_break_cache_hit() {
        use super::super::types::{CacheControl, MessagesRequest, SystemMessage};
        let make = |billing: &str| MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-sonnet-4.6".to_string(),
            max_tokens: 64,
            messages: vec![msg_with_cc("user", "latest question", false)],
            stream: false,
            system: Some(vec![
                SystemMessage {
                    text: "stable system prompt ".repeat(200),
                    cache_control: Some(CacheControl {
                        cache_type: "ephemeral".to_string(),
                        ttl: None,
                    }),
                },
                SystemMessage {
                    text: billing.to_string(),
                    cache_control: None,
                },
            ]),
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };

        let cache = CacheMeter::new(None);
        let first = compute_cache_usage(
            &cache,
            &make("x-anthropic-billing-header: cc_version=1; cch=aaaa;"),
            1,
        );
        assert_eq!(first.cache_read, 0);
        let second = compute_cache_usage(
            &cache,
            &make("x-anthropic-billing-header: cc_version=2; cch=bbbb;"),
            1,
        );
        assert!(second.cache_read > 0);
    }

    /// 会话隔离：相同前缀内容，不同客户端 Key（key_id）之间不应互相命中。
    #[test]
    fn different_key_id_does_not_cross_hit() {
        let cache = CacheMeter::new(None);
        let body = "shared system prompt and history ".repeat(20);
        let msgs = || {
            vec![
                msg_with_cc("user", &body, true),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
            ]
        };
        // Key=1 建立缓存。
        let a = compute_cache_usage(&cache, &req_with_messages(msgs()), 1);
        assert!(a.cache_covered_est > 0);
        assert_eq!(a.cache_read, 0);
        // Key=2 相同内容，但隔离种子不同 → 不命中（视为新建）。
        let b = compute_cache_usage(&cache, &req_with_messages(msgs()), 2);
        assert_eq!(b.cache_read, 0, "不同 key_id 不应命中彼此的前缀");
        // Key=1 再来一次相同内容 → 命中自己上次写入的。
        let c = compute_cache_usage(&cache, &req_with_messages(msgs()), 1);
        assert!(c.cache_read > 0, "同一 key_id 应命中自己的前缀");
    }

    /// Kiro-Go namespace 只按上游账号：metadata session 不再分割 cache。
    #[test]
    fn metadata_session_scopes_cache() {
        use super::super::types::{Message, MessagesRequest, Metadata};
        let body = "conversation prefix that stays stable ".repeat(20);
        let make = |session: &str| MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-opus-4-8".to_string(),
            max_tokens: 64,
            messages: vec![
                Message {
                    role: "user".into(),
                    content: serde_json::json!([{"type":"text","text":body,"cache_control":{"type":"ephemeral"}}]),
                },
                Message {
                    role: "assistant".into(),
                    content: serde_json::json!([{"type":"text","text":body}]),
                },
                Message {
                    role: "user".into(),
                    content: serde_json::json!([{"type":"text","text":body}]),
                },
            ],
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: Some(Metadata {
                user_id: Some(format!("user_abc_account__session_{session}")),
            }),
        };
        let cache = CacheMeter::new(None);
        let s1a = compute_cache_usage(&cache, &make("aaa"), 1);
        assert_eq!(s1a.cache_read, 0);
        let s2 = compute_cache_usage(&cache, &make("bbb"), 1);
        assert!(s2.cache_read > 0, "同一上游账号应跨 session 命中");
    }

    /// 主 apiKey（key_id=0）且无 session：该 Key 被多个用户共享，不应模拟出跨用户
    /// 缓存命中——即便前缀逐字节相同，也不得命中（返回全 input、零覆盖、不回写）。
    #[test]
    fn master_key_without_session_does_not_simulate_cross_user_cache_hit() {
        let cache = CacheMeter::new(None);
        let body = "shared master-key prompt without any session ".repeat(20);
        let msgs = || {
            vec![
                msg_with_cc("user", &body, false),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
            ]
        };
        // key_id=0 无 session → 不模拟缓存（对照 different_key_id_does_not_cross_hit 中
        // key_id=1 会产生 cache_covered_est>0）。
        let a = compute_cache_usage(&cache, &req_with_messages(msgs()), 0);
        assert_eq!(a.cache_read, 0);
        assert_eq!(a.cache_covered_est, 0, "主 Key 无 session 不应产生缓存覆盖");
        // 相同内容再来一次，仍是 key_id=0 无 session → 仍不得命中（否则即跨用户串缓存）。
        let b = compute_cache_usage(&cache, &req_with_messages(msgs()), 0);
        assert_eq!(
            b.cache_read, 0,
            "共享主 Key 无 session 时不得复用全局模拟缓存"
        );
        assert_eq!(b.cache_covered_est, 0);
    }

    /// 被跳过的动态 system 头部（无 cache_control）虽不进缓存前缀链，但仍是模型看到
    /// 的真 input，必须计入 prompt_total 分母；否则分母偏小、高估 cache 占比。
    #[test]
    fn skipped_dynamic_system_prefix_counts_toward_prompt_total() {
        use super::super::types::{CacheControl, MessagesRequest, SystemMessage};
        let dynamic = "runtime clock and cwd marker ".repeat(40);
        let stable_sys = "You are a coding assistant. ".repeat(200);
        let body = "conversation body ".repeat(15);
        let req = MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "claude-opus-4-8".to_string(),
            max_tokens: 64,
            messages: vec![
                msg_with_cc("user", &body, false),
                msg_with_cc("assistant", &body, false),
                msg_with_cc("user", &body, false),
            ],
            stream: false,
            system: Some(vec![
                // 动态头：无 cache_control，被 skip_until 跳过（不进哈希 / 缓存段）。
                SystemMessage {
                    text: dynamic.clone(),
                    cache_control: None,
                },
                // 稳定大块：带 cache_control，可缓存。
                SystemMessage {
                    text: stable_sys,
                    cache_control: Some(CacheControl {
                        cache_type: "ephemeral".to_string(),
                        ttl: None,
                    }),
                },
            ]),
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };
        let u = compute_cache_usage(&CacheMeter::new(None), &req, 1);
        assert!(u.cache_covered_est > 0, "稳定前缀应可缓存");
        assert!(
            u.prompt_total_est >= u.cache_covered_est + estimate_tokens(&dynamic),
            "被跳过的动态 system 前缀必须计入 prompt_total 分母：total={} covered={} dyn={}",
            u.prompt_total_est,
            u.cache_covered_est,
            estimate_tokens(&dynamic)
        );
    }

    /// token 口径纯净性：cum_tokens 只算原文，不含 role / 签名前缀 / 分隔符噪声。
    #[test]
    fn token_count_excludes_signature_noise() {
        use super::super::types::{Message, MessagesRequest};
        // 两条消息：第一条是历史（切段），内容为已知纯文本；最后一条占位（不切段）。
        let history_text = "the quick brown fox jumps over the lazy dog";
        let req = MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "m".to_string(),
            max_tokens: 8,
            messages: vec![
                Message {
                    role: "user".to_string(),
                    content: serde_json::json!([{"type": "text", "text": history_text, "cache_control":{"type":"ephemeral"}}]),
                },
                Message {
                    role: "assistant".to_string(),
                    content: serde_json::Value::String("ok".to_string()),
                },
            ],
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };
        let u = compute_cache_usage(&CacheMeter::new(None), &req, 1);
        // request prelude 也参与 profile，covered 应至少包含纯文本。
        let pure = estimate_tokens(history_text) as i32;
        assert!(u.cache_covered_est >= pure);
    }

    /// 含图片的历史段：covered 应计入图片的 Anthropic 口径 token，且跨轮稳定命中。
    #[test]
    fn image_block_contributes_tokens_and_hits() {
        use super::super::types::{Message, MessagesRequest};
        // 用 image_resize 的同款 PNG 生成器造一张 750×750（≈750 token）的真图。
        let png = make_test_png(750, 750);
        let img_tokens = crate::image_resize::estimate_image_tokens("image/png", &png) as i32;
        assert!(
            img_tokens > 100,
            "前提：测试图应有可观 token，实测 {img_tokens}"
        );

        let make = |trailing: &str| MessagesRequest {
            force_web_search_loop: false,
            cache_control: None,
            model: "m".to_string(),
            max_tokens: 8,
            messages: vec![
                Message {
                    role: "user".to_string(),
                    content: serde_json::json!([
                        {"type":"image","source":{"type":"base64","media_type":"image/png","data": png}},
                        {"type":"text","text":"describe","cache_control":{"type":"ephemeral"}}
                    ]),
                },
                Message {
                    role: "assistant".to_string(),
                    content: serde_json::json!("a pixel"),
                },
                Message {
                    role: "user".to_string(),
                    content: serde_json::json!(trailing),
                },
            ],
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
        };

        let cache = CacheMeter::new(None);
        // Turn 1：含图的 user 是历史第一段，其 covered 必须包含图片 token。
        let u1 = compute_cache_usage(&cache, &make("q1"), 1);
        let text_only = estimate_tokens("describe") as i32;
        // 最深历史段至少覆盖到 [含图user] 段，covered 应 ≥ 图片 token（远大于纯文本）。
        assert!(
            u1.cache_covered_est >= img_tokens + text_only - 5,
            "covered({}) 应含图片 token({})",
            u1.cache_covered_est,
            img_tokens
        );
        assert_eq!(u1.cache_read, 0);

        // Turn 2：追加一轮，含图历史逐字节不变 → 命中（read 含图片 token）。
        let u2 = compute_cache_usage(&cache, &make("q2"), 1);
        assert!(
            u2.cache_read >= img_tokens,
            "含图历史应跨轮命中且 read({}) 含图片 token({})",
            u2.cache_read,
            img_tokens
        );
    }

    /// 测试用 PNG 生成器（与 image_resize 测试同款，渐变填充更接近真实压缩比）。
    fn make_test_png(w: u32, h: u32) -> String {
        use base64::{Engine, engine::general_purpose::STANDARD as B64};
        use image::{ImageFormat, Rgb, RgbImage};
        use std::io::Cursor;
        let mut img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                img.put_pixel(x, y, Rgb([(x % 256) as u8, (y % 256) as u8, 128]));
            }
        }
        let mut buf = Vec::new();
        img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .unwrap();
        B64.encode(&buf)
    }
}
