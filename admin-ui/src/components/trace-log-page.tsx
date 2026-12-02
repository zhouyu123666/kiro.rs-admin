import { useState } from 'react'
import { toast } from 'sonner'
import {
  ScrollText,
  RefreshCw,
  ChevronRight,
  ChevronLeft,
  ChevronDown,
  AlertTriangle,
  CheckCircle2,
  Unplug,
  Settings2,
  Trash2,
} from 'lucide-react'
import { Card, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuLabel,
} from '@/components/ui/dropdown-menu'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import {
  Select as UiSelect,
  SelectTrigger as UiSelectTrigger,
  SelectValue as UiSelectValue,
  SelectContent as UiSelectContent,
  SelectItem as UiSelectItem,
} from '@/components/ui/select'
import { useTraces, useClearTraces } from '@/hooks/use-traces'
import { useClientKeys } from '@/hooks/use-client-keys'
import { useGroupOptions } from '@/hooks/use-groups'
import { useConfirm } from '@/components/ui/confirm-dialog'
import {
  useLogGovernanceConfig,
  useSetLogGovernanceConfig,
} from '@/hooks/use-credentials'
import { extractErrorMessage } from '@/lib/utils'
import type { TraceAttempt, TraceQuery, TraceRecord } from '@/types/api'

/** 失败分类 → 中文标签 + Badge 颜色 */
function outcomeStyle(outcome: string): {
  label: string
  variant: 'default' | 'secondary' | 'destructive' | 'outline' | 'success' | 'warning'
} {
  switch (outcome) {
    case 'success':
      return { label: '成功', variant: 'success' }
    case 'quota_exhausted':
      return { label: '额度耗尽', variant: 'warning' }
    case 'local_rate_limited':
      return { label: '本地限流', variant: 'outline' }
    case 'account_throttled':
      return { label: '账号风控', variant: 'warning' }
    case 'auth_failed':
      return { label: '鉴权失败', variant: 'destructive' }
    case 'account_suspended':
      return { label: '账号封禁', variant: 'destructive' }
    case 'transient':
      return { label: '瞬态错误', variant: 'outline' }
    case 'network_error':
      return { label: '网络错误', variant: 'destructive' }
    case 'bad_request':
      return { label: '请求错误', variant: 'destructive' }
    case 'stream_interrupted':
      return { label: '流中断', variant: 'warning' }
    default:
      return { label: outcome || '未知', variant: 'secondary' }
  }
}

/** 最终状态 → 徽章 */
function StatusBadge({ status }: { status: string }) {
  if (status === 'success')
    return (
      <Badge variant="success">
        <CheckCircle2 className="mr-1 h-3 w-3" />
        成功
      </Badge>
    )
  if (status === 'interrupted')
    return (
      <Badge variant="warning">
        <Unplug className="mr-1 h-3 w-3" />
        中断
      </Badge>
    )
  return (
    <Badge variant="destructive">
      <AlertTriangle className="mr-1 h-3 w-3" />
      失败
    </Badge>
  )
}

function formatTime(ts: string): string {
  const d = new Date(ts)
  if (isNaN(d.getTime())) return ts
  return d.toLocaleString('zh-CN', { hour12: false })
}

function formatDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`
  return `${(ms / 1000).toFixed(2)}s`
}

function formatTokens(n: number): string {
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + 'M'
  if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K'
  return String(n)
}

/** 千位分隔的完整数值（用于明细悬浮框） */
function formatTokenFull(n: number): string {
  return n.toLocaleString('en-US')
}

function credLabel(id: number, email?: string | null): string {
  if (id === 0) return '—'
  return email ? email : `#${id}`
}

function keyLabel(keyId: number, keyName?: string | null): string {
  if (keyName) return keyName
  return `#${keyId}`
}

const STATUS_OPTIONS = [
  { value: '', label: '全部状态' },
  { value: 'success', label: '成功' },
  { value: 'error', label: '失败' },
  { value: 'interrupted', label: '中断' },
]

const ERROR_TYPE_OPTIONS = [
  { value: '', label: '全部错误类型' },
  { value: 'quota_exhausted', label: '额度耗尽' },
  { value: 'account_throttled', label: '账号风控' },
  { value: 'local_rate_limited', label: '本地限流' },
  { value: 'auth_failed', label: '鉴权失败' },
  { value: 'account_suspended', label: '账号封禁' },
  { value: 'transient', label: '瞬态错误' },
  { value: 'network_error', label: '网络错误' },
  { value: 'bad_request', label: '请求错误' },
  { value: 'stream_interrupted', label: '流中断' },
  { value: 'unknown', label: '未知' },
]

/** 失败分类 → 状态码文字色（链式箭头里给状态码上色，不用整块 Badge） */
function outcomeTextColor(outcome: string): string {
  switch (outcome) {
    case 'success':
      return 'text-emerald-600 dark:text-emerald-400'
    case 'quota_exhausted':
    case 'account_throttled':
    case 'stream_interrupted':
      return 'text-amber-600 dark:text-amber-400'
    case 'auth_failed':
    case 'account_suspended':
    case 'network_error':
    case 'bad_request':
      return 'text-destructive'
    default:
      return 'text-muted-foreground'
  }
}

/** 单跳的 hover 详情（凭据 / 分类 / 状态码 / 耗时 / 错误片段） */
function attemptTitle(a: TraceAttempt): string {
  const parts = [
    `#${a.attempt} ${outcomeStyle(a.outcome).label}`,
    `端点 ${a.endpoint || '—'}`,
    `凭据 ${credLabel(a.credentialId, a.email)}`,
    `HTTP ${a.httpStatus ?? '网络失败'}`,
    formatDuration(a.durationMs),
  ]
  if (a.errorSnippet) parts.push(`\n${a.errorSnippet}`)
  return parts.join(' · ')
}

/**
 * 重试链路：一行链式箭头。
 * 例：ide 429 → runtime 429 → codewhisperer 200
 * 每跳只显示「端点 + 状态码」，状态码按 outcome 上色；完整信息在 hover title 里。
 */
function AttemptChain({ attempts }: { attempts: TraceAttempt[] }) {
  return (
    <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 font-mono text-[12px]">
      {attempts.map((a, i) => (
        <span key={a.attempt} className="inline-flex items-center gap-x-1.5">
          {i > 0 && <span className="select-none text-muted-foreground/50">→</span>}
          <span className="inline-flex items-center gap-1" title={attemptTitle(a)}>
            <span className="text-foreground/80">{a.endpoint || '—'}</span>
            <span className={outcomeTextColor(a.outcome)}>{a.httpStatus ?? '×'}</span>
          </span>
        </span>
      ))}
    </div>
  )
}

/** 阶段名 → 中文标签。首字之前(convert→execute) + 首字之后(metering/decode)。 */
const STAGE_LABELS: Record<string, string> = {
  convert: '转换',
  serialize: '序列化',
  acquire: '选凭据/刷Token',
  profile_arn: '解析ARN',
  execute: '上游到首字',
  metering: '计量',
  decode: '解码',
}

/**
 * 各处理阶段耗时：一行「阶段 耗时」序列，按发生顺序排列，最慢的阶段高亮。
 * 用于分析首字延迟到底卡在哪一步（如 execute 偏高 = 上游慢，acquire 偏高 = 选凭据/刷 token 慢）。
 */
function StageTimeline({ stages }: { stages: NonNullable<TraceRecord['stages']> }) {
  if (stages.length === 0) return null
  const max = Math.max(...stages.map((s) => s.durationMs))
  const total = stages.reduce((sum, s) => sum + s.durationMs, 0)
  return (
    <div className="space-y-1.5">
      <div className="text-[12px] font-medium text-muted-foreground">
        阶段耗时（合计 {formatDuration(total)}）
      </div>
      <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 font-mono text-[12px]">
        {stages.map((s, i) => {
          const slowest = s.durationMs === max && max > 0
          return (
            <span key={`${s.name}-${i}`} className="inline-flex items-center gap-x-1.5">
              {i > 0 && <span className="select-none text-muted-foreground/50">→</span>}
              <span
                className="inline-flex items-center gap-1"
                title={`${STAGE_LABELS[s.name] ?? s.name}: ${s.durationMs}ms`}
              >
                <span className="text-foreground/70">{STAGE_LABELS[s.name] ?? s.name}</span>
                <span className={slowest ? 'font-semibold text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}>
                  {formatDuration(s.durationMs)}
                </span>
              </span>
            </span>
          )
        })}
      </div>
    </div>
  )
}

/** 可展开的链路行 */
/** Token 用量单元格：紧凑展示总量，hover 显示分项明细 */
function TokenCell({ rec }: { rec: TraceRecord }) {
  const input = rec.inputTokens ?? 0
  const output = rec.outputTokens ?? 0
  const cacheCreation = rec.cacheCreationTokens ?? 0
  const cacheRead = rec.cacheReadTokens ?? 0
  const total = rec.totalTokens ?? input + output + cacheCreation + cacheRead
  // 全 0（早期失败、未走到上游）时不显示明细，仅占位
  if (total === 0) {
    return <span className="text-muted-foreground">—</span>
  }
  const rows: Array<[string, number]> = [
    ['输入 Token', input],
    ['输出 Token', output],
  ]
  if (cacheCreation > 0) rows.push(['缓存创建 Token', cacheCreation])
  if (cacheRead > 0) rows.push(['缓存读取 Token', cacheRead])
  return (
    <TooltipProvider delayDuration={150}>
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="inline-flex items-center gap-1 font-mono tabular-nums cursor-default border-b border-dotted border-muted-foreground/40">
            <span className="text-emerald-600 dark:text-emerald-400">
              ↓{formatTokens(input + cacheCreation + cacheRead)}
            </span>
            <span className="text-violet-600 dark:text-violet-400">
              ↑{formatTokens(output)}
            </span>
          </span>
        </TooltipTrigger>
        <TooltipContent className="p-0">
          <div className="min-w-[180px] px-3 py-2">
            <div className="mb-1.5 text-[13px] font-semibold">Token 明细</div>
            <div className="space-y-1 text-[12px]">
              {rows.map(([label, val]) => (
                <div key={label} className="flex items-center justify-between gap-6">
                  <span className="text-muted-foreground">{label}</span>
                  <span className="font-mono tabular-nums">{formatTokenFull(val)}</span>
                </div>
              ))}
              <div className="mt-1 flex items-center justify-between gap-6 border-t border-border/50 pt-1">
                <span className="font-medium">总 Token</span>
                <span className="font-mono font-semibold tabular-nums">
                  {formatTokenFull(total)}
                </span>
              </div>
            </div>
          </div>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}

function TraceRow({ rec }: { rec: TraceRecord }) {
  const [open, setOpen] = useState(false)
  const errStyle = rec.errorType ? outcomeStyle(rec.errorType) : null
  return (
    <>
      <tr
        className="cursor-pointer whitespace-nowrap border-b border-border/40 hover:bg-accent/40"
        onClick={() => setOpen((v) => !v)}
      >
        <td className="py-2.5 pl-3 pr-2">
          {open ? (
            <ChevronDown className="h-4 w-4 text-muted-foreground" />
          ) : (
            <ChevronRight className="h-4 w-4 text-muted-foreground" />
          )}
        </td>
        <td className="py-2.5 pr-3 text-[13px] tabular-nums text-muted-foreground whitespace-nowrap">
          {formatTime(rec.ts)}
        </td>
        <td className="py-2.5 pr-3 text-[13px]">
          <span className="inline-block max-w-[220px] truncate align-middle">{rec.model}</span>
          {rec.isStream && <Badge variant="outline" className="ml-1.5">流式</Badge>}
        </td>
        <td className="py-2.5 pr-3 text-[13px]">
          <Badge variant="outline">{keyLabel(rec.keyId, rec.keyName)}</Badge>
        </td>
        <td className="py-2.5 pr-3">
          <StatusBadge status={rec.finalStatus} />
          {rec.stopReason === 'refusal' && (
            <Badge variant="destructive" className="ml-1">拒答</Badge>
          )}
          {(rec.thinkingMatch === 'mismatch' || rec.thinkingMatch === 'downgraded') && (
            <Badge variant="warning" className="ml-1" title="思考请求与返回不一致">
              思考{rec.thinkingMatch === 'mismatch' ? '异常' : '降级'}
            </Badge>
          )}
        </td>
        <TraceCredentialCell rec={rec} />
        <td className="py-2.5 pr-3 text-[12px] tabular-nums">
          <TokenCell rec={rec} />
        </td>
        <td className="py-2.5 pr-3 text-[13px] tabular-nums">
          {rec.credits != null && rec.credits > 0 ? rec.credits.toFixed(4) : '—'}
        </td>
        <td className="py-2.5 pr-3 text-[13px] tabular-nums text-muted-foreground">
          {rec.firstTokenMs != null ? formatDuration(rec.firstTokenMs) : '—'}
        </td>
        <td className="py-2.5 pr-3">
          {errStyle ? <Badge variant={errStyle.variant}>{errStyle.label}</Badge> : '—'}
        </td>
        <td className="py-2.5 pr-3 text-[13px] tabular-nums">
          {Math.max(0, rec.totalAttempts - 1)}
        </td>
        <td className="py-2.5 pr-3 text-[13px] tabular-nums text-muted-foreground">
          {formatDuration(rec.durationMs)}
        </td>
      </tr>
      {open && <ExpandedTraceRow rec={rec} />}
    </>
  )
}

function TraceCredentialCell({ rec }: { rec: TraceRecord }) {
  return (
    <td className="py-2.5 pr-3 text-[13px]">
      <span className="inline-block max-w-[220px] truncate align-middle">
        {credLabel(rec.finalCredentialId, rec.finalEmail)}
      </span>
    </td>
  )
}

function ExpandedTraceRow({ rec }: { rec: TraceRecord }) {
  return (
    <tr className="border-b border-border/40 bg-secondary/20">
      <td colSpan={12} className="px-3 py-3">
        <ExpandedDetail rec={rec} />
      </td>
    </tr>
  )
}

const STICKY_LABEL: Record<string, string> = {
  hit: '命中',
  miss_first: '首次绑定',
  miss_unavailable: '原凭据不可用，已换绑',
  off: '未启用',
}

const THINKING_MODE_LABEL: Record<string, string> = {
  native: '原生思考',
  redacted: '加密思考',
  tag: '标签提取',
  suppressed: '已屏蔽（未开启思考）',
  none: '无',
}

const THINKING_MATCH_STYLE: Record<string, { label: string; variant: 'success' | 'warning' | 'destructive' }> = {
  match: { label: '一致', variant: 'success' },
  downgraded: { label: '降级', variant: 'warning' },
  mismatch: { label: '不一致', variant: 'destructive' },
}

/** 路由、来源与思考三段核对 */
function RouteThinkingDetail({ rec }: { rec: TraceRecord }) {
  const items: { label: string; value: React.ReactNode }[] = []
  if (rec.sessionId) items.push({ label: '会话', value: <span className="font-mono">{rec.sessionId}</span> })
  if (rec.stickyOutcome) {
    const prev = rec.previousCredentialId ? `（原 #${rec.previousCredentialId}）` : ''
    items.push({ label: '会话粘性', value: (STICKY_LABEL[rec.stickyOutcome] ?? rec.stickyOutcome) + prev })
  }
  if (rec.clientIp) items.push({ label: '客户端 IP', value: <span className="font-mono">{rec.clientIp}</span> })
  if (rec.usageSource) {
    items.push({ label: '用量来源', value: rec.usageSource === 'simulated' ? '本地缓存计量估算' : '无' })
  }
  if (rec.clientEffort || rec.upstreamEffort) {
    items.push({
      label: '思考请求 → 下发',
      value: <span className="font-mono">{`${rec.clientEffort ?? '—'} → ${rec.upstreamEffort ?? '—'}`}</span>,
    })
  }
  if (rec.returnedThinkingMode) {
    const chars = rec.returnedThinkingChars ? ` · ${rec.returnedThinkingChars} 字符` : ''
    items.push({
      label: '思考返回',
      value: (THINKING_MODE_LABEL[rec.returnedThinkingMode] ?? rec.returnedThinkingMode) + chars,
    })
  }
  if (rec.thinkingMatch) {
    const st = THINKING_MATCH_STYLE[rec.thinkingMatch]
    items.push({
      label: '思考核对',
      value: st ? <Badge variant={st.variant}>{st.label}</Badge> : rec.thinkingMatch,
    })
  }
  if (rec.stopReason) {
    items.push({
      label: '终止原因',
      value: rec.stopReason === 'refusal' ? <Badge variant="destructive">refusal（拒答）</Badge> : rec.stopReason,
    })
  }
  if (items.length === 0) return null
  return (
    <div className="grid gap-x-6 gap-y-1.5 rounded-lg border border-border/50 bg-secondary/30 px-3 py-2 text-[12px] sm:grid-cols-2 lg:grid-cols-3">
      {items.map((it) => (
        <div key={it.label} className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 text-muted-foreground">{it.label}</span>
          <span className="min-w-0 truncate">{it.value}</span>
        </div>
      ))}
    </div>
  )
}

/**
 * 计费面板：输入按「缓存读取 / 缓存写入 / 未缓存」拆分，配合输出与上游 Credit。
 * 用量全为 0（请求未到达上游）时不显示。
 */
function BillingPanel({ rec }: { rec: TraceRecord }) {
  const fresh = rec.inputTokens ?? 0
  const creation = rec.cacheCreationTokens ?? 0
  const read = rec.cacheReadTokens ?? 0
  const output = rec.outputTokens ?? 0
  const prompt = fresh + creation + read
  const total = rec.totalTokens ?? prompt + output
  const credit = rec.credits ?? 0
  if (total === 0 && credit === 0) return null

  const pct = (n: number) => (prompt > 0 ? (n / prompt) * 100 : 0)
  const perK = prompt + output > 0 && credit > 0 ? credit / ((prompt + output) / 1000) : null
  const segments = [
    { label: '缓存读取', value: read, cls: 'bg-emerald-500' },
    { label: '缓存写入', value: creation, cls: 'bg-amber-500' },
    { label: '未缓存输入', value: fresh, cls: 'bg-sky-500/70' },
  ]
  const cells: { label: string; value: string; hint: string }[] = [
    { label: '总输入', value: formatTokenFull(prompt), hint: '含缓存读写' },
    { label: '缓存读取', value: formatTokenFull(read), hint: read > 0 ? `占输入 ${pct(read).toFixed(1)}%` : '未命中' },
    { label: '缓存写入', value: formatTokenFull(creation), hint: '新建断点' },
    { label: '未缓存输入', value: formatTokenFull(fresh), hint: '全价部分' },
    { label: '输出', value: formatTokenFull(output), hint: '模型生成' },
    {
      label: 'Credit',
      value: credit > 0 ? credit.toFixed(4) : '—',
      hint: perK != null ? `${perK.toFixed(4)} / 千 Token` : '上游未下发',
    },
  ]

  return (
    <div className="space-y-2 rounded-lg border border-border/50 bg-secondary/30 px-3 py-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
        <span className="font-medium">计费</span>
        <span className="font-mono text-muted-foreground">
          总计 {formatTokenFull(total)} Token
          {rec.usageSource === 'simulated' && ' · 缓存字段为本地估算'}
        </span>
      </div>
      {prompt > 0 && (
        <div className="space-y-1">
          <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-secondary">
            {segments.map((seg) =>
              seg.value > 0 ? (
                <div
                  key={seg.label}
                  className={seg.cls}
                  style={{ width: `${pct(seg.value)}%` }}
                  title={`${seg.label}: ${formatTokenFull(seg.value)}`}
                />
              ) : null,
            )}
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-[11px] text-muted-foreground">
            {segments.map((seg) => (
              <span key={seg.label} className="inline-flex items-center gap-1">
                <span className={`inline-block h-1.5 w-1.5 rounded-full ${seg.cls}`} />
                {seg.label} {pct(seg.value).toFixed(1)}%
              </span>
            ))}
          </div>
        </div>
      )}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {cells.map((c) => (
          <div key={c.label} className="rounded-md bg-background/60 px-2 py-1.5">
            <div className="text-[11px] text-muted-foreground">{c.label}</div>
            <div className="font-mono text-[13px] font-semibold tabular-nums">{c.value}</div>
            <div className="text-[10px] text-muted-foreground/80">{c.hint}</div>
          </div>
        ))}
      </div>
    </div>
  )
}

/** 展开后的链路详情：错误摘要 + 计费 + 路由/思考 + 每跳时间线 */
function ExpandedDetail({ rec }: { rec: TraceRecord }) {
  return (
    <div className="space-y-3">
      {rec.errorMessage && (
        <div className="rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-[13px] text-destructive">
          {rec.errorMessage}
        </div>
      )}
      {rec.interruptedAfterBytes != null && (
        <div className="text-[12px] text-muted-foreground">
          中断前已发送 {rec.interruptedAfterBytes} 字节
        </div>
      )}
      <BillingPanel rec={rec} />
      <RouteThinkingDetail rec={rec} />
      {rec.stages && rec.stages.length > 0 && <StageTimeline stages={rec.stages} />}
      <div className="text-[12px] font-medium text-muted-foreground">
        尝试链路（{rec.attempts.length} 次
        {rec.attempts.length > 1 ? `，含 ${rec.attempts.length - 1} 次重试` : "，未重试"}）
      </div>
      {rec.attempts.length === 0 ? (
        <div className="text-[13px] text-muted-foreground">无尝试记录（请求未到达上游）</div>
      ) : (
        <div className="rounded-lg border border-border/50 bg-secondary/30 px-3 py-2">
          <AttemptChain attempts={rec.attempts} />
        </div>
      )}
    </div>
  )
}

/** 下拉筛选器 */
function Select({
  value,
  onChange,
  options,
}: {
  value: string
  onChange: (v: string) => void
  options: { value: string; label: string }[]
}) {
  // radix Select 不允许空字符串 value，用哨兵 "__all__" 代表「空/全部」，对外透明。
  const SENTINEL = '__all__'
  return (
    <UiSelect
      value={value === '' ? SENTINEL : value}
      onValueChange={(v) => onChange(v === SENTINEL ? '' : v)}
    >
      <UiSelectTrigger className="h-8 w-auto min-w-[120px]">
        <UiSelectValue />
      </UiSelectTrigger>
      <UiSelectContent>
        {options.map((o) => (
          <UiSelectItem key={o.value} value={o.value === '' ? SENTINEL : o.value}>
            {o.label}
          </UiSelectItem>
        ))}
      </UiSelectContent>
    </UiSelect>
  )
}

/** 日志治理设置下拉：trace 启用开关 + trace 保留天数 + usage 保留天数 */
function GovernanceButton() {
  const [open, setOpen] = useState(false)
  const { data: cfg, isLoading } = useLogGovernanceConfig()
  const { mutate, isPending } = useSetLogGovernanceConfig()
  const [traceDays, setTraceDays] = useState('')
  const [usageDays, setUsageDays] = useState('')

  const enabled = cfg?.traceEnabled ?? true

  const save = (patch: Record<string, unknown>, ok: string) => {
    mutate(patch, {
      onSuccess: () => toast.success(ok),
      onError: (err) => toast.error('保存失败：' + extractErrorMessage(err)),
    })
  }

  const submitDays = (
    e: React.FormEvent,
    field: 'traceRetentionDays' | 'usageLogRetentionDays',
    raw: string,
    reset: () => void,
  ) => {
    e.preventDefault()
    const n = parseInt(raw, 10)
    if (isNaN(n) || n < 1 || n > 365) {
      toast.error('保留天数需在 1..=365')
      return
    }
    save({ [field]: n }, '保留天数已更新')
    reset()
  }

  return (
    <DropdownMenu open={open} onOpenChange={setOpen}>
      <DropdownMenuTrigger asChild>
        <Button size="sm" variant="outline">
          <Settings2 className="h-3.5 w-3.5" />
          治理设置
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-72">
        <DropdownMenuLabel>请求链路追踪</DropdownMenuLabel>
        <div className="px-2 pb-2">
          <div className="flex items-center justify-between gap-2 rounded-md bg-secondary/40 px-2.5 py-2">
            <div className="text-xs">
              <div className="font-medium text-foreground">
                {enabled ? '已启用' : '已关闭'}
              </div>
              <div className="leading-snug text-muted-foreground">
                {enabled
                  ? '记录每次请求的完整重试链路到 traces.db'
                  : '不再写入新链路（历史记录仍可查询）'}
              </div>
            </div>
            <Switch
              checked={enabled}
              disabled={isLoading || isPending}
              onCheckedChange={(v) =>
                save({ traceEnabled: v }, v ? '已开启链路追踪' : '已关闭链路追踪')
              }
            />
          </div>
        </div>
        <DropdownMenuLabel className="pt-1">
          trace 保留天数（当前 {cfg?.traceRetentionDays ?? '—'}）
        </DropdownMenuLabel>
        <form
          onSubmit={(e) => submitDays(e, 'traceRetentionDays', traceDays, () => setTraceDays(''))}
          className="flex items-center gap-1.5 px-2 pb-2"
        >
          <Input
            type="number"
            min={1}
            max={365}
            placeholder="天数"
            value={traceDays}
            onChange={(e) => setTraceDays(e.target.value)}
            disabled={isPending}
            className="h-7 text-xs"
          />
          <Button type="submit" size="sm" variant="outline" className="h-7 text-xs" disabled={isPending || !traceDays.trim()}>
            保存
          </Button>
        </form>
        <DropdownMenuLabel className="pt-1">
          usage 日志保留天数（当前 {cfg?.usageLogRetentionDays ?? '—'}）
        </DropdownMenuLabel>
        <form
          onSubmit={(e) => submitDays(e, 'usageLogRetentionDays', usageDays, () => setUsageDays(''))}
          className="flex items-center gap-1.5 px-2 pb-2"
        >
          <Input
            type="number"
            min={1}
            max={365}
            placeholder="天数"
            value={usageDays}
            onChange={(e) => setUsageDays(e.target.value)}
            disabled={isPending}
            className="h-7 text-xs"
          />
          <Button type="submit" size="sm" variant="outline" className="h-7 text-xs" disabled={isPending || !usageDays.trim()}>
            保存
          </Button>
        </form>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}


const PAGE_SIZE = 50

export function TraceLogPage() {
  const [status, setStatus] = useState('')
  const [errorType, setErrorType] = useState('')
  const [keyId, setKeyId] = useState('')
  const [group, setGroup] = useState('')
  const [onlyFailed, setOnlyFailed] = useState(false)
  const [onlyThinkingAnomaly, setOnlyThinkingAnomaly] = useState(false)
  const [onlyRefusal, setOnlyRefusal] = useState(false)
  // 文本筛选：输入框草稿 → 回车或失焦后生效，避免逐字请求
  const [sessionDraft, setSessionDraft] = useState('')
  const [sessionId, setSessionId] = useState('')
  const [ipDraft, setIpDraft] = useState('')
  const [clientIp, setClientIp] = useState('')
  const [page, setPage] = useState(0)

  const { data: keysData } = useClientKeys()
  const keyOptions = [
    { value: '', label: '全部 Key' },
    ...(keysData?.keys ?? []).map((k) => ({ value: String(k.id), label: k.name })),
  ]

  const groupOptions = useGroupOptions()
  const groupSelectOptions = [
    { value: '', label: '全部分组' },
    ...groupOptions.map((g) => ({ value: g, label: g })),
  ]

  // 筛选条件变化时回到第一页
  const resetTo = <T,>(setter: (v: T) => void) => (v: T) => {
    setter(v)
    setPage(0)
  }

  const query: TraceQuery = {
    status: status || undefined,
    errorType: errorType || undefined,
    keyId: keyId ? Number(keyId) : undefined,
    group: group || undefined,
    onlyFailed: onlyFailed || undefined,
    onlyThinkingAnomaly: onlyThinkingAnomaly || undefined,
    onlyRefusal: onlyRefusal || undefined,
    sessionId: sessionId || undefined,
    clientIp: clientIp || undefined,
    limit: PAGE_SIZE,
    offset: page * PAGE_SIZE,
  }
  const { data, isLoading, isFetching, refetch } = useTraces(query)
  const records = data?.records ?? []
  const total = data?.total ?? 0
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE))

  const confirm = useConfirm()
  const clearTraces = useClearTraces()
  const handleClear = async () => {
    const ok = await confirm({
      title: '清空请求日志',
      description: '将删除全部链路记录，不可恢复。',
      confirmText: '清空',
      destructive: true,
    })
    if (!ok) return
    clearTraces.mutate(undefined, {
      onSuccess: (n) => {
        toast.success(`已清空请求日志（${n} 条）`)
        setPage(0)
      },
      onError: (err) => toast.error('清空失败：' + extractErrorMessage(err)),
    })
  }

  return (
    <div className="space-y-5">
      {/* 筛选栏 */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex items-center gap-2">
          <ScrollText className="h-5 w-5 text-muted-foreground" />
          <h2 className="text-lg font-semibold tracking-tight">请求日志</h2>
          {total > 0 && <Badge variant="secondary">{total}</Badge>}
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <Select value={keyId} onChange={resetTo(setKeyId)} options={keyOptions} />
          <Select value={group} onChange={resetTo(setGroup)} options={groupSelectOptions} />
          <Select value={status} onChange={resetTo(setStatus)} options={STATUS_OPTIONS} />
          <Select
            value={errorType}
            onChange={resetTo(setErrorType)}
            options={ERROR_TYPE_OPTIONS}
          />
          <Button
            size="sm"
            variant={onlyFailed ? 'default' : 'outline'}
            onClick={() => {
              setOnlyFailed((v) => !v)
              setPage(0)
            }}
          >
            只看失败
          </Button>
          <Button
            size="sm"
            variant={onlyThinkingAnomaly ? 'default' : 'outline'}
            onClick={() => {
              setOnlyThinkingAnomaly((v) => !v)
              setPage(0)
            }}
            title="思考请求与上游返回不一致或被降级"
          >
            思考异常
          </Button>
          <Button
            size="sm"
            variant={onlyRefusal ? 'default' : 'outline'}
            onClick={() => {
              setOnlyRefusal((v) => !v)
              setPage(0)
            }}
          >
            仅拒答
          </Button>
          <Input
            className="h-8 w-[160px] text-[12px]"
            placeholder="会话 ID（回车）"
            value={sessionDraft}
            onChange={(e) => setSessionDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                setSessionId(sessionDraft.trim())
                setPage(0)
              }
            }}
            onBlur={() => {
              if (sessionDraft.trim() !== sessionId) {
                setSessionId(sessionDraft.trim())
                setPage(0)
              }
            }}
          />
          <Input
            className="h-8 w-[130px] text-[12px]"
            placeholder="客户端 IP（回车）"
            value={ipDraft}
            onChange={(e) => setIpDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                setClientIp(ipDraft.trim())
                setPage(0)
              }
            }}
            onBlur={() => {
              if (ipDraft.trim() !== clientIp) {
                setClientIp(ipDraft.trim())
                setPage(0)
              }
            }}
          />
          <GovernanceButton />
          <Button size="sm" variant="outline" onClick={() => refetch()} disabled={isFetching}>
            <RefreshCw className={`h-3.5 w-3.5 ${isFetching ? 'animate-spin' : ''}`} />
            刷新
          </Button>
          <Button
            size="sm"
            variant="outline"
            onClick={handleClear}
            disabled={clearTraces.isPending || total === 0}
            className="text-destructive hover:text-destructive"
          >
            <Trash2 className="h-3.5 w-3.5" />
            清空
          </Button>
        </div>
      </div>

      <Card>
        <CardContent className="p-0">
          {isLoading ? (
            <div className="p-6 text-sm text-muted-foreground">加载中…</div>
          ) : records.length === 0 ? (
            <div className="p-6 text-sm text-muted-foreground">
              暂无记录。发起几次 /v1/messages 请求后即可看到链路。
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[1080px] text-left">
                <thead>
                  <tr className="whitespace-nowrap border-b border-border/60 text-[12px] uppercase tracking-wider text-muted-foreground">
                    <th className="py-2 pl-3 pr-2 font-medium"></th>
                    <th className="py-2 pr-3 font-medium">时间</th>
                    <th className="py-2 pr-3 font-medium">模型</th>
                    <th className="py-2 pr-3 font-medium">入口 Key</th>
                    <th className="py-2 pr-3 font-medium">状态</th>
                    <th className="py-2 pr-3 font-medium">最终凭据</th>
                    <th className="py-2 pr-3 font-medium">Token</th>
                    <th className="py-2 pr-3 font-medium">费用</th>
                    <th className="py-2 pr-3 font-medium">首Token</th>
                    <th className="py-2 pr-3 font-medium">错误类型</th>
                    <th className="py-2 pr-3 font-medium">重试</th>
                    <th className="py-2 pr-3 font-medium">耗时</th>
                  </tr>
                </thead>
                <tbody>
                  {records.map((rec) => (
                    <TraceRow key={rec.traceId} rec={rec} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      {total > PAGE_SIZE && (
        <div className="flex items-center justify-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            disabled={page === 0 || isFetching}
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            上一页
          </Button>
          <div className="px-3 text-sm tabular-nums text-muted-foreground">
            第 <span className="font-medium text-foreground">{page + 1}</span> /{' '}
            {totalPages} 页
            <span className="mx-1.5 text-muted-foreground/50">·</span>共 {total} 条
          </div>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            disabled={page >= totalPages - 1 || isFetching}
          >
            下一页
            <ChevronRight className="h-3.5 w-3.5" />
          </Button>
        </div>
      )}
    </div>
  )
}




