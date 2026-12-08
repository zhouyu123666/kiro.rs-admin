import { useEffect, useState, type ReactNode } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Plus, SlidersHorizontal, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import {
  Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription,
} from '@/components/ui/dialog'
import {
  getSelfHealConfig, setSelfHealConfig,
  getModelApiRetryConfig, setModelApiRetryConfig,
  getUpstreamTimeoutsConfig, setUpstreamTimeoutsConfig,
  getSessionAffinityConfig, setSessionAffinityConfig,
  getAccountThrottleFullConfig, setAccountThrottleFullConfig,
  getCacheMeteringConfig, setCacheMeteringConfig,
  getCustomHeaders, setCustomHeaders,
  type CustomHeaderRule,
} from '@/api/settings'
import { extractErrorMessage } from '@/lib/utils'

interface AdvancedSettingsDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
}

/**
 * 高级设置：自愈与封禁识别、429 重试、会话粘性、上游超时、缓存计量、自定义响应头。
 * 每个分区独立保存，后端热切换并写回 config.json。
 */
export function AdvancedSettingsDialog({ open, onOpenChange }: AdvancedSettingsDialogProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-2xl max-h-[85vh] flex flex-col">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4" />高级设置
          </DialogTitle>
          <DialogDescription>
            修改立即生效并写回 config.json。每个分区单独保存。
          </DialogDescription>
        </DialogHeader>
        {open && (
          <div className="space-y-4 overflow-y-auto pr-1">
            <SelfHealSection />
            <RetrySection />
            <SessionAffinitySection />
            <TimeoutsSection />
            <CacheMeteringSection />
            <CustomHeadersSection />
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}

function Section({ title, desc, children }: { title: string; desc?: string; children: ReactNode }) {
  return (
    <section className="rounded-lg border p-3 space-y-3">
      <div>
        <h3 className="text-sm font-medium">{title}</h3>
        {desc && <p className="text-[11px] text-muted-foreground mt-0.5">{desc}</p>}
      </div>
      {children}
    </section>
  )
}

function ToggleRow({
  label, hint, checked, disabled, onChange,
}: {
  label: string
  hint?: string
  checked: boolean
  disabled?: boolean
  onChange: (v: boolean) => void
}) {
  return (
    <label className="flex items-center justify-between gap-3">
      <span className="text-[13px]">
        {label}
        {hint && <span className="block text-[11px] text-muted-foreground">{hint}</span>}
      </span>
      <Switch checked={checked} disabled={disabled} onCheckedChange={onChange} />
    </label>
  )
}

function NumberField({
  label, value, onChange, min, max, suffix,
}: {
  label: string
  value: string
  onChange: (v: string) => void
  min?: number
  max?: number
  suffix?: string
}) {
  return (
    <label className="space-y-1 block">
      <span className="text-[12px] text-muted-foreground">{label}</span>
      <div className="flex items-center gap-1.5">
        <Input
          type="number"
          inputMode="numeric"
          min={min}
          max={max}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="h-8 text-[13px]"
        />
        {suffix && <span className="text-[11px] text-muted-foreground shrink-0">{suffix}</span>}
      </div>
    </label>
  )
}

function parseIntField(label: string, raw: string, min: number, max: number): number {
  const n = Number(raw)
  if (!Number.isInteger(n) || n < min || n > max) {
    throw new Error(`${label} 必须是 ${min} 到 ${max} 之间的整数`)
  }
  return n
}

/** 统一的 mutation：成功后刷新对应查询并提示 */
function useSaver<TBody, TRes>(
  queryKey: string,
  fn: (body: TBody) => Promise<TRes>,
  successText: string,
) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSuccess: (data) => {
      qc.setQueryData([queryKey], data)
      toast.success(successText)
    },
    onError: (err) => toast.error(`保存失败: ${extractErrorMessage(err)}`),
  })
}

function SaveButton({ pending, onClick, disabled }: { pending: boolean; onClick: () => void; disabled?: boolean }) {
  return (
    <div className="flex justify-end">
      <Button size="sm" onClick={onClick} disabled={pending || disabled}>
        {pending ? '保存中…' : '保存'}
      </Button>
    </div>
  )
}

function guard(fn: () => void) {
  try {
    fn()
  } catch (err) {
    toast.error(err instanceof Error ? err.message : String(err))
  }
}

function SelfHealSection() {
  const { data, isLoading } = useQuery({ queryKey: ['selfHealConfig'], queryFn: getSelfHealConfig })
  const save = useSaver('selfHealConfig', setSelfHealConfig, '自愈与封禁识别配置已保存')
  const [detection, setDetection] = useState(true)
  const [keywords, setKeywords] = useState('')
  const [enabled, setEnabled] = useState(true)
  const [interval, setInterval] = useState('')
  const [rounds, setRounds] = useState('')

  useEffect(() => {
    if (!data) return
    setDetection(data.suspendedDetectionEnabled)
    setKeywords(data.suspendedBanKeywords.join('\n'))
    setEnabled(data.enabled)
    setInterval(String(data.minIntervalSecs))
    setRounds(String(data.maxConsecutiveRounds))
  }, [data])

  return (
    <Section
      title="自愈与封禁识别"
      desc="没有可用凭据时，自动恢复因连续失败被禁用的凭据；识别上游封禁文案并以 Suspended 原因禁用凭据。"
    >
      <ToggleRow label="受控自愈" checked={enabled} disabled={isLoading} onChange={setEnabled} />
      <div className="grid grid-cols-2 gap-3">
        <NumberField label="同一凭据最小自愈间隔" value={interval} onChange={setInterval} min={0} max={86400} suffix="秒" />
        <NumberField label="连续自愈上限（0 不限）" value={rounds} onChange={setRounds} min={0} max={1000} suffix="轮" />
      </div>
      {data && (
        <p className="text-[11px] text-muted-foreground">
          当前最大连续轮数 {data.consecutiveRounds}，累计自愈 {data.totalCount} 次
        </p>
      )}
      <ToggleRow label="封禁识别" checked={detection} disabled={isLoading} onChange={setDetection} />
      <label className="space-y-1 block">
        <span className="text-[12px] text-muted-foreground">额外封禁关键词（每行一个，大小写不敏感）</span>
        <Textarea
          rows={3}
          value={keywords}
          onChange={(e) => setKeywords(e.target.value)}
          placeholder="account banned"
          className="text-[13px] font-mono"
        />
      </label>
      <SaveButton
        pending={save.isPending}
        disabled={isLoading}
        onClick={() => guard(() => save.mutate({
          suspendedDetectionEnabled: detection,
          suspendedBanKeywords: keywords.split('\n').map((k) => k.trim()).filter(Boolean),
          enabled,
          minIntervalSecs: parseIntField('最小自愈间隔', interval, 0, 86400),
          maxConsecutiveRounds: parseIntField('连续自愈上限', rounds, 0, 1000),
        }))}
      />
    </Section>
  )
}

function RetrySection() {
  const retry = useQuery({ queryKey: ['modelApiRetryConfig'], queryFn: getModelApiRetryConfig })
  const saveRetry = useSaver('modelApiRetryConfig', setModelApiRetryConfig, '容量类 429 重试配置已保存')
  const throttle = useQuery({ queryKey: ['accountThrottleConfig'], queryFn: getAccountThrottleFullConfig })
  const saveThrottle = useSaver('accountThrottleConfig', setAccountThrottleFullConfig, '账号级 429 参数已保存')
  const [minHits, setMinHits] = useState('')
  const [delayMs, setDelayMs] = useState('')
  const [windowSecs, setWindowSecs] = useState('')
  const [cooldown, setCooldown] = useState('')
  const [rateCooldown, setRateCooldown] = useState('')

  useEffect(() => {
    const d = throttle.data
    if (!d) return
    setMinHits(String(d.minHits))
    setDelayMs(String(d.retryDelayMs))
    setWindowSecs(String(d.hitWindowSecs))
    setCooldown(String(d.cooldownSecs))
    setRateCooldown(String(d.rateLimitCooldownSecs))
  }, [throttle.data])

  return (
    <Section
      title="429 重试"
      desc="容量类 429（如 INSUFFICIENT_MODEL_CAPACITY）与账号级 429 风控分别处理。故障转移开关和冷却预设也可在顶栏切换。"
    >
      <ToggleRow
        label="容量类 429 网关内重试"
        hint="关闭后这类 429 直接返回客户端"
        checked={retry.data?.enabled ?? true}
        disabled={retry.isLoading || saveRetry.isPending}
        onChange={(v) => saveRetry.mutate({ enabled: v })}
      />
      <div className="grid grid-cols-2 gap-3">
        <NumberField label="账号级 429 冷却前命中次数" value={minHits} onChange={setMinHits} min={1} max={100} suffix="次" />
        <NumberField label="命中计数窗口" value={windowSecs} onChange={setWindowSecs} min={1} max={3600} suffix="秒" />
        <NumberField label="未达阈值时原号重试退避" value={delayMs} onChange={setDelayMs} min={0} max={60000} suffix="毫秒" />
        <NumberField label="风控冷却时长（suspicious activity）" value={cooldown} onChange={setCooldown} min={1} max={86400} suffix="秒" />
        <NumberField label="速率类 429 冷却时长" value={rateCooldown} onChange={setRateCooldown} min={1} max={3600} suffix="秒" />
      </div>
      <SaveButton
        pending={saveThrottle.isPending}
        disabled={throttle.isLoading}
        onClick={() => guard(() => saveThrottle.mutate({
          minHits: parseIntField('命中次数', minHits, 1, 100),
          hitWindowSecs: parseIntField('命中计数窗口', windowSecs, 1, 3600),
          retryDelayMs: parseIntField('重试退避', delayMs, 0, 60000),
          cooldownSecs: parseIntField('风控冷却时长', cooldown, 1, 86400),
          rateLimitCooldownSecs: parseIntField('速率类 429 冷却时长', rateCooldown, 1, 3600),
        }))}
      />
    </Section>
  )
}

function SessionAffinitySection() {
  const { data, isLoading } = useQuery({ queryKey: ['sessionAffinityConfig'], queryFn: getSessionAffinityConfig })
  const save = useSaver('sessionAffinityConfig', setSessionAffinityConfig, '会话粘性配置已保存')
  const [enabled, setEnabled] = useState(true)
  const [ttl, setTtl] = useState('')

  useEffect(() => {
    if (!data) return
    setEnabled(data.enabled)
    setTtl(String(data.ttlSecs))
  }, [data])

  const total = (data?.hits ?? 0) + (data?.misses ?? 0)
  return (
    <Section title="会话粘性" desc="同一会话的后续请求优先沿用上一轮成功的凭据，有利于上游提示缓存命中。">
      <ToggleRow label="启用会话粘性" checked={enabled} disabled={isLoading} onChange={setEnabled} />
      <div className="grid grid-cols-2 gap-3">
        <NumberField label="绑定有效期" value={ttl} onChange={setTtl} min={60} max={86400} suffix="秒" />
      </div>
      {data && (
        <p className="text-[11px] text-muted-foreground">
          活跃绑定 {data.activeBindings}，命中 {data.hits} / 未命中 {data.misses}
          {total > 0 && `（命中率 ${((data.hits / total) * 100).toFixed(1)}%）`}
        </p>
      )}
      <SaveButton
        pending={save.isPending}
        disabled={isLoading}
        onClick={() => guard(() => save.mutate({ enabled, ttlSecs: parseIntField('绑定有效期', ttl, 60, 86400) }))}
      />
    </Section>
  )
}

function TimeoutsSection() {
  const { data, isLoading } = useQuery({ queryKey: ['upstreamTimeoutsConfig'], queryFn: getUpstreamTimeoutsConfig })
  const save = useSaver('upstreamTimeoutsConfig', setUpstreamTimeoutsConfig, '上游超时已保存，新连接生效')
  const [connect, setConnect] = useState('')
  const [read, setRead] = useState('')
  const [total, setTotal] = useState('')

  useEffect(() => {
    if (!data) return
    setConnect(String(data.connectTimeoutSecs))
    setRead(String(data.readTimeoutSecs))
    setTotal(String(data.totalTimeoutSecs))
  }, [data])

  return (
    <Section title="上游超时" desc="只影响之后发起的上游请求，进行中的请求不受影响。总时长为 0 表示不限，持续输出的流不会被切断。">
      <div className="grid grid-cols-3 gap-3">
        <NumberField label="连接超时" value={connect} onChange={setConnect} min={1} max={300} suffix="秒" />
        <NumberField label="读取静默超时" value={read} onChange={setRead} min={1} max={3600} suffix="秒" />
        <NumberField label="总时长（0 不限）" value={total} onChange={setTotal} min={0} max={86400} suffix="秒" />
      </div>
      <SaveButton
        pending={save.isPending}
        disabled={isLoading}
        onClick={() => guard(() => {
          const totalSecs = parseIntField('总时长', total, 0, 86400)
          if (totalSecs !== 0 && totalSecs < 10) throw new Error('总时长必须为 0 或不少于 10 秒')
          save.mutate({
            connectTimeoutSecs: parseIntField('连接超时', connect, 1, 300),
            readTimeoutSecs: parseIntField('读取静默超时', read, 1, 3600),
            totalTimeoutSecs: totalSecs,
          })
        })}
      />
    </Section>
  )
}

function CacheMeteringSection() {
  const { data, isLoading } = useQuery({
    queryKey: ['cacheMeteringConfig'],
    queryFn: getCacheMeteringConfig,
    refetchInterval: 15000,
  })
  const save = useSaver('cacheMeteringConfig', setCacheMeteringConfig, '缓存计量开关已保存')
  const s = data?.stats
  const lookups = (s?.hits ?? 0) + (s?.misses ?? 0)

  return (
    <Section
      title="缓存计量"
      desc="本地模拟 Anthropic 提示缓存，生成 cache_read / cache_creation 用量。容量、持久化、未命中归因需改 config.json 后重启。"
    >
      <ToggleRow
        label="启用缓存计量"
        hint="关闭后不再读写缓存表，用量中的缓存字段为 0"
        checked={data?.enabled ?? true}
        disabled={isLoading || save.isPending}
        onChange={(v) => save.mutate({ enabled: v })}
      />
      {data && s && (
        <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[12px]">
          <Stat label="条目 / 容量" value={`${data.entries.toLocaleString()} / ${data.capacity.toLocaleString()}`} />
          <Stat label="持久化 / 归因" value={`${data.persistEnabled ? '开' : '关'} / ${data.missDiagnostics ? '开' : '关'}`} />
          <Stat
            label="请求命中"
            value={`${s.hits.toLocaleString()} / ${lookups.toLocaleString()}${lookups > 0 ? `（${((s.hits / lookups) * 100).toFixed(1)}%）` : ''}`}
          />
          <Stat label="无断点" value={s.missNoBreakpoint.toLocaleString()} />
          <Stat label="未命中：无条目" value={s.missNoEntry.toLocaleString()} />
          <Stat label="未命中：已过期" value={s.missExpired.toLocaleString()} />
          <Stat label="未命中：被淘汰" value={s.missEvicted.toLocaleString()} />
          <Stat label="累计淘汰 / 过期" value={`${s.evictedTotal.toLocaleString()} / ${s.expiredTotal.toLocaleString()}`} />
        </div>
      )}
    </Section>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <span className="tabular-nums">{value}</span>
    </div>
  )
}

const HEADER_VARS = ['trace_id', 'request_id', 'model', 'key_id', 'group', 'credential_id', 'client_ip']

function CustomHeadersSection() {
  const { data, isLoading } = useQuery({ queryKey: ['customHeaders'], queryFn: getCustomHeaders })
  const save = useSaver('customHeaders', setCustomHeaders, '自定义响应头已保存')
  const [rules, setRules] = useState<CustomHeaderRule[]>([])

  useEffect(() => {
    if (data) setRules(data.headers)
  }, [data])

  const update = (i: number, patch: Partial<CustomHeaderRule>) =>
    setRules((prev) => prev.map((r, idx) => (idx === i ? { ...r, ...patch } : r)))

  return (
    <Section
      title="自定义响应头"
      desc={`给 /v1 响应附加的头，值支持变量：${HEADER_VARS.map((v) => `{${v}}`).join(' ')}。插值结果为空时不发送。`}
    >
      <div className="space-y-2">
        {rules.map((rule, i) => (
          <div key={i} className="flex items-center gap-2">
            <Switch checked={rule.enabled} onCheckedChange={(v) => update(i, { enabled: v })} />
            <Input
              value={rule.key}
              onChange={(e) => update(i, { key: e.target.value })}
              placeholder="X-Header-Name"
              className="h-8 text-[13px] font-mono w-48"
            />
            <Input
              value={rule.value}
              onChange={(e) => update(i, { value: e.target.value })}
              placeholder="{trace_id}"
              className="h-8 text-[13px] font-mono flex-1"
            />
            <Button
              size="icon"
              variant="ghost"
              className="h-8 w-8"
              title="删除"
              onClick={() => setRules((prev) => prev.filter((_, idx) => idx !== i))}
            >
              <Trash2 className="h-3.5 w-3.5" />
            </Button>
          </div>
        ))}
        {rules.length === 0 && !isLoading && (
          <p className="text-[12px] text-muted-foreground">没有规则</p>
        )}
      </div>
      <div className="flex justify-between">
        <Button
          size="sm"
          variant="outline"
          disabled={rules.length >= 50}
          onClick={() => setRules((prev) => [...prev, { key: '', value: '', enabled: true }])}
        >
          <Plus className="h-3.5 w-3.5" />添加
        </Button>
        <Button
          size="sm"
          disabled={save.isPending || isLoading}
          onClick={() => {
            if (rules.some((r) => !r.key.trim())) {
              toast.error('响应头名称不能为空')
              return
            }
            save.mutate(rules)
          }}
        >
          {save.isPending ? '保存中…' : '保存'}
        </Button>
      </div>
    </Section>
  )
}
