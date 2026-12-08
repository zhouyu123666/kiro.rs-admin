import axios from 'axios'
import { storage } from '@/lib/storage'

const api = axios.create({
  baseURL: '/api/admin',
  timeout: 15000,
  headers: { 'Content-Type': 'application/json' },
})

api.interceptors.request.use((config) => {
  const apiKey = storage.getApiKey()
  if (apiKey) {
    config.headers['x-api-key'] = apiKey
  }
  return config
})

export interface SelfHealConfig {
  suspendedDetectionEnabled: boolean
  suspendedBanKeywords: string[]
  enabled: boolean
  minIntervalSecs: number
  maxConsecutiveRounds: number
  /** 只读：所有凭据当前最大连续自愈轮数 */
  consecutiveRounds: number
  /** 只读：累计自愈次数 */
  totalCount: number
}

export type SelfHealPatch = Partial<
  Pick<SelfHealConfig,
    'suspendedDetectionEnabled' | 'suspendedBanKeywords' | 'enabled' | 'minIntervalSecs' | 'maxConsecutiveRounds'>
>

export interface ModelApiRetryConfig {
  enabled: boolean
}

export interface UpstreamTimeoutsConfig {
  connectTimeoutSecs: number
  readTimeoutSecs: number
  /** 0 = 不限 */
  totalTimeoutSecs: number
}

export interface SessionAffinityConfig {
  enabled: boolean
  ttlSecs: number
  hits: number
  misses: number
  activeBindings: number
}

export interface AccountThrottleFullConfig {
  failover: boolean
  cooldownSecs: number
  rateLimitCooldownSecs: number
  minHits: number
  retryDelayMs: number
  hitWindowSecs: number
}

export interface CacheMeteringStats {
  hits: number
  misses: number
  missNoEntry: number
  missExpired: number
  missEvicted: number
  missNoBreakpoint: number
  evictedTotal: number
  expiredTotal: number
  tombstoneClears: number
}

export interface CacheMeteringConfig {
  enabled: boolean
  capacity: number
  entries: number
  persistEnabled: boolean
  missDiagnostics: boolean
  stats: CacheMeteringStats
}

export interface CustomHeaderRule {
  key: string
  value: string
  enabled: boolean
}

async function getJson<T>(path: string): Promise<T> {
  const { data } = await api.get<T>(path)
  return data
}

async function putJson<T>(path: string, body: unknown): Promise<T> {
  const { data } = await api.put<T>(path, body)
  return data
}

export const getSelfHealConfig = () => getJson<SelfHealConfig>('/config/self-heal')
export const setSelfHealConfig = (patch: SelfHealPatch) =>
  putJson<SelfHealConfig>('/config/self-heal', patch)

export const getModelApiRetryConfig = () => getJson<ModelApiRetryConfig>('/config/model-api-retry')
export const setModelApiRetryConfig = (body: ModelApiRetryConfig) =>
  putJson<ModelApiRetryConfig>('/config/model-api-retry', body)

export const getUpstreamTimeoutsConfig = () =>
  getJson<UpstreamTimeoutsConfig>('/config/upstream-timeouts')
export const setUpstreamTimeoutsConfig = (patch: Partial<UpstreamTimeoutsConfig>) =>
  putJson<UpstreamTimeoutsConfig>('/config/upstream-timeouts', patch)

export const getSessionAffinityConfig = () =>
  getJson<SessionAffinityConfig>('/config/session-affinity')
export const setSessionAffinityConfig = (patch: Partial<Pick<SessionAffinityConfig, 'enabled' | 'ttlSecs'>>) =>
  putJson<SessionAffinityConfig>('/config/session-affinity', patch)

export const getAccountThrottleFullConfig = () =>
  getJson<AccountThrottleFullConfig>('/config/account-throttle')
export const setAccountThrottleFullConfig = (patch: Partial<AccountThrottleFullConfig>) =>
  putJson<AccountThrottleFullConfig>('/config/account-throttle', patch)

export const getCacheMeteringConfig = () => getJson<CacheMeteringConfig>('/config/cache-metering')
export const setCacheMeteringConfig = (body: { enabled: boolean }) =>
  putJson<CacheMeteringConfig>('/config/cache-metering', body)

export const getCustomHeaders = () =>
  getJson<{ headers: CustomHeaderRule[] }>('/config/custom-headers')
export const setCustomHeaders = (headers: CustomHeaderRule[]) =>
  putJson<{ headers: CustomHeaderRule[] }>('/config/custom-headers', { headers })
