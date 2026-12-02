const API_KEY_STORAGE_KEY = 'adminApiKey'
const CREDENTIAL_VIEW_KEY = 'credentialView'
const CREDENTIAL_PAGE_SIZE_KEY = 'credentialPageSize'
const PRIVACY_MODE_KEY = 'privacyMode'
const CREDENTIAL_SORT_KEY = 'credentialSort'
const CREDENTIAL_HIDDEN_STATUS_KEY = 'credentialHiddenStatuses'

export type CredentialView = 'card' | 'list'

/** 每页数量：0 视为“全部”（不分页） */
const DEFAULT_PAGE_SIZE = 12

export const storage = {
  getApiKey: () => localStorage.getItem(API_KEY_STORAGE_KEY),
  setApiKey: (key: string) => localStorage.setItem(API_KEY_STORAGE_KEY, key),
  removeApiKey: () => localStorage.removeItem(API_KEY_STORAGE_KEY),

  // 凭据列表的展示形态（卡片 / 列表），默认卡片
  getCredentialView: (): CredentialView =>
    localStorage.getItem(CREDENTIAL_VIEW_KEY) === 'list' ? 'list' : 'card',
  setCredentialView: (view: CredentialView) =>
    localStorage.setItem(CREDENTIAL_VIEW_KEY, view),

  // 凭据列表每页数量（0 = 全部），默认 12
  getCredentialPageSize: (): number => {
    const raw = localStorage.getItem(CREDENTIAL_PAGE_SIZE_KEY)
    if (raw === null) return DEFAULT_PAGE_SIZE
    const n = Number(raw)
    return Number.isInteger(n) && n >= 0 ? n : DEFAULT_PAGE_SIZE
  },
  setCredentialPageSize: (size: number) =>
    localStorage.setItem(CREDENTIAL_PAGE_SIZE_KEY, String(size)),

  // 隐私模式默认开启，沿用 Kiro-Go 的 localStorage key
  getPrivacyMode: (): boolean => {
    const raw = localStorage.getItem(PRIVACY_MODE_KEY)
    return raw === null ? true : raw === 'true'
  },
  setPrivacyMode: (enabled: boolean) =>
    localStorage.setItem(PRIVACY_MODE_KEY, String(enabled)),

  // 凭据列表排序（字段 + 方向），默认按优先级
  getCredentialSort: (): { key: string; desc: boolean } => {
    try {
      const raw = JSON.parse(localStorage.getItem(CREDENTIAL_SORT_KEY) ?? 'null')
      if (raw && typeof raw.key === 'string' && typeof raw.desc === 'boolean') return raw
    } catch {
      // 忽略损坏的存储值
    }
    return { key: 'priority', desc: false }
  },
  setCredentialSort: (key: string, desc: boolean) =>
    localStorage.setItem(CREDENTIAL_SORT_KEY, JSON.stringify({ key, desc })),

  // 凭据列表按状态隐藏
  getCredentialHiddenStatuses: (): string[] => {
    try {
      const raw = JSON.parse(localStorage.getItem(CREDENTIAL_HIDDEN_STATUS_KEY) ?? '[]')
      return Array.isArray(raw) ? raw.filter((v) => typeof v === 'string') : []
    } catch {
      return []
    }
  },
  setCredentialHiddenStatuses: (statuses: string[]) =>
    localStorage.setItem(CREDENTIAL_HIDDEN_STATUS_KEY, JSON.stringify(statuses)),
}
