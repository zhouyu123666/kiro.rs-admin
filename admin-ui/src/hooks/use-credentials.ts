import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  getCredentials,
  setCredentialDisabled,
  setCredentialPriority,
  resetCredentialFailure,
  forceRefreshToken,
  clearThrottle,
  getCredentialBalance,
  getCredentialModels,
  addCredential,
  deleteCredential,
  updateCredential,
  updateRefreshToken,
  getLoadBalancingMode,
  setLoadBalancingMode,
  setLoadBalancingConfig,
  getProxyFailoverConfig,
  setProxyFailoverConfig,
  rotateCredentialProxies,
  auditSuspendedCredentials,
  getAccountThrottleConfig,
  setAccountThrottleConfig,
  getQuotaResetRecoveryConfig,
  setQuotaResetRecoveryConfig,
  getToolCompatibilityMode,
  setToolCompatibilityMode,
  getRetryPolicy,
  setRetryPolicy,
  getLogGovernanceConfig,
  setLogGovernanceConfig,
  resetSuccessCount,
  resetAllSuccessCount,
} from '@/api/credentials'
import type { AddCredentialRequest, UpdateCredentialRequest, UpdateRefreshTokenRequest } from '@/types/api'

// 查询凭据列表
export function useCredentials() {
  return useQuery({
    queryKey: ['credentials'],
    queryFn: getCredentials,
    refetchInterval: 30000, // 每 30 秒刷新一次
  })
}

// 查询凭据余额
export function useCredentialBalance(id: number | null) {
  return useQuery({
    queryKey: ['credential-balance', id],
    queryFn: () => getCredentialBalance(id!),
    enabled: id !== null,
    retry: false, // 余额查询失败时不重试（避免重复请求被封禁的账号）
  })
}

// 查询凭据当前可用的模型列表（按需实时查询上游）
export function useCredentialModels(id: number | null) {
  return useQuery({
    queryKey: ['credential-models', id],
    queryFn: () => getCredentialModels(id!),
    enabled: id !== null,
    retry: false, // 失败不重试，避免对被封禁/异常账号反复请求
  })
}

// 设置禁用状态
export function useSetDisabled() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, disabled }: { id: number; disabled: boolean }) =>
      setCredentialDisabled(id, disabled),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 设置优先级
export function useSetPriority() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, priority }: { id: number; priority: number }) =>
      setCredentialPriority(id, priority),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 重置失败计数
export function useResetFailure() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: number) => resetCredentialFailure(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 强制刷新 Token
export function useForceRefreshToken() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: number) => forceRefreshToken(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 解除账号级风控冷却
export function useClearThrottle() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: number) => clearThrottle(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 添加新凭据
export function useAddCredential() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (req: AddCredentialRequest) => addCredential(req),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 删除凭据
export function useDeleteCredential() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: number) => deleteCredential(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 重置单个凭据的成功次数
export function useResetSuccessCount() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: number) => resetSuccessCount(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 重置所有凭据的成功次数
export function useResetAllSuccessCount() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => resetAllSuccessCount(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 更新已禁用凭据的 refreshToken
export function useUpdateRefreshToken() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, req }: { id: number; req: UpdateRefreshTokenRequest }) =>
      updateRefreshToken(id, req),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 更新凭据可编辑字段
export function useUpdateCredential() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({ id, req }: { id: number; req: UpdateCredentialRequest }) =>
      updateCredential(id, req),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 获取负载均衡模式
export function useLoadBalancingMode() {
  return useQuery({
    queryKey: ['loadBalancingMode'],
    queryFn: getLoadBalancingMode,
  })
}

// 设置负载均衡模式
export function useSetLoadBalancingMode() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setLoadBalancingMode,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['loadBalancingMode'] })
    },
  })
}

// 设置负载均衡配置（模式 / 优先级反转）
export function useSetLoadBalancingConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setLoadBalancingConfig,
    onSuccess: (data) => {
      queryClient.setQueryData(['loadBalancingMode'], data)
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 代理故障转移配置
export function useProxyFailoverConfig() {
  return useQuery({
    queryKey: ['proxyFailoverConfig'],
    queryFn: getProxyFailoverConfig,
  })
}

export function useSetProxyFailoverConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setProxyFailoverConfig,
    onSuccess: (data) => {
      queryClient.setQueryData(['proxyFailoverConfig'], data)
    },
  })
}

// 立即轮换凭据代理
export function useRotateCredentialProxies() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: rotateCredentialProxies,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
      queryClient.invalidateQueries({ queryKey: ['proxy-pool'] })
    },
  })
}

// 用历史日志排查封号
export function useAuditSuspendedCredentials() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: auditSuspendedCredentials,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 获取账号级风控故障转移配置
export function useAccountThrottleConfig() {
  return useQuery({
    queryKey: ['accountThrottleConfig'],
    queryFn: getAccountThrottleConfig,
  })
}

// 更新账号级风控故障转移配置
export function useSetAccountThrottleConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setAccountThrottleConfig,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['accountThrottleConfig'] })
    },
  })
}

// 获取月度额度重置后自动恢复配置
export function useQuotaResetRecoveryConfig() {
  return useQuery({
    queryKey: ['quotaResetRecoveryConfig'],
    queryFn: getQuotaResetRecoveryConfig,
  })
}

// 更新月度额度重置后自动恢复配置
export function useSetQuotaResetRecoveryConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setQuotaResetRecoveryConfig,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['quotaResetRecoveryConfig'] })
    },
  })
}

// 获取工具兼容模式
export function useToolCompatibilityMode() {
  return useQuery({
    queryKey: ['toolCompatibilityMode'],
    queryFn: getToolCompatibilityMode,
  })
}

// 热切换工具兼容模式
export function useSetToolCompatibilityMode() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setToolCompatibilityMode,
    onSuccess: (data) => {
      queryClient.setQueryData(['toolCompatibilityMode'], data)
    },
  })
}

// 获取普通 429 重试策略
export function useRetryPolicy() {
  return useQuery({
    queryKey: ['retryPolicy'],
    queryFn: getRetryPolicy,
  })
}

// 更新普通 429 重试策略
export function useSetRetryPolicy() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setRetryPolicy,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['retryPolicy'] })
      queryClient.invalidateQueries({ queryKey: ['credentials'] })
    },
  })
}

// 获取日志治理配置
export function useLogGovernanceConfig() {
  return useQuery({
    queryKey: ['logGovernanceConfig'],
    queryFn: getLogGovernanceConfig,
  })
}

// 更新日志治理配置
export function useSetLogGovernanceConfig() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: setLogGovernanceConfig,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['logGovernanceConfig'] })
    },
  })
}
