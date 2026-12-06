export const API_BASE = '/api';

const USER_ID_KEY = 'agentic-rag-user-id';

let accessToken: string | null = null;
let authEnabled = true;
let refreshHandler: (() => Promise<boolean>) | null = null;
const authExpiredListeners = new Set<() => void>();

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export function getAccessToken(): string | null {
  return accessToken;
}

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

export function clearAccessToken(): void {
  accessToken = null;
}

export function setAuthMode(enabled: boolean): void {
  authEnabled = enabled;
}

export function setAuthRefreshHandler(handler: () => Promise<boolean>): void {
  refreshHandler = handler;
}

export function onAuthExpired(listener: () => void): () => void {
  authExpiredListeners.add(listener);
  return () => {
    authExpiredListeners.delete(listener);
  };
}

export function notifyAuthExpired(): void {
  accessToken = null;
  for (const listener of authExpiredListeners) {
    listener();
  }
}

/**
 * 本地无登录调试模式（`AUTH_ENABLED=false`）使用的浏览器演示用户标识。
 */
export function getUserId(): string {
  try {
    const existing = window.localStorage.getItem(USER_ID_KEY);
    if (existing && /^[A-Za-z0-9._:@+-]{1,64}$/.test(existing)) return existing;
    const created =
      typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `demo-${Date.now().toString(36)}`;
    window.localStorage.setItem(USER_ID_KEY, created);
    return created;
  } catch {
    return 'demo';
  }
}

export function apiHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (!headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }
  if (accessToken) {
    headers.set('Authorization', `Bearer ${accessToken}`);
  } else if (!authEnabled) {
    headers.set('X-User-Id', getUserId());
  }
  return headers;
}

export function readErrorMessage(payload: unknown): string | null {
  if (!payload || typeof payload !== 'object') return null;
  const record = payload as Record<string, unknown>;
  if (typeof record.message === 'string' && record.message) return record.message;
  if (typeof record.detail === 'string' && record.detail) return record.detail;
  return null;
}

export async function fetchWithAuth(
  path: string,
  init?: RequestInit,
  options?: { retryOnUnauthorized?: boolean },
): Promise<Response> {
  const shouldRetry = options?.retryOnUnauthorized ?? true;
  const run = () =>
    fetch(`${API_BASE}${path}`, {
      ...init,
      credentials: 'include',
      headers: apiHeaders(init?.headers),
    });

  let response = await run();
  if (response.status === 401 && shouldRetry && refreshHandler) {
    const refreshed = await refreshHandler();
    if (refreshed) {
      response = await run();
      if (response.status === 401) {
        notifyAuthExpired();
      }
    } else {
      notifyAuthExpired();
    }
  }
  return response;
}

export async function request<T>(
  path: string,
  init?: RequestInit,
  options?: { retryOnUnauthorized?: boolean },
): Promise<T> {
  const response = await fetchWithAuth(path, init, options);
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new ApiError(
      readErrorMessage(error) ?? `请求失败（${response.status}）`,
      response.status,
    );
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return response.json() as Promise<T>;
}
