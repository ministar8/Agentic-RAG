import type {
  AuthMeResponseDto,
  AuthTokenResponseDto,
  UserPublicDto,
} from './contracts';
import {
  API_BASE,
  ApiError,
  clearAccessToken,
  request,
  setAccessToken,
  setAuthMode,
  setAuthRefreshHandler,
} from './http';

let inFlightRefresh: Promise<AuthTokenResponseDto | null> | null = null;

export interface BootstrapAuthResult {
  user: UserPublicDto | null;
  authEnabled: boolean;
}

export async function registerAccount(
  username: string,
  password: string,
): Promise<AuthTokenResponseDto> {
  const data = await request<AuthTokenResponseDto>(
    '/auth/register',
    {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    },
    { retryOnUnauthorized: false },
  );
  setAccessToken(data.access_token);
  setAuthMode(true);
  return data;
}

export async function loginAccount(
  username: string,
  password: string,
): Promise<AuthTokenResponseDto> {
  const data = await request<AuthTokenResponseDto>(
    '/auth/login',
    {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    },
    { retryOnUnauthorized: false },
  );
  setAccessToken(data.access_token);
  setAuthMode(true);
  return data;
}

/**
 * 单飞（single-flight）刷新双 Token：并发 401 共用同一请求，
 * 避免多个并行接口同时拿旧 Refresh Cookie 触发服务端重放吊销。
 */
export async function refreshSession(): Promise<AuthTokenResponseDto | null> {
  if (inFlightRefresh) {
    return inFlightRefresh;
  }
  inFlightRefresh = (async () => {
    try {
      const response = await fetch(`${API_BASE}/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
      });
      if (!response.ok) {
        clearAccessToken();
        return null;
      }
      const data = (await response.json()) as AuthTokenResponseDto;
      if (!data.access_token) {
        clearAccessToken();
        return null;
      }
      setAccessToken(data.access_token);
      setAuthMode(true);
      return data;
    } catch {
      return null;
    } finally {
      inFlightRefresh = null;
    }
  })();
  return inFlightRefresh;
}

export async function logoutAccount(): Promise<void> {
  try {
    await fetch(`${API_BASE}/auth/logout`, {
      method: 'POST',
      credentials: 'include',
    });
  } finally {
    clearAccessToken();
  }
}

export async function bootstrapAuth(): Promise<BootstrapAuthResult> {
  const refreshed = await refreshSession();
  if (refreshed) {
    return { user: refreshed.user, authEnabled: true };
  }
  try {
    const me = await request<AuthMeResponseDto>('/auth/me', undefined, {
      retryOnUnauthorized: false,
    });
    setAuthMode(me.auth_enabled);
    return { user: me.user, authEnabled: me.auth_enabled };
  } catch (reason) {
    if (reason instanceof ApiError && reason.status === 401) {
      setAuthMode(true);
      return { user: null, authEnabled: true };
    }
    setAuthMode(true);
    return { user: null, authEnabled: true };
  }
}

setAuthRefreshHandler(async () => {
  const refreshed = await refreshSession();
  return refreshed !== null;
});
