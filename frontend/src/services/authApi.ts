import { getApiUrl } from './api';
import type {
  AdminStatisticsResponse,
  AdminUsersListResponse,
  AuthTokenResponse,
  ForgotPasswordResponse,
  PrivateHistoryResponse,
  RegisterPayload,
  UserPublic,
  UserRole,
} from '../types/auth';

const TOKEN_STORAGE_KEY = 'medivision_access_token';

export function getStoredAccessToken(): string | null {
  try {
    return sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredAccessToken(token: string | null): void {
  try {
    if (token) {
      sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // ignore storage errors
  }
}

export function getAuthHeaders(extra?: HeadersInit): HeadersInit {
  const token = getStoredAccessToken();
  const base: Record<string, string> = {};
  if (token) {
    base['Authorization'] = `Bearer ${token}`;
  }
  return { ...base, ...(extra as Record<string, string> | undefined) };
}

async function parseError(res: Response): Promise<string> {
  try {
    const j = await res.json();
    if (typeof j.detail === 'string') return j.detail;
    if (Array.isArray(j.detail) && j.detail[0]?.msg) {
      return j.detail.map((e: { msg: string }) => e.msg).join(' • ');
    }
  } catch {
    // ignore parse failure
  }
  return `HTTP ${res.status}: ${res.statusText}`;
}

export async function authFetch(endpoint: string, init: RequestInit = {}, allowRetry = true): Promise<Response> {
  const headers = getAuthHeaders(init.headers);
  const res = await fetch(getApiUrl(endpoint), {
    ...init,
    headers,
    credentials: 'include',
  });

  if (res.status === 401 && allowRetry && !endpoint.includes('/api/auth/refresh') && !endpoint.includes('/api/auth/login')) {
    const refreshed = await refreshAccessToken();
    if (refreshed.data?.access_token) {
      setStoredAccessToken(refreshed.data.access_token);
      return fetch(getApiUrl(endpoint), {
        ...init,
        headers: getAuthHeaders(init.headers),
        credentials: 'include',
      });
    }
  }
  return res;
}

export async function registerUser(payload: RegisterPayload): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const res = await fetch(getApiUrl('/api/auth/register'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Registration failed.' };
  }
}

export async function loginUser(
  email: string,
  password: string,
  rememberMe: boolean
): Promise<{ data: AuthTokenResponse | null; error: string | null }> {
  try {
    const res = await fetch(getApiUrl('/api/auth/login'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      credentials: 'include',
      body: JSON.stringify({ email, password, remember_me: rememberMe }),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    const data: AuthTokenResponse = await res.json();
    setStoredAccessToken(data.access_token);
    return { data, error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Login failed.' };
  }
}

export async function refreshAccessToken(): Promise<{ data: AuthTokenResponse | null; error: string | null }> {
  try {
    const res = await fetch(getApiUrl('/api/auth/refresh'), {
      method: 'POST',
      credentials: 'include',
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    const data: AuthTokenResponse = await res.json();
    setStoredAccessToken(data.access_token);
    return { data, error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Refresh failed.' };
  }
}

export async function logoutUser(): Promise<void> {
  try {
    await authFetch('/api/auth/logout', { method: 'POST' }, false);
  } catch {
    // ignore network error on logout
  } finally {
    setStoredAccessToken(null);
  }
}

export async function fetchCurrentUser(): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const res = await authFetch('/api/auth/me');
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Failed to load user.' };
  }
}

export async function requestPasswordReset(email: string): Promise<{ data: ForgotPasswordResponse | null; error: string | null }> {
  try {
    const res = await fetch(getApiUrl('/api/auth/forgot-password'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email }),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Request failed.' };
  }
}

export async function confirmPasswordReset(
  token: string,
  newPassword: string,
  confirmPassword: string
): Promise<{ ok: boolean; message: string; error: string | null }> {
  try {
    const res = await fetch(getApiUrl('/api/auth/reset-password'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ token, new_password: newPassword, confirm_password: confirmPassword }),
    });
    if (!res.ok) return { ok: false, message: '', error: await parseError(res) };
    const j = await res.json();
    return { ok: true, message: j.message || 'Password reset successfully.', error: null };
  } catch (err: unknown) {
    return { ok: false, message: '', error: err instanceof Error ? err.message : 'Reset failed.' };
  }
}

export async function updateUserProfile(
  fullName: string,
  phone?: string
): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const res = await authFetch('/api/users/profile', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full_name: fullName, phone: phone || null }),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Profile update failed.' };
  }
}

export async function uploadUserAvatar(file: File): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const formData = new FormData();
    formData.append('file', file);
    const res = await authFetch('/api/users/avatar', { method: 'POST', body: formData });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Avatar upload failed.' };
  }
}

export async function changeUserPassword(
  currentPassword: string,
  newPassword: string,
  confirmPassword: string
): Promise<{ ok: boolean; error: string | null }> {
  try {
    const res = await authFetch('/api/users/change-password', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        current_password: currentPassword,
        new_password: newPassword,
        confirm_password: confirmPassword,
      }),
    });
    if (!res.ok) return { ok: false, error: await parseError(res) };
    return { ok: true, error: null };
  } catch (err: unknown) {
    return { ok: false, error: err instanceof Error ? err.message : 'Password change failed.' };
  }
}

export async function fetchMyHistory(
  modality?: string,
  limit = 50,
  skip = 0
): Promise<{ data: PrivateHistoryResponse | null; error: string | null }> {
  try {
    const params = new URLSearchParams({ limit: String(limit), skip: String(skip) });
    if (modality) params.set('modality', modality);
    const res = await authFetch(`/api/history?${params.toString()}`);
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Failed to load history.' };
  }
}

export async function deleteMyHistory(id: string): Promise<{ ok: boolean; error: string | null }> {
  try {
    const res = await authFetch(`/api/history/${id}`, { method: 'DELETE' });
    if (!res.ok) return { ok: false, error: await parseError(res) };
    return { ok: true, error: null };
  } catch (err: unknown) {
    return { ok: false, error: err instanceof Error ? err.message : 'Failed to delete record.' };
  }
}

export async function fetchAdminUsers(params: {
  search?: string;
  role?: string;
  is_active?: string;
  page?: number;
  page_size?: number;
}): Promise<{ data: AdminUsersListResponse | null; error: string | null }> {
  try {
    const qs = new URLSearchParams();
    if (params.search) qs.set('search', params.search);
    if (params.role) qs.set('role', params.role);
    if (params.is_active === 'true' || params.is_active === 'false') qs.set('is_active', params.is_active);
    qs.set('page', String(params.page ?? 1));
    qs.set('page_size', String(params.page_size ?? 10));
    const res = await authFetch(`/api/admin/users?${qs.toString()}`);
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Failed to load users.' };
  }
}

export async function fetchAdminStatistics(): Promise<{ data: AdminStatisticsResponse | null; error: string | null }> {
  try {
    const res = await authFetch('/api/admin/statistics');
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Failed to load admin stats.' };
  }
}

export async function updateAdminUserRole(
  userId: string,
  role: UserRole
): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const res = await authFetch(`/api/admin/users/${userId}/role`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role }),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Role update failed.' };
  }
}

export async function updateAdminUserStatus(
  userId: string,
  isActive: boolean
): Promise<{ data: UserPublic | null; error: string | null }> {
  try {
    const res = await authFetch(`/api/admin/users/${userId}/status`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_active: isActive }),
    });
    if (!res.ok) return { data: null, error: await parseError(res) };
    return { data: await res.json(), error: null };
  } catch (err: unknown) {
    return { data: null, error: err instanceof Error ? err.message : 'Status update failed.' };
  }
}
