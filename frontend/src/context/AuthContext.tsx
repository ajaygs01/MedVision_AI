import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import {
  fetchCurrentUser,
  getStoredAccessToken,
  loginUser,
  logoutUser,
  refreshAccessToken,
  registerUser,
  setStoredAccessToken,
} from '../services/authApi';
import type { RegisterPayload, UserPublic, UserRole } from '../types/auth';

interface AuthContextValue {
  user: UserPublic | null;
  loading: boolean;
  isAuthenticated: boolean;
  login: (email: string, password: string, rememberMe: boolean) => Promise<{ ok: boolean; error: string | null; user?: UserPublic }>;
  register: (payload: RegisterPayload) => Promise<{ ok: boolean; error: string | null }>;
  logout: () => Promise<void>;
  setUser: (u: UserPublic | null) => void;
  refreshUser: () => Promise<void>;
  hasRole: (...roles: UserRole[]) => boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<UserPublic | null>(null);
  const [loading, setLoading] = useState(true);

  const bootstrap = useCallback(async () => {
    try {
      const existing = getStoredAccessToken();
      if (existing) {
        const me = await fetchCurrentUser();
        if (me.data) {
          setUser(me.data);
          setLoading(false);
          return;
        }
      }
      const ref = await refreshAccessToken();
      if (ref.data?.user) {
        setUser(ref.data.user);
      } else {
        setStoredAccessToken(null);
        setUser(null);
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    bootstrap();
  }, [bootstrap]);

  const login = useCallback(async (email: string, password: string, rememberMe: boolean) => {
    const res = await loginUser(email, password, rememberMe);
    if (res.error || !res.data) {
      return { ok: false, error: res.error || 'Login failed.' };
    }
    setUser(res.data.user);
    return { ok: true, error: null, user: res.data.user };
  }, []);

  const register = useCallback(async (payload: RegisterPayload) => {
    const res = await registerUser(payload);
    if (res.error || !res.data) {
      return { ok: false, error: res.error || 'Registration failed.' };
    }
    return { ok: true, error: null };
  }, []);

  const logout = useCallback(async () => {
    await logoutUser();
    setUser(null);
  }, []);

  const refreshUser = useCallback(async () => {
    const me = await fetchCurrentUser();
    if (me.data) setUser(me.data);
  }, []);

  const hasRole = useCallback(
    (...roles: UserRole[]) => Boolean(user && roles.includes(user.role)),
    [user]
  );

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        isAuthenticated: Boolean(user),
        login,
        register,
        logout,
        setUser,
        refreshUser,
        hasRole,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
