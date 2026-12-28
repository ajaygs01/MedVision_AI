import React from 'react';
import { Navigate, useLocation } from 'react-router-dom';
import { ShieldAlert } from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import type { UserRole } from '../../types/auth';

interface ProtectedRouteProps {
  children: React.ReactNode;
  allowedRoles?: UserRole[];
}

export const ProtectedRoute: React.FC<ProtectedRouteProps> = ({ children, allowedRoles }) => {
  const { user, loading, isAuthenticated } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#F8F3F0] text-[#014BAA]">
        <div className="flex flex-col items-center gap-3">
          <div className="w-10 h-10 rounded-full border-4 border-[#014BAA]/20 border-t-[#014BAA] animate-spin" />
          <p className="text-xs font-bold tracking-wide uppercase">Verifying Session...</p>
        </div>
      </div>
    );
  }

  if (!isAuthenticated || !user) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  if (allowedRoles && !allowedRoles.includes(user.role)) {
    return (
      <div className="min-h-[60vh] flex items-center justify-center p-6">
        <div className="max-w-md w-full rounded-2xl border border-rose-200 bg-white p-8 text-center shadow-sm space-y-3">
          <ShieldAlert className="h-10 w-10 text-rose-600 mx-auto" />
          <h2 className="text-lg font-black text-[#1A1512]">Access Restricted</h2>
          <p className="text-xs text-[#61554E]">
            Your current role (<strong className="font-mono">{user.role}</strong>) does not have permission to view this page. Required: <strong>{allowedRoles.join(', ')}</strong>.
          </p>
        </div>
      </div>
    );
  }

  return <>{children}</>;
};
