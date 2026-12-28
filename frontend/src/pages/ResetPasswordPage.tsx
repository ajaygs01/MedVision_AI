import React, { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { Lock, CheckCircle2, AlertCircle, RefreshCw, ArrowLeft } from 'lucide-react';
import { confirmPasswordReset } from '../services/authApi';
import { AmbientBackground } from '../components/common/AmbientBackground';

export const ResetPasswordPage: React.FC = () => {
  const [params] = useSearchParams();
  const initialToken = params.get('token') || '';

  const [token, setToken] = useState(initialToken);
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!token.trim()) {
      setError('Reset token is required.');
      return;
    }
    if (newPassword.length < 8 || !/[A-Z]/.test(newPassword) || !/[a-z]/.test(newPassword) || !/\d/.test(newPassword)) {
      setError('Password must be 8+ chars with uppercase, lowercase, and a digit.');
      return;
    }
    if (newPassword !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }
    setLoading(true);
    const res = await confirmPasswordReset(token.trim(), newPassword, confirmPassword);
    setLoading(false);
    if (!res.ok) {
      setError(res.error || 'Could not reset password.');
      return;
    }
    setSuccess(res.message);
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4 relative overflow-hidden">
      <AmbientBackground variant="auth" />
      <div className="relative z-10 w-full max-w-md rounded-3xl bg-white/95 backdrop-blur-md border border-white/25 shadow-[0_24px_80px_rgba(2,18,46,0.45)] p-8 space-y-5">
        <div>
          <h1 className="text-xl font-black text-[#1A1512]">Reset Password</h1>
          <p className="text-xs text-[#61554E] mt-1">Choose a strong new password for your account.</p>
        </div>

        {error && (
          <div role="alert" className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {success ? (
          <div className="space-y-4 text-center">
            <div className="p-5 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-900 space-y-2">
              <CheckCircle2 className="h-8 w-8 text-emerald-600 mx-auto" />
              <p className="font-bold">{success}</p>
            </div>
            <Link
              to="/login"
              className="inline-flex items-center justify-center w-full py-2.5 rounded-xl bg-[#014BAA] text-white text-xs font-bold"
            >
              Proceed to Sign In
            </Link>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4">
            {!initialToken && (
              <div>
                <label htmlFor="rp-token" className="block text-xs font-bold text-[#1A1512] mb-1">Reset Token</label>
                <input
                  id="rp-token"
                  type="text"
                  value={token}
                  onChange={(e) => setToken(e.target.value)}
                  className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs font-mono"
                  required
                />
              </div>
            )}
            <div>
              <label htmlFor="rp-new" className="block text-xs font-bold text-[#1A1512] mb-1">New Password</label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="rp-new"
                  type="password"
                  autoComplete="new-password"
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  placeholder="8+ chars, A-Z, a-z, 0-9"
                  className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                  required
                />
              </div>
            </div>
            <div>
              <label htmlFor="rp-confirm" className="block text-xs font-bold text-[#1A1512] mb-1">Confirm New Password</label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="rp-confirm"
                  type="password"
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                  required
                />
              </div>
            </div>
            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-60"
            >
              {loading && <RefreshCw className="h-4 w-4 animate-spin" />}
              <span>{loading ? 'Updating...' : 'Reset Password'}</span>
            </button>
          </form>
        )}

        <Link to="/login" className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#014BAA] hover:underline">
          <ArrowLeft className="h-3.5 w-3.5" /> Back to Sign In
        </Link>
      </div>
    </div>
  );
};
