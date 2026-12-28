import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { Mail, ArrowLeft, CheckCircle2, AlertCircle, RefreshCw, Info } from 'lucide-react';
import { requestPasswordReset } from '../services/authApi';
import type { ForgotPasswordResponse } from '../types/auth';
import { AmbientBackground } from '../components/common/AmbientBackground';

export const ForgotPasswordPage: React.FC = () => {
  const [email, setEmail] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ForgotPasswordResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Please enter a valid email address.');
      return;
    }
    setLoading(true);
    const res = await requestPasswordReset(email.trim());
    setLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'Could not process reset request.');
      return;
    }
    setResult(res.data);
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4 relative overflow-hidden">
      <AmbientBackground variant="auth" />
      <div className="relative z-10 w-full max-w-md rounded-3xl bg-white/95 backdrop-blur-md border border-white/25 shadow-[0_24px_80px_rgba(2,18,46,0.45)] p-8 space-y-5">
        <div>
          <h1 className="text-xl font-black text-[#1A1512]">Forgot Password</h1>
          <p className="text-xs text-[#61554E] mt-1">
            Enter your account email to generate a secure, single-use reset link.
          </p>
        </div>

        {error && (
          <div role="alert" className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {result ? (
          <div className="space-y-3">
            <div className="p-4 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-900 flex items-start gap-2">
              <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
              <span>{result.message}</span>
            </div>
            {result.configuration_note && (
              <div className="p-3 rounded-xl bg-amber-50 border border-amber-200 text-[11px] text-amber-900 flex items-start gap-2">
                <Info className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
                <div>
                  <p className="font-bold">Email Provider Notice</p>
                  <p>{result.configuration_note}</p>
                </div>
              </div>
            )}
            {result.dev_reset_token && (
              <div className="p-3 rounded-xl bg-[#FAF7F5] border border-[#EAE3DD] text-[11px] space-y-1.5">
                <p className="font-bold text-[#014BAA]">Development Mode Reset Link:</p>
                <Link
                  to={`/reset-password?token=${encodeURIComponent(result.dev_reset_token)}`}
                  className="font-mono text-[#014BAA] underline break-all"
                >
                  Open Reset Password Page →
                </Link>
              </div>
            )}
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label htmlFor="fp-email" className="block text-xs font-bold text-[#1A1512] mb-1">Email Address</label>
              <div className="relative">
                <Mail className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="fp-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@institution.edu"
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
              <span>{loading ? 'Sending...' : 'Send Reset Instructions'}</span>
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
