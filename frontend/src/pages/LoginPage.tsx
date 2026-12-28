import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { Eye, EyeOff, Lock, Mail, ArrowRight, AlertCircle, ShieldCheck, RefreshCw } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export const LoginPage: React.FC = () => {
  const { login } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname || '/';

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!email.trim() || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Please enter a valid email address.');
      return;
    }
    if (!password) {
      setError('Please enter your password.');
      return;
    }
    setLoading(true);
    const res = await login(email.trim(), password, rememberMe);
    setLoading(false);
    if (!res.ok) {
      setError(res.error || 'Invalid email or password.');
      return;
    }
    navigate(res.user?.role === 'ADMIN' && from === '/' ? '/admin' : from, { replace: true });
  };

  return (
    <div className="min-h-screen bg-[#F8F3F0] flex items-center justify-center p-4 relative overflow-hidden">
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute -top-24 -right-24 w-96 h-96 rounded-full bg-[#014BAA]/12 blur-[120px]" />
        <div className="absolute -bottom-24 -left-24 w-96 h-96 rounded-full bg-[#1E6BEB]/10 blur-[120px]" />
      </div>

      <div className="relative z-10 w-full max-w-4xl grid grid-cols-1 md:grid-cols-2 rounded-3xl overflow-hidden shadow-2xl border border-[#EAE3DD] bg-white">
        {/* Left Brand Panel */}
        <div className="hidden md:flex flex-col justify-between p-10 bg-gradient-to-br from-[#014BAA] via-[#013C88] to-[#01285E] text-[#F8F3F0]">
          <div className="flex items-center gap-3">
            <div className="h-11 w-11 rounded-xl overflow-hidden bg-white/10 p-0.5 border border-white/25">
              <img src="/logo.png" alt="MediVision AI" className="w-full h-full object-cover rounded-[10px]" />
            </div>
            <div>
              <h1 className="text-lg font-black tracking-tight">MediVision AI</h1>
              <p className="text-[10px] uppercase tracking-widest text-white/70">Clinical Research Platform</p>
            </div>
          </div>

          <div className="space-y-4">
            <h2 className="text-2xl font-black leading-tight">
              Multi-Disease Medical AI, Secured for Research.
            </h2>
            <p className="text-xs text-white/80 leading-relaxed">
              Access Chest X-ray, Brain MRI 3D U-Net, Skin Lesion, YOLO Localization, Clinical Risk Prediction, Explainable AI, and grounded PubMed RAG workflows under role-based protection.
            </p>
            <div className="flex items-center gap-2 text-[11px] text-emerald-200 font-semibold">
              <ShieldCheck className="h-4 w-4 shrink-0" />
              <span>bcrypt hashing • Short-lived JWT • Rotated HTTP-only refresh cookies</span>
            </div>
          </div>

          <p className="text-[10px] text-white/60">
            Academic research prototype • Not for standalone clinical diagnosis
          </p>
        </div>

        {/* Right Form Panel */}
        <div className="p-8 md:p-10 flex flex-col justify-center">
          <div className="mb-6">
            <h2 className="text-2xl font-black text-[#1A1512]">Welcome back</h2>
            <p className="text-xs text-[#61554E] mt-1">Sign in to your MediVision AI account</p>
          </div>

          {error && (
            <div role="alert" className="mb-4 p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            <div>
              <label htmlFor="login-email" className="block text-xs font-bold text-[#1A1512] mb-1.5">
                Email Address
              </label>
              <div className="relative">
                <Mail className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="login-email"
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="researcher@institution.edu"
                  className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs text-[#1A1512] focus:outline-none focus:ring-2 focus:ring-[#014BAA]/30 focus:border-[#014BAA]"
                  required
                />
              </div>
            </div>

            <div>
              <label htmlFor="login-password" className="block text-xs font-bold text-[#1A1512] mb-1.5">
                Password
              </label>
              <div className="relative">
                <Lock className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="login-password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="current-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full pl-9 pr-10 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs text-[#1A1512] focus:outline-none focus:ring-2 focus:ring-[#014BAA]/30 focus:border-[#014BAA]"
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((v) => !v)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-[#7C6E66] hover:text-[#014BAA]"
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between text-xs">
              <label className="inline-flex items-center gap-2 text-[#61554E] cursor-pointer">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="rounded border-[#D5CBC3] text-[#014BAA] focus:ring-[#014BAA]/30"
                />
                <span>Remember me (30 days)</span>
              </label>
              <Link to="/forgot-password" className="font-semibold text-[#014BAA] hover:underline">
                Forgot password?
              </Link>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold shadow-md shadow-[#014BAA]/20 transition-all disabled:opacity-60"
            >
              {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <ArrowRight className="h-4 w-4" />}
              <span>{loading ? 'Signing in...' : 'Sign In'}</span>
            </button>
          </form>

          <p className="mt-6 text-center text-xs text-[#61554E]">
            Don&apos;t have an account?{' '}
            <Link to="/register" className="font-bold text-[#014BAA] hover:underline">
              Create account
            </Link>
          </p>
        </div>
      </div>
    </div>
  );
};
