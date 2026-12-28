import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  User,
  Mail,
  Phone,
  Lock,
  Eye,
  EyeOff,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { AmbientBackground } from '../components/common/AmbientBackground';

export const RegisterPage: React.FC = () => {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [phone, setPhone] = useState('');
  const [role, setRole] = useState<'USER' | 'RESEARCHER'>('USER');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPwd, setShowPwd] = useState(false);
  const [acceptTerms, setAcceptTerms] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);

    if (fullName.trim().length < 2) {
      setError('Full name must be at least 2 characters.');
      return;
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setError('Please enter a valid email address.');
      return;
    }
    if (password.length < 8 || !/[A-Z]/.test(password) || !/[a-z]/.test(password) || !/\d/.test(password)) {
      setError('Password must be 8+ chars with uppercase, lowercase, and a digit.');
      return;
    }
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }
    if (!acceptTerms) {
      setError('You must accept the Terms and Conditions.');
      return;
    }

    setLoading(true);
    const res = await register({
      full_name: fullName.trim(),
      email: email.trim(),
      phone: phone.trim() || undefined,
      password,
      confirm_password: confirmPassword,
      role,
      accept_terms: acceptTerms,
    });
    setLoading(false);

    if (!res.ok) {
      setError(res.error || 'Registration failed.');
      return;
    }
    setSuccess(true);
    setTimeout(() => navigate('/login', { replace: true }), 1800);
  };

  return (
    <div className="min-h-screen flex items-center justify-center p-4 relative overflow-hidden">
      <AmbientBackground variant="auth" />
      <div className="relative z-10 w-full max-w-xl rounded-3xl bg-white/95 backdrop-blur-md border border-white/25 shadow-[0_24px_80px_rgba(2,18,46,0.45)] p-8 md:p-10">
        <div className="flex items-center gap-3 mb-6">
          <div className="h-10 w-10 rounded-xl overflow-hidden bg-[#014BAA]/10 p-0.5 border border-[#014BAA]/20">
            <img src="/logo.png" alt="MediVision AI" className="w-full h-full object-cover rounded-[10px]" />
          </div>
          <div>
            <h1 className="text-xl font-black text-[#1A1512]">Create your account</h1>
            <p className="text-xs text-[#61554E]">Join MediVision AI as a User or Researcher</p>
          </div>
        </div>

        {error && (
          <div role="alert" className="mb-4 p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
            <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {success ? (
          <div className="p-6 rounded-2xl bg-emerald-50 border border-emerald-200 text-center space-y-2">
            <CheckCircle2 className="h-10 w-10 text-emerald-600 mx-auto" />
            <h2 className="text-base font-black text-emerald-900">Registration Successful!</h2>
            <p className="text-xs text-emerald-800">Redirecting you to the login page...</p>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-4" noValidate>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="reg-name" className="block text-xs font-bold text-[#1A1512] mb-1">Full Name</label>
                <div className="relative">
                  <User className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                  <input
                    id="reg-name"
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Dr. Jane Doe"
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                    required
                  />
                </div>
              </div>

              <div>
                <label htmlFor="reg-phone" className="block text-xs font-bold text-[#1A1512] mb-1">
                  Phone <span className="font-normal text-[#7C6E66]">(optional)</span>
                </label>
                <div className="relative">
                  <Phone className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                  <input
                    id="reg-phone"
                    type="tel"
                    value={phone}
                    onChange={(e) => setPhone(e.target.value)}
                    placeholder="+91 98765 43210"
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                  />
                </div>
              </div>
            </div>

            <div>
              <label htmlFor="reg-email" className="block text-xs font-bold text-[#1A1512] mb-1">Email Address</label>
              <div className="relative">
                <Mail className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                <input
                  id="reg-email"
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@institution.edu"
                  className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                  required
                />
              </div>
            </div>

            <div>
              <label htmlFor="reg-role" className="block text-xs font-bold text-[#1A1512] mb-1">Account Role</label>
              <select
                id="reg-role"
                value={role}
                onChange={(e) => setRole(e.target.value as 'USER' | 'RESEARCHER')}
                className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs font-semibold text-[#1A1512]"
              >
                <option value="USER">Standard User — Predictions, Profile & Personal History</option>
                <option value="RESEARCHER">Researcher — Full Analysis, Evaluation & Research Reports</option>
              </select>
              <p className="text-[10px] text-[#7C6E66] mt-1">
                Administrator accounts cannot be created via public registration.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label htmlFor="reg-pwd" className="block text-xs font-bold text-[#1A1512] mb-1">Password</label>
                <div className="relative">
                  <Lock className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                  <input
                    id="reg-pwd"
                    type={showPwd ? 'text' : 'password'}
                    autoComplete="new-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="8+ chars, A-Z, a-z, 0-9"
                    className="w-full pl-9 pr-9 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                    required
                  />
                  <button
                    type="button"
                    onClick={() => setShowPwd((v) => !v)}
                    aria-label={showPwd ? 'Hide password' : 'Show password'}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#7C6E66]"
                  >
                    {showPwd ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              <div>
                <label htmlFor="reg-confirm" className="block text-xs font-bold text-[#1A1512] mb-1">Confirm Password</label>
                <div className="relative">
                  <Lock className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
                  <input
                    id="reg-confirm"
                    type={showPwd ? 'text' : 'password'}
                    autoComplete="new-password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="Repeat password"
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
                    required
                  />
                </div>
              </div>
            </div>

            <label className="flex items-start gap-2 text-xs text-[#61554E] cursor-pointer">
              <input
                type="checkbox"
                checked={acceptTerms}
                onChange={(e) => setAcceptTerms(e.target.checked)}
                className="mt-0.5 rounded border-[#D5CBC3]"
              />
              <span>
                I acknowledge MediVision AI is an academic research platform (not a clinical diagnostic device) and agree to the Terms & Conditions.
              </span>
            </label>

            <button
              type="submit"
              disabled={loading}
              className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold shadow-md disabled:opacity-60"
            >
              {loading && <RefreshCw className="h-4 w-4 animate-spin" />}
              <span>{loading ? 'Creating account...' : 'Create Account'}</span>
            </button>
          </form>
        )}

        <p className="mt-5 text-center text-xs text-[#61554E]">
          Already registered?{' '}
          <Link to="/login" className="font-bold text-[#014BAA] hover:underline">
            Sign in
          </Link>
        </p>
      </div>
    </div>
  );
};
