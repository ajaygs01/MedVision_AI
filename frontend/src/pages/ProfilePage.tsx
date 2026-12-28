import React, { useRef, useState } from 'react';
import {
  Camera,
  User,
  Mail,
  Phone,
  Shield,
  Calendar,
  Save,
  Lock,
  LogOut,
  CheckCircle2,
  AlertCircle,
  ArrowLeft,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { changeUserPassword, updateUserProfile, uploadUserAvatar } from '../services/authApi';

interface ProfilePageProps {
  onBack?: () => void;
}

export const ProfilePage: React.FC<ProfilePageProps> = ({ onBack }) => {
  const { user, setUser, logout } = useAuth();
  const fileRef = useRef<HTMLInputElement>(null);

  const [fullName, setFullName] = useState(user?.full_name || '');
  const [phone, setPhone] = useState(user?.phone || '');
  const [saving, setSaving] = useState(false);
  const [avatarBusy, setAvatarBusy] = useState(false);
  const [profileMsg, setProfileMsg] = useState<string | null>(null);
  const [profileErr, setProfileErr] = useState<string | null>(null);

  const [curPwd, setCurPwd] = useState('');
  const [newPwd, setNewPwd] = useState('');
  const [confirmPwd, setConfirmPwd] = useState('');
  const [pwdBusy, setPwdBusy] = useState(false);
  const [pwdMsg, setPwdMsg] = useState<string | null>(null);
  const [pwdErr, setPwdErr] = useState<string | null>(null);

  if (!user) return null;

  const handleAvatar = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setAvatarBusy(true);
    setProfileErr(null);
    setProfileMsg(null);
    const res = await uploadUserAvatar(file);
    setAvatarBusy(false);
    if (res.error || !res.data) {
      setProfileErr(res.error || 'Avatar upload failed.');
      return;
    }
    setUser(res.data);
    setProfileMsg('Profile picture updated.');
  };

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setProfileErr(null);
    setProfileMsg(null);
    const res = await updateUserProfile(fullName, phone);
    setSaving(false);
    if (res.error || !res.data) {
      setProfileErr(res.error || 'Failed to save profile.');
      return;
    }
    setUser(res.data);
    setProfileMsg('Profile information saved.');
  };

  const handleChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setPwdErr(null);
    setPwdMsg(null);
    if (newPwd !== confirmPwd) {
      setPwdErr('New passwords do not match.');
      return;
    }
    setPwdBusy(true);
    const res = await changeUserPassword(curPwd, newPwd, confirmPwd);
    setPwdBusy(false);
    if (!res.ok) {
      setPwdErr(res.error || 'Password change failed.');
      return;
    }
    setCurPwd('');
    setNewPwd('');
    setConfirmPwd('');
    setPwdMsg('Password changed successfully.');
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="relative group">
            <div className="h-20 w-20 rounded-2xl overflow-hidden bg-[#014BAA]/10 border-2 border-[#014BAA]/20 flex items-center justify-center text-[#014BAA] font-black text-2xl">
              {user.avatar_url ? (
                <img src={user.avatar_url} alt={user.full_name} className="w-full h-full object-cover" />
              ) : (
                user.full_name.slice(0, 1).toUpperCase()
              )}
            </div>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              disabled={avatarBusy}
              aria-label="Upload profile picture"
              className="absolute -bottom-1.5 -right-1.5 p-1.5 rounded-lg bg-[#014BAA] hover:bg-[#01357A] text-white shadow-md"
            >
              <Camera className="h-3.5 w-3.5" />
            </button>
            <input ref={fileRef} type="file" accept="image/png,image/jpeg,image/webp" className="hidden" onChange={handleAvatar} />
          </div>
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="text-xl font-black text-[#1A1512]">{user.full_name}</h2>
              <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20">
                {user.role}
              </span>
            </div>
            <p className="text-xs text-[#61554E] flex items-center gap-1.5 mt-1">
              <Mail className="h-3.5 w-3.5" /> {user.email}
            </p>
            <p className="text-[11px] text-[#7C6E66] flex items-center gap-1.5 mt-0.5">
              <Calendar className="h-3.5 w-3.5" /> Joined: {user.created_at ? new Date(user.created_at).toLocaleDateString() : '—'}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {onBack && (
            <button
              onClick={onBack}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#F8F3F0] hover:bg-[#EAE3DD] text-xs font-bold border border-[#EAE3DD]"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Dashboard
            </button>
          )}
          <button
            onClick={logout}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-rose-50 hover:bg-rose-100 text-rose-700 text-xs font-bold border border-rose-200"
          >
            <LogOut className="h-3.5 w-3.5" /> Sign Out
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Edit Profile */}
        <form onSubmit={handleSaveProfile} className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-[#1A1512] flex items-center gap-2">
            <User className="h-4 w-4 text-[#014BAA]" /> Personal Information
          </h3>
          {profileMsg && (
            <div className="p-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-800 flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4" /> {profileMsg}
            </div>
          )}
          {profileErr && (
            <div className="p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="h-4 w-4" /> {profileErr}
            </div>
          )}
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">Full Name</label>
            <input
              type="text"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
              required
            />
          </div>
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">Phone Number</label>
            <div className="relative">
              <Phone className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
              <input
                type="tel"
                value={phone}
                onChange={(e) => setPhone(e.target.value)}
                className="w-full pl-9 pr-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
              />
            </div>
          </div>
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">Account Role</label>
            <div className="flex items-center gap-2 px-3 py-2.5 rounded-xl border border-[#EAE3DD] bg-[#F8F3F0] text-xs font-mono text-[#61554E]">
              <Shield className="h-4 w-4 text-[#014BAA]" /> {user.role} (managed by administrators)
            </div>
          </div>
          <button
            type="submit"
            disabled={saving}
            className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-60"
          >
            <Save className="h-4 w-4" /> {saving ? 'Saving...' : 'Save Changes'}
          </button>
        </form>

        {/* Change Password */}
        <form onSubmit={handleChangePassword} className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-[#1A1512] flex items-center gap-2">
            <Lock className="h-4 w-4 text-[#014BAA]" /> Change Password
          </h3>
          {pwdMsg && (
            <div className="p-2.5 rounded-xl bg-emerald-50 border border-emerald-200 text-xs text-emerald-800 flex items-center gap-2">
              <CheckCircle2 className="h-4 w-4" /> {pwdMsg}
            </div>
          )}
          {pwdErr && (
            <div className="p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="h-4 w-4" /> {pwdErr}
            </div>
          )}
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">Current Password</label>
            <input
              type="password"
              value={curPwd}
              onChange={(e) => setCurPwd(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
              required
            />
          </div>
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">New Password</label>
            <input
              type="password"
              value={newPwd}
              onChange={(e) => setNewPwd(e.target.value)}
              placeholder="8+ chars, A-Z, a-z, 0-9"
              className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
              required
            />
          </div>
          <div>
            <label className="block text-xs font-bold text-[#1A1512] mb-1">Confirm New Password</label>
            <input
              type="password"
              value={confirmPwd}
              onChange={(e) => setConfirmPwd(e.target.value)}
              className="w-full px-3 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
              required
            />
          </div>
          <button
            type="submit"
            disabled={pwdBusy}
            className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-60"
          >
            <Lock className="h-4 w-4" /> {pwdBusy ? 'Updating...' : 'Update Password'}
          </button>
        </form>
      </div>
    </div>
  );
};
