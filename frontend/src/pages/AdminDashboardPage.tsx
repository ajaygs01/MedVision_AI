import React, { useCallback, useEffect, useState } from 'react';
import {
  ShieldCheck,
  Users,
  Activity,
  FlaskConical,
  RefreshCw,
  Search,
  ChevronLeft,
  ChevronRight,
  AlertCircle,
} from 'lucide-react';
import {
  fetchAdminStatistics,
  fetchAdminUsers,
  updateAdminUserRole,
  updateAdminUserStatus,
} from '../services/authApi';
import type { AdminStatisticsResponse, UserPublic, UserRole } from '../types/auth';

export const AdminDashboardPage: React.FC = () => {
  const [stats, setStats] = useState<AdminStatisticsResponse | null>(null);
  const [users, setUsers] = useState<UserPublic[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const pageSize = 10;

  const loadAll = useCallback(async (p: number, s: string, r: string, st: string) => {
    setLoading(true);
    setError(null);
    const [sRes, uRes] = await Promise.all([
      fetchAdminStatistics(),
      fetchAdminUsers({ search: s, role: r, is_active: st, page: p, page_size: pageSize }),
    ]);
    setLoading(false);
    if (sRes.data) setStats(sRes.data);
    if (uRes.data) {
      setUsers(uRes.data.users);
      setTotal(uRes.data.total);
    } else if (uRes.error) {
      setError(uRes.error);
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([
      fetchAdminStatistics(),
      fetchAdminUsers({ search, role: roleFilter, is_active: statusFilter, page, page_size: pageSize }),
    ]).then(([sRes, uRes]) => {
      if (!active) return;
      if (sRes.data) setStats(sRes.data);
      if (uRes.data) {
        setUsers(uRes.data.users);
        setTotal(uRes.data.total);
      } else if (uRes.error) {
        setError(uRes.error);
      }
      setLoading(false);
    });
    return () => { active = false; };
  }, [page, search, roleFilter, statusFilter]);

  const handleRoleChange = async (userId: string, role: UserRole) => {
    const res = await updateAdminUserRole(userId, role);
    if (res.error) {
      setError(res.error);
      return;
    }
    await loadAll(page, search, roleFilter, statusFilter);
  };

  const handleToggleActive = async (userId: string, currentActive: boolean) => {
    const res = await updateAdminUserStatus(userId, !currentActive);
    if (res.error) {
      setError(res.error);
      return;
    }
    await loadAll(page, search, roleFilter, statusFilter);
  };

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-3 rounded-2xl bg-[#014BAA]/10 text-[#014BAA]">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <h2 className="text-xl font-black text-[#1A1512]">Admin Governance Dashboard</h2>
            <p className="text-xs text-[#61554E]">
              User management, role-based permissions, platform health, and model telemetry.
            </p>
          </div>
        </div>
        <button
          onClick={() => loadAll(page, search, roleFilter, statusFilter)}
          disabled={loading}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#014BAA] text-white text-xs font-bold disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
        </button>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 shrink-0" /> {error}
        </div>
      )}

      {/* Stat Cards */}
      {stats && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
            <Users className="h-5 w-5 text-[#014BAA] mb-2" />
            <p className="text-[11px] text-[#61554E]">Total Registered Users</p>
            <p className="text-2xl font-black text-[#1A1512]">{stats.total_users}</p>
            <p className="text-[10px] text-emerald-700 font-semibold">{stats.active_users} active</p>
          </div>
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
            <FlaskConical className="h-5 w-5 text-[#014BAA] mb-2" />
            <p className="text-[11px] text-[#61554E]">Researcher Accounts</p>
            <p className="text-2xl font-black text-[#1A1512]">{stats.researcher_count}</p>
            <p className="text-[10px] text-[#7C6E66]">{stats.admin_count} admins • {stats.standard_user_count} users</p>
          </div>
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
            <Activity className="h-5 w-5 text-[#014BAA] mb-2" />
            <p className="text-[11px] text-[#61554E]">Total AI Analyses</p>
            <p className="text-2xl font-black text-[#1A1512]">{stats.total_analyses}</p>
            <p className="text-[10px] text-[#7C6E66]">{Object.keys(stats.analyses_by_modality).length} active modalities</p>
          </div>
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
            <ShieldCheck className="h-5 w-5 text-emerald-600 mb-2" />
            <p className="text-[11px] text-[#61554E]">Models & Database</p>
            <p className="text-2xl font-black text-[#1A1512]">{stats.active_models}/{stats.total_models}</p>
            <p className="text-[10px] text-[#7C6E66]">{stats.database_engine}</p>
          </div>
        </div>
      )}

      {/* User Management Table */}
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row gap-3 justify-between">
          <div className="relative flex-1 max-w-sm">
            <Search className="h-4 w-4 text-[#7C6E66] absolute left-3 top-1/2 -translate-y-1/2" aria-hidden="true" />
            <input
              type="text"
              value={search}
              onChange={(e) => { setPage(1); setSearch(e.target.value); }}
              placeholder="Search name or email..."
              className="w-full pl-9 pr-3 py-2 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
            />
          </div>
          <div className="flex gap-2">
            <select
              value={roleFilter}
              onChange={(e) => { setPage(1); setRoleFilter(e.target.value); }}
              className="px-3 py-2 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs font-semibold"
            >
              <option value="">All Roles</option>
              <option value="ADMIN">ADMIN</option>
              <option value="RESEARCHER">RESEARCHER</option>
              <option value="USER">USER</option>
            </select>
            <select
              value={statusFilter}
              onChange={(e) => { setPage(1); setStatusFilter(e.target.value); }}
              className="px-3 py-2 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs font-semibold"
            >
              <option value="">All Status</option>
              <option value="true">Active</option>
              <option value="false">Inactive</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#EAE3DD] text-[#7C6E66] font-mono text-[10px] uppercase">
                <th className="py-2.5 px-3">User</th>
                <th className="py-2.5 px-3">Role</th>
                <th className="py-2.5 px-3">Status</th>
                <th className="py-2.5 px-3">Registered</th>
                <th className="py-2.5 px-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0EAE5]">
              {users.map((u) => (
                <tr key={u.id} className="hover:bg-[#FAF7F5]">
                  <td className="py-2.5 px-3">
                    <div className="font-bold text-[#1A1512]">{u.full_name}</div>
                    <div className="text-[11px] text-[#61554E]">{u.email}</div>
                  </td>
                  <td className="py-2.5 px-3">
                    <select
                      value={u.role}
                      onChange={(e) => handleRoleChange(u.id, e.target.value as UserRole)}
                      className="px-2 py-1 rounded-lg border border-[#DFD7D0] bg-white text-[11px] font-bold text-[#014BAA]"
                    >
                      <option value="USER">USER</option>
                      <option value="RESEARCHER">RESEARCHER</option>
                      <option value="ADMIN">ADMIN</option>
                    </select>
                  </td>
                  <td className="py-2.5 px-3">
                    <span
                      className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                        u.is_active
                          ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                          : 'bg-rose-50 text-rose-700 border-rose-200'
                      }`}
                    >
                      {u.is_active ? 'Active' : 'Inactive'}
                    </span>
                  </td>
                  <td className="py-2.5 px-3 text-[11px] text-[#61554E]">
                    {u.created_at ? new Date(u.created_at).toLocaleDateString() : '—'}
                  </td>
                  <td className="py-2.5 px-3 text-right">
                    <button
                      onClick={() => handleToggleActive(u.id, u.is_active)}
                      className={`px-3 py-1 rounded-lg text-[11px] font-bold border ${
                        u.is_active
                          ? 'bg-rose-50 text-rose-700 border-rose-200 hover:bg-rose-100'
                          : 'bg-emerald-50 text-emerald-700 border-emerald-200 hover:bg-emerald-100'
                      }`}
                    >
                      {u.is_active ? 'Deactivate' : 'Activate'}
                    </button>
                  </td>
                </tr>
              ))}
              {users.length === 0 && !loading && (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-[#7C6E66]">No matching users found.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex items-center justify-between text-xs text-[#61554E] pt-2">
          <span>Page {page} of {totalPages} ({total} users)</span>
          <div className="flex gap-2">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1}
              className="p-1.5 rounded-lg border border-[#EAE3DD] disabled:opacity-40"
              aria-label="Previous page"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages}
              className="p-1.5 rounded-lg border border-[#EAE3DD] disabled:opacity-40"
              aria-label="Next page"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
