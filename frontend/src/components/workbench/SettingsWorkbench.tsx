import React, { useEffect, useState } from 'react';
import {
  Settings,
  RefreshCw,
  ArrowLeft,
  Database,
  Cpu,
  HardDrive,
  CheckCircle2,
  XCircle,
  Package,
} from 'lucide-react';
import { fetchSystemDiagnostics } from '../../services/api';
import type { SystemDiagnosticsResponse } from '../../types';

interface SettingsWorkbenchProps {
  onBackToDashboard: () => void;
}

export const SettingsWorkbench: React.FC<SettingsWorkbenchProps> = ({
  onBackToDashboard,
}) => {
  const [diag, setDiag] = useState<SystemDiagnosticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    const res = await fetchSystemDiagnostics();
    setLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'Failed to load diagnostics.');
      return;
    }
    setDiag(res.data);
  };

  useEffect(() => {
    let active = true;
    fetchSystemDiagnostics().then((res) => {
      if (!active) return;
      if (res.error || !res.data) {
        setError(res.error || 'Failed to load diagnostics.');
      } else {
        setDiag(res.data);
      }
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="p-3.5 rounded-2xl bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20 shrink-0">
            <Settings className="h-7 w-7" />
          </div>
          <div>
            <h2 className="text-xl font-black text-[#1A1512]">Platform Settings & System Diagnostics</h2>
            <p className="mt-1 text-xs text-[#61554E]">
              Live read-only runtime telemetry, database connectivity, model artifacts, and dependency availability (no credentials exposed).
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={load}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={onBackToDashboard}
            className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#F8F3F0] hover:bg-[#014BAA] hover:text-white text-xs font-bold text-[#1A1512] border border-[#EAE3DD]"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Dashboard
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-800">{error}</div>
      )}

      {diag && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Runtime */}
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <Cpu className="h-4 w-4 text-[#014BAA]" />
              Compute Runtime
            </div>
            <div className="space-y-2 text-xs">
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Python</span>
                <span className="font-mono font-bold">{diag.runtime.python_version}</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">PyTorch</span>
                <span className="font-mono font-bold">{diag.runtime.torch_version || 'Not installed'}</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Compute Device</span>
                <span className="font-mono font-bold uppercase text-[#014BAA]">
                  {diag.runtime.device} {diag.runtime.cuda_available ? '(CUDA Ready)' : '(CPU-only)'}
                </span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Disk Free</span>
                <span className="font-mono font-bold">
                  {diag.runtime.disk_free_gb} GB / {diag.runtime.disk_total_gb} GB
                </span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Environment / API</span>
                <span className="font-mono font-bold">{diag.environment} • {diag.api_prefix}</span>
              </div>
            </div>
          </div>

          {/* Database */}
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <Database className="h-4 w-4 text-[#014BAA]" />
              Database Status
            </div>
            <div className="space-y-2 text-xs">
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Connection</span>
                <span className={`font-bold ${diag.database.connected ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {diag.database.connected ? 'Connected' : 'Disconnected'}
                </span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Active Engine</span>
                <span className="font-mono font-bold">{diag.database.engine}</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                <span className="text-[#61554E]">Database Name</span>
                <span className="font-mono font-bold">{diag.database.db_name}</span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#FAF7F5] text-[11px] text-[#61554E]">
                {diag.database.details}
              </div>
            </div>
          </div>

          {/* Artifacts */}
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <HardDrive className="h-4 w-4 text-[#014BAA]" />
              Model Checkpoint Artifacts
            </div>
            <div className="space-y-2 text-xs">
              {Object.entries(diag.artifacts).map(([key, info]) => (
                <div key={key} className="flex items-center justify-between p-2.5 rounded-lg bg-[#FAF7F5]">
                  <div className="flex items-center gap-2">
                    {info.exists ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                    ) : (
                      <XCircle className="h-4 w-4 text-amber-500" />
                    )}
                    <span className="font-semibold text-[#1A1512]">{key}</span>
                  </div>
                  <span className="font-mono text-[11px] text-[#61554E]">
                    {info.exists ? `${info.size_mb} MB` : 'Missing'}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Packages */}
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <Package className="h-4 w-4 text-[#014BAA]" />
              Python Packages
            </div>
            <div className="flex flex-wrap gap-2">
              {Object.entries(diag.packages).map(([pkg, installed]) => (
                <span
                  key={pkg}
                  className={`text-[11px] font-mono px-2.5 py-1 rounded-full border ${
                    installed
                      ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                      : 'bg-slate-50 text-slate-500 border-slate-200'
                  }`}
                >
                  {pkg} {installed ? '✓' : '—'}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
