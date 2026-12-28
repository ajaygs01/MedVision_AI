import React, { useCallback, useEffect, useState } from 'react';
import { History, RefreshCw, Trash2, Download, ArrowLeft, AlertCircle } from 'lucide-react';
import { deleteMyHistory, fetchMyHistory } from '../services/authApi';
import { downloadAnalysisReport } from '../services/api';
import type { PrivateHistoryRecord } from '../types/auth';

interface PrivateHistoryPageProps {
  onBack?: () => void;
}

const MODALITIES = [
  { value: '', label: 'All Modalities' },
  { value: 'chest_xray', label: 'Chest X-ray' },
  { value: 'skin_lesion', label: 'Skin Lesion' },
  { value: 'yolo_detection', label: 'YOLO Detection' },
  { value: 'brain_mri', label: 'Brain MRI' },
  { value: 'clinical_ml', label: 'Clinical ML' },
  { value: 'rag_assistant', label: 'RAG Assistant' },
];

export const PrivateHistoryPage: React.FC<PrivateHistoryPageProps> = ({ onBack }) => {
  const [records, setRecords] = useState<PrivateHistoryRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [modality, setModality] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async (mod: string) => {
    setLoading(true);
    setError(null);
    const res = await fetchMyHistory(mod || undefined, 50, 0);
    setLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'Could not load analysis history.');
      return;
    }
    setRecords(res.data.records);
    setTotal(res.data.total);
  }, []);

  useEffect(() => {
    let active = true;
    fetchMyHistory(modality || undefined, 50, 0).then((res) => {
      if (!active) return;
      if (res.data) {
        setRecords(res.data.records);
        setTotal(res.data.total);
      } else {
        setError(res.error || 'Could not load analysis history.');
      }
      setLoading(false);
    });
    return () => { active = false; };
  }, [modality]);

  const handleDelete = async (id: string) => {
    const res = await deleteMyHistory(id);
    if (!res.ok) {
      setError(res.error || 'Could not delete record.');
      return;
    }
    await load(modality);
  };

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-3 rounded-2xl bg-[#014BAA]/10 text-[#014BAA]">
            <History className="h-6 w-6" />
          </div>
          <div>
            <h2 className="text-xl font-black text-[#1A1512]">Personal Analysis History</h2>
            <p className="text-xs text-[#61554E]">
              Private records scoped to your account ({total} total). Raw medical image blobs are omitted from summary lists.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={modality}
            onChange={(e) => setModality(e.target.value)}
            className="px-3 py-2 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs font-semibold"
          >
            {MODALITIES.map((m) => (
              <option key={m.value} value={m.value}>{m.label}</option>
            ))}
          </select>
          <button
            onClick={() => load(modality)}
            disabled={loading}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#014BAA] text-white text-xs font-bold disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} /> Refresh
          </button>
          {onBack && (
            <button onClick={onBack} className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#F8F3F0] border border-[#EAE3DD] text-xs font-bold">
              <ArrowLeft className="h-3.5 w-3.5" /> Dashboard
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="h-4 w-4" /> {error}
        </div>
      )}

      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm overflow-x-auto">
        {loading ? (
          <p className="py-10 text-center text-xs text-[#61554E]">Loading private records...</p>
        ) : records.length === 0 ? (
          <p className="py-10 text-center text-xs text-[#7C6E66]">
            No analyses recorded under your account yet. Run any AI module while logged in to build your personal research trail.
          </p>
        ) : (
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-[#EAE3DD] text-[#7C6E66] font-mono text-[10px] uppercase">
                <th className="py-2.5 px-3">Date</th>
                <th className="py-2.5 px-3">Modality</th>
                <th className="py-2.5 px-3">Model / Version</th>
                <th className="py-2.5 px-3">Result</th>
                <th className="py-2.5 px-3">Confidence</th>
                <th className="py-2.5 px-3 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#F0EAE5]">
              {records.map((r) => (
                <tr key={r.id} className="hover:bg-[#FAF7F5]">
                  <td className="py-2.5 px-3 font-mono text-[11px] text-[#61554E]">
                    {r.timestamp ? new Date(r.timestamp).toLocaleString() : '—'}
                  </td>
                  <td className="py-2.5 px-3 font-bold text-[#014BAA]">{r.modality}</td>
                  <td className="py-2.5 px-3">
                    <div className="font-semibold text-[#1A1512]">{r.model_name}</div>
                    {r.model_version && <div className="text-[10px] font-mono text-[#7C6E66]">{r.model_version}</div>}
                  </td>
                  <td className="py-2.5 px-3 max-w-xs truncate">{r.prediction || r.risk_tier || '—'}</td>
                  <td className="py-2.5 px-3 font-mono">
                    {r.confidence != null ? `${(r.confidence * 100).toFixed(1)}%` : '—'}
                  </td>
                  <td className="py-2.5 px-3 text-right space-x-2">
                    <button
                      onClick={() => downloadAnalysisReport(r.id, `MediVision_${r.id}.pdf`)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#014BAA]/10 text-[#014BAA] hover:bg-[#014BAA] hover:text-white text-[11px] font-semibold"
                    >
                      <Download className="h-3 w-3" /> PDF
                    </button>
                    <button
                      onClick={() => handleDelete(r.id)}
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-rose-50 text-rose-700 hover:bg-rose-600 hover:text-white text-[11px] font-semibold"
                    >
                      <Trash2 className="h-3 w-3" /> Delete
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
};
