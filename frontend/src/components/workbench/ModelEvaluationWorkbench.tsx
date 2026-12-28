import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  RefreshCw,
  ArrowLeft,
  AlertCircle,
  CheckCircle2,
  Image as ImageIcon,
} from 'lucide-react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  LineChart,
  Line,
  Legend,
} from 'recharts';
import { fetchEvaluationSummary, getApiUrl } from '../../services/api';
import type { EvaluationSummaryResponse } from '../../types';

interface ModelEvaluationWorkbenchProps {
  onBackToDashboard: () => void;
}

export const ModelEvaluationWorkbench: React.FC<ModelEvaluationWorkbenchProps> = ({
  onBackToDashboard,
}) => {
  const [summary, setSummary] = useState<EvaluationSummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    const res = await fetchEvaluationSummary();
    setLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'Failed to load evaluation summary.');
      return;
    }
    setSummary(res.data);
  };

  useEffect(() => {
    let active = true;
    fetchEvaluationSummary().then((res) => {
      if (!active) return;
      if (res.error || !res.data) {
        setError(res.error || 'Failed to load evaluation summary.');
      } else {
        setSummary(res.data);
      }
      setLoading(false);
    });
    return () => {
      active = false;
    };
  }, []);

  const cxr = summary?.modules?.chest_xray?.data;
  const mri = summary?.modules?.brain_mri?.data;
  const skin = summary?.modules?.skin_lesion?.data;
  const yolo = summary?.modules?.yolo_detection?.data;
  const clin = summary?.modules?.clinical_ml?.data;

  const skinPerClass = skin?.per_class
    ? Object.entries(skin.per_class).map(([code, v]: [string, any]) => ({
        class: code,
        recall: Number(((v.accuracy || 0) * 100).toFixed(1)),
        samples: v.samples || 0,
      }))
    : [];

  const mriHistory = Array.isArray(mri?.history)
    ? mri.history.map((h: any) => ({
        epoch: `E${h.epoch}`,
        WT: Number(((h.val_metrics?.WT || 0) * 100).toFixed(1)),
        TC: Number(((h.val_metrics?.TC || 0) * 100).toFixed(1)),
        ET: Number(((h.val_metrics?.ET || 0) * 100).toFixed(1)),
        Mean: Number(((h.val_metrics?.mean_dice || 0) * 100).toFixed(1)),
      }))
    : [];

  const clinComparison = clin?.cv_comparison
    ? Object.entries(clin.cv_comparison).map(([model, vals]: [string, any]) => ({
        model,
        cvAuc: Number(((vals.cv_roc_auc_mean || 0) * 100).toFixed(1)),
        valAuc: Number(((vals.val_metrics?.roc_auc || 0) * 100).toFixed(1)),
      }))
    : [];

  const plots = summary?.available_plots || {};

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="p-3.5 rounded-2xl bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20 shrink-0">
            <BarChart3 className="h-7 w-7" />
          </div>
          <div>
            <h2 className="text-xl font-black text-[#1A1512]">Model Evaluation & Benchmarking Dashboard</h2>
            <p className="mt-1 text-xs text-[#61554E]">
              Live metrics loaded directly from saved <code className="font-mono">metrics.json</code> evaluation artifacts — zero hardcoded or fabricated numbers.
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
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && !summary ? (
        <div className="p-12 text-center text-xs text-[#61554E]">Loading persisted evaluation metrics...</div>
      ) : (
        <>
          {/* Summary Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {/* Chest X-ray */}
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-black text-[#014BAA] uppercase">Chest X-ray (ResNet-50)</span>
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="text-[11px] text-[#61554E]">
                RSNA Pneumonia • Held-out test n={cxr?.test_samples ?? 'N/A'}
              </p>
              <div className="grid grid-cols-3 gap-2 pt-2 text-center">
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Acc</p>
                  <p className="text-sm font-black">{cxr?.metrics?.accuracy != null ? `${(cxr.metrics.accuracy * 100).toFixed(1)}%` : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">ROC-AUC</p>
                  <p className="text-sm font-black">{cxr?.metrics?.roc_auc != null ? cxr.metrics.roc_auc.toFixed(3) : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">F1</p>
                  <p className="text-sm font-black">{cxr?.metrics?.f1_score != null ? cxr.metrics.f1_score.toFixed(3) : '—'}</p>
                </div>
              </div>
              <p className="text-[10px] text-[#7C6E66] font-mono">
                Sens: {cxr?.metrics?.sensitivity ?? '—'} • Spec: {cxr?.metrics?.specificity ?? '—'} • Prec: {cxr?.metrics?.precision ?? '—'}
              </p>
            </div>

            {/* Brain MRI */}
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-black text-[#014BAA] uppercase">Brain MRI (3D U-Net)</span>
                <span className="text-[9px] font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-800">EXPERIMENTAL</span>
              </div>
              <p className="text-[11px] text-[#61554E]">
                BraTS Cohort • {mri?.training_epochs ?? '—'} epochs • {mri?.train_patients ?? '—'}/{mri?.val_patients ?? '—'}/{mri?.test_patients ?? '—'} split
              </p>
              <div className="grid grid-cols-3 gap-2 pt-2 text-center">
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Best Val Dice</p>
                  <p className="text-sm font-black">{mri?.best_val_dice != null ? mri.best_val_dice.toFixed(3) : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Test WT</p>
                  <p className="text-sm font-black">{mri?.held_out_test_metrics?.metrics?.whole_tumor_dice?.toFixed(3) ?? '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Test Mean</p>
                  <p className="text-sm font-black">{mri?.held_out_test_metrics?.metrics?.mean_dice?.toFixed(3) ?? '—'}</p>
                </div>
              </div>
              <p className="text-[10px] text-[#7C6E66] font-mono">
                TC: {mri?.held_out_test_metrics?.metrics?.tumor_core_dice ?? '—'} • ET: {mri?.held_out_test_metrics?.metrics?.enhancing_tumor_dice ?? '—'}
              </p>
            </div>

            {/* Skin Lesion */}
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-black text-[#014BAA] uppercase">Skin Lesion (EffNet-B0)</span>
                <span className="text-[9px] font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-800">IMBALANCED</span>
              </div>
              <p className="text-[11px] text-[#61554E]">
                HAM10000 • Epoch {skin?.epoch ?? '—'} • Val n={skin?.total_validation_samples ?? '—'}
              </p>
              <div className="grid grid-cols-3 gap-2 pt-2 text-center">
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Acc</p>
                  <p className="text-sm font-black">{skin?.accuracy != null ? `${(skin.accuracy * 100).toFixed(1)}%` : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Bal Acc</p>
                  <p className="text-sm font-black">{skin?.balanced_accuracy != null ? `${(skin.balanced_accuracy * 100).toFixed(1)}%` : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Macro F1</p>
                  <p className="text-sm font-black">{skin?.f1_macro != null ? skin.f1_macro.toFixed(3) : '—'}</p>
                </div>
              </div>
              <p className="text-[10px] text-[#7C6E66] font-mono">
                Val Loss: {skin?.val_loss != null ? skin.val_loss.toFixed(3) : '—'}
              </p>
            </div>

            {/* YOLO */}
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-black text-[#014BAA] uppercase">YOLO Detection (YOLOv8n)</span>
                <span className="text-[9px] font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-800">PROTOTYPE</span>
              </div>
              <p className="text-[11px] text-[#61554E]">
                RSNA Darknet • {yolo?.epochs ?? '—'} epochs • imgsz={yolo?.imgsz ?? '—'}
              </p>
              <div className="grid grid-cols-3 gap-2 pt-2 text-center">
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Val mAP@50</p>
                  <p className="text-sm font-black">{yolo?.validation_metrics?.mAP50?.toFixed(3) ?? '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Test mAP@50</p>
                  <p className="text-sm font-black">{yolo?.test_metrics?.mAP50 != null ? yolo.test_metrics.mAP50.toFixed(3) : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Test Recall</p>
                  <p className="text-sm font-black">{yolo?.test_metrics?.recall != null ? yolo.test_metrics.recall.toFixed(2) : '—'}</p>
                </div>
              </div>
              <p className="text-[10px] text-[#7C6E66] font-mono">
                Val P: {yolo?.validation_metrics?.precision ?? '—'} • Test P: {yolo?.test_metrics?.precision ?? '—'}
              </p>
            </div>

            {/* Clinical ML */}
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2 md:col-span-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-black text-[#014BAA] uppercase">
                  Clinical ML — {clin?.selected_model_key || 'RandomForest'}
                </span>
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              </div>
              <p className="text-[11px] text-[#61554E]">
                UCI Cleveland Heart Cohort • Train={clin?.train_samples ?? '—'} / Val={clin?.val_samples ?? '—'} / Test={clin?.test_samples ?? '—'}
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 text-center">
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Test AUC</p>
                  <p className="text-sm font-black">{clin?.metrics?.roc_auc?.toFixed(3) ?? '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Accuracy</p>
                  <p className="text-sm font-black">{clin?.metrics?.accuracy != null ? `${(clin.metrics.accuracy * 100).toFixed(1)}%` : '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">F1</p>
                  <p className="text-sm font-black">{clin?.metrics?.f1?.toFixed(3) ?? '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Sens</p>
                  <p className="text-sm font-black">{clin?.metrics?.sensitivity_recall?.toFixed(3) ?? '—'}</p>
                </div>
                <div className="p-2 rounded-lg bg-[#FAF7F5]">
                  <p className="text-[10px] text-[#7C6E66]">Spec</p>
                  <p className="text-sm font-black">{clin?.metrics?.specificity?.toFixed(3) ?? '—'}</p>
                </div>
              </div>
            </div>
          </div>

          {/* Interactive Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {mriHistory.length > 0 && (
              <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
                <h3 className="text-sm font-bold text-[#1A1512] mb-3">Brain MRI 3D U-Net Validation Dice Curve (%)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={mriHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EAE3DD" />
                      <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Line type="monotone" dataKey="WT" stroke="#014BAA" strokeWidth={2} />
                      <Line type="monotone" dataKey="TC" stroke="#0D9488" strokeWidth={2} />
                      <Line type="monotone" dataKey="ET" stroke="#D97706" strokeWidth={2} />
                      <Line type="monotone" dataKey="Mean" stroke="#1A1512" strokeWidth={2} strokeDasharray="4 4" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {clinComparison.length > 0 && (
              <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm">
                <h3 className="text-sm font-bold text-[#1A1512] mb-3">Clinical ML 5-Fold CV vs Val ROC-AUC (%)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={clinComparison}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EAE3DD" />
                      <XAxis dataKey="model" tick={{ fontSize: 10 }} />
                      <YAxis domain={[70, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend />
                      <Bar dataKey="cvAuc" name="5-Fold CV AUC" fill="#014BAA" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="valAuc" name="Val AUC" fill="#0D9488" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}

            {skinPerClass.length > 0 && (
              <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm lg:col-span-2">
                <h3 className="text-sm font-bold text-[#1A1512] mb-3">Skin Lesion Per-Class Recall (%) on HAM10000 Validation Split</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={skinPerClass}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#EAE3DD" />
                      <XAxis dataKey="class" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Bar dataKey="recall" name="Recall (%)" fill="#014BAA" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>

          {/* Saved Artifact Plot Gallery */}
          {Object.keys(plots).length > 0 && (
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
                <ImageIcon className="h-4 w-4 text-[#014BAA]" />
                Saved Evaluation Visualizations
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                {Object.entries(plots).map(([key, url]) => (
                  <div key={key} className="rounded-xl border border-[#EAE3DD] bg-[#FAF7F5] p-3 space-y-2">
                    <p className="text-[11px] font-mono font-bold text-[#014BAA]">{key}</p>
                    <img
                      src={getApiUrl(url)}
                      alt={key}
                      className="w-full h-56 object-contain rounded-lg bg-white border border-[#EFE9E4]"
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {summary?.disclaimer && (
            <p className="text-[11px] text-[#7C6E66] text-center italic">{summary.disclaimer}</p>
          )}
        </>
      )}
    </div>
  );
};
