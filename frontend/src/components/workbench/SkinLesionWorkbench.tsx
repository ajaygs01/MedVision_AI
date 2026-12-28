import React, { useState, useRef, useEffect } from 'react';
import {
  Microscope,
  Upload,
  AlertTriangle,
  CheckCircle2,
  Eye,
  RefreshCw,
  ArrowLeft,
  History,
  Info,
} from 'lucide-react';
import {
  classifySkinLesion,
  fetchSkinLesionStatus,
  generateSkinLesionGradCAM,
} from '../../services/api';
import type {
  GradCAMResponse,
  SkinLesionClassifyResponse,
  SkinLesionStatusResponse,
} from '../../types';

interface SkinLesionWorkbenchProps {
  onBackToDashboard: () => void;
  onNavigateToHistory?: () => void;
}

const MALIGNANT_CODES = new Set(['MEL', 'BCC', 'AKIEC']);

export const SkinLesionWorkbench: React.FC<SkinLesionWorkbenchProps> = ({
  onBackToDashboard,
  onNavigateToHistory,
}) => {
  const [status, setStatus] = useState<SkinLesionStatusResponse | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [result, setResult] = useState<SkinLesionClassifyResponse | null>(null);
  const [gradcam, setGradcam] = useState<GradCAMResponse | null>(null);
  const [viewMode, setViewMode] = useState<'original' | 'overlay' | 'heatmap'>('overlay');
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetchSkinLesionStatus().then((res) => {
      if (res.data) setStatus(res.data);
    });
  }, []);

  const handleFile = (file: File) => {
    setSelectedFile(file);
    setResult(null);
    setGradcam(null);
    setError(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async () => {
    if (!selectedFile) {
      setError('Please upload a dermoscopy image (.jpg, .jpeg, .png).');
      return;
    }
    setLoading(true);
    setError(null);
    const res = await classifySkinLesion(selectedFile);
    setLoading(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    setResult(res.data);
  };

  const handleGradCAM = async () => {
    if (!selectedFile) return;
    setGradcamLoading(true);
    setError(null);
    const res = await generateSkinLesionGradCAM(selectedFile);
    setGradcamLoading(false);
    if (res.error) {
      setError(res.error);
      return;
    }
    setGradcam(res.data);
    setViewMode('overlay');
  };

  const isHighRiskClass = result?.predicted_class_code
    ? MALIGNANT_CODES.has(result.predicted_class_code)
    : false;

  const displayedImage =
    gradcam && viewMode === 'overlay'
      ? gradcam.overlay_preview
      : gradcam && viewMode === 'heatmap'
        ? gradcam.heatmap_preview
        : previewUrl || result?.image_preview || null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="p-3.5 rounded-2xl bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20 shrink-0">
            <Microscope className="h-7 w-7" />
          </div>
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h2 className="text-xl font-black text-[#1A1512]">Skin Lesion Dermatoscopy Classifier</h2>
              <span
                className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border uppercase tracking-wide ${
                  status?.trained
                    ? 'bg-emerald-50 text-emerald-800 border-emerald-300'
                    : 'bg-amber-50 text-amber-800 border-amber-300'
                }`}
              >
                {status?.trained ? 'MODEL READY • EfficientNet-B0' : 'CHECKING STATUS'}
              </span>
            </div>
            <p className="mt-1 text-xs text-[#61554E]">
              7-class HAM10000 dermoscopic classification (MEL, NV, BCC, AKIEC, BKL, DF, VASC) with EfficientNet-B0 Grad-CAM saliency.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          {onNavigateToHistory && (
            <button
              onClick={onNavigateToHistory}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl bg-[#F8F3F0] hover:bg-[#EAE3DD] text-xs font-semibold text-[#1A1512] border border-[#EAE3DD]"
            >
              <History className="h-3.5 w-3.5" />
              History
            </button>
          )}
          <button
            onClick={onBackToDashboard}
            className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#F8F3F0] hover:bg-[#014BAA] hover:text-white text-xs font-bold text-[#1A1512] border border-[#EAE3DD] transition-colors"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Dashboard
          </button>
        </div>
      </div>

      {/* Research Notice */}
      <div className="rounded-xl border border-amber-300 bg-amber-50/90 px-4 py-3 flex items-start gap-2.5 text-xs text-amber-900">
        <Info className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
        <span>
          <strong>Research Prototype Warning:</strong> Current EfficientNet-B0 checkpoint is a prototype trained on HAM10000 with known severe class imbalance (`NV` dominant). Review per-class metrics in Model Evaluation before interpreting confidence scores. Never use as clinical diagnosis.
        </span>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertTriangle className="h-4 w-4 text-rose-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload & Preview Panel */}
        <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-[#1A1512]">Dermoscopy Image Upload</h3>

          <div
            onClick={() => inputRef.current?.click()}
            className="cursor-pointer rounded-2xl border-2 border-dashed border-[#D5CBC3] hover:border-[#014BAA] bg-[#FAF7F5] p-6 text-center transition-colors"
          >
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.bmp"
              className="hidden"
              onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
            />
            {displayedImage ? (
              <div className="space-y-3">
                <img
                  src={displayedImage}
                  alt="Dermoscopy preview"
                  className="mx-auto max-h-72 rounded-xl border border-[#DFD7D0] object-contain bg-black"
                />
                <p className="text-[11px] font-mono text-[#61554E]">{selectedFile?.name}</p>
              </div>
            ) : (
              <div className="py-8 space-y-2">
                <Upload className="h-8 w-8 mx-auto text-[#014BAA]" />
                <p className="text-xs font-bold text-[#1A1512]">Click to select dermoscopy image</p>
                <p className="text-[11px] text-[#7C6E66]">Supports JPEG, PNG, BMP</p>
              </div>
            )}
          </div>

          {gradcam && (
            <div className="flex items-center justify-center gap-2">
              {(['original', 'overlay', 'heatmap'] as const).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setViewMode(mode)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold capitalize border transition-colors ${
                    viewMode === mode
                      ? 'bg-[#014BAA] text-white border-[#014BAA]'
                      : 'bg-[#FAF7F5] text-[#61554E] border-[#EAE3DD]'
                  }`}
                >
                  {mode}
                </button>
              ))}
            </div>
          )}

          <div className="flex flex-wrap gap-3">
            <button
              onClick={handleAnalyze}
              disabled={!selectedFile || loading}
              className="flex-1 flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-50"
            >
              {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Microscope className="h-4 w-4" />}
              {loading ? 'Classifying...' : 'Run Skin Lesion Classification'}
            </button>
            <button
              onClick={handleGradCAM}
              disabled={!selectedFile || gradcamLoading}
              className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-[#F8F3F0] hover:bg-[#EAE3DD] text-[#014BAA] border border-[#014BAA]/30 text-xs font-bold disabled:opacity-50"
            >
              {gradcamLoading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Eye className="h-4 w-4" />}
              {gradcamLoading ? 'Mapping...' : 'Generate Grad-CAM'}
            </button>
          </div>
        </div>

        {/* Results Panel */}
        <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-[#1A1512]">Prediction & 7-Class Probability Distribution</h3>

          {!result ? (
            <div className="h-64 flex flex-col items-center justify-center text-center text-xs text-[#7C6E66] bg-[#FAF7F5] rounded-xl border border-[#EAE3DD] p-6">
              <Microscope className="h-8 w-8 text-[#B5A8A0] mb-2" />
              <p>Upload a dermoscopy image and run classification to inspect real EfficientNet-B0 probabilities.</p>
            </div>
          ) : result.status !== 'success' ? (
            <div className="p-4 rounded-xl bg-amber-50 border border-amber-300 text-xs text-amber-900">
              {result.message}
            </div>
          ) : (
            <div className="space-y-4">
              <div
                className={`p-4 rounded-xl border ${
                  isHighRiskClass ? 'bg-rose-50 border-rose-300' : 'bg-emerald-50 border-emerald-300'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    {isHighRiskClass ? (
                      <AlertTriangle className="h-5 w-5 text-rose-600" />
                    ) : (
                      <CheckCircle2 className="h-5 w-5 text-emerald-600" />
                    )}
                    <div>
                      <p className="text-[11px] font-mono uppercase text-[#61554E]">
                        Top Prediction ({result.predicted_class_code})
                      </p>
                      <p className="text-sm font-black text-[#1A1512]">{result.prediction}</p>
                    </div>
                  </div>
                  <div className="text-right">
                    <p className="text-[10px] text-[#61554E] uppercase">Confidence</p>
                    <p className="text-lg font-black text-[#014BAA]">
                      {((result.confidence || 0) * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                {result.probabilities?.map((item) => (
                  <div key={item.class_code} className="space-y-1">
                    <div className="flex justify-between text-[11px]">
                      <span className="font-semibold text-[#1A1512]">
                        {item.class_code}{' '}
                        <span className="font-normal text-[#61554E]">— {item.class_name}</span>
                      </span>
                      <span className="font-mono font-bold text-[#014BAA]">
                        {(item.probability * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="w-full h-2 rounded-full bg-[#EFE9E4] overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          MALIGNANT_CODES.has(item.class_code) ? 'bg-rose-500' : 'bg-[#014BAA]'
                        }`}
                        style={{ width: `${Math.max(1, item.probability * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>

              {gradcam?.explanation && (
                <div className="p-3 rounded-xl bg-[#FAF7F5] border border-[#EAE3DD] text-[11px] text-[#61554E]">
                  <strong className="text-[#1A1512]">Grad-CAM Interpretation: </strong>
                  {gradcam.explanation}
                </div>
              )}

              <p className="text-[10px] text-[#7C6E66] italic">{result.disclaimer}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
