import React, { useState, useEffect } from 'react';
import {
  Bot,
  Send,
  BookOpen,
  Upload,
  Globe,
  ArrowLeft,
  RefreshCw,
  FileText,
  ExternalLink,
  AlertCircle,
} from 'lucide-react';
import {
  fetchRAGDocuments,
  fetchRAGStatus,
  ingestRAGDocument,
  queryRAGAssistant,
} from '../../services/api';
import type {
  RAGDocumentSummary,
  RAGQueryResponse,
  RAGStatusResponse,
} from '../../types';

interface ResearchAssistantWorkbenchProps {
  onBackToDashboard: () => void;
}

const SUGGESTED_QUERIES = [
  'How does BraTS evaluate Whole Tumor, Tumor Core, and Enhancing Tumor?',
  'Why is balanced accuracy preferred over raw accuracy on HAM10000?',
  'Explain Grad-CAM vs Integrated Gradients for Chest X-ray models.',
  'How does MediVision prevent data leakage in clinical risk modeling?',
];

export const ResearchAssistantWorkbench: React.FC<ResearchAssistantWorkbenchProps> = ({
  onBackToDashboard,
}) => {
  const [status, setStatus] = useState<RAGStatusResponse | null>(null);
  const [docs, setDocs] = useState<RAGDocumentSummary[]>([]);
  const [query, setQuery] = useState('');
  const [includePubMed, setIncludePubMed] = useState(false);
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState<RAGQueryResponse[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Ingest state
  const [ingestTitle, setIngestTitle] = useState('');
  const [ingestContent, setIngestContent] = useState('');
  const [ingestLoading, setIngestLoading] = useState(false);
  const [ingestNotice, setIngestNotice] = useState<string | null>(null);

  const loadMeta = async () => {
    const [sRes, dRes] = await Promise.all([fetchRAGStatus(), fetchRAGDocuments()]);
    if (sRes.data) setStatus(sRes.data);
    if (dRes.data) setDocs(dRes.data);
  };

  useEffect(() => {
    let active = true;
    Promise.all([fetchRAGStatus(), fetchRAGDocuments()]).then(([sRes, dRes]) => {
      if (!active) return;
      if (sRes.data) setStatus(sRes.data);
      if (dRes.data) setDocs(dRes.data);
    });
    return () => {
      active = false;
    };
  }, []);

  const handleAsk = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    const res = await queryRAGAssistant(q, 4, includePubMed);
    setLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'RAG query failed.');
      return;
    }
    setMessages((prev) => [res.data!, ...prev]);
    if (!overrideQuery) setQuery('');
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (ingestTitle.trim().length < 2 || ingestContent.trim().length < 20) {
      setError('Provide a title (min 2 chars) and content (min 20 chars) to index.');
      return;
    }
    setIngestLoading(true);
    setError(null);
    setIngestNotice(null);
    const res = await ingestRAGDocument(ingestTitle.trim(), ingestContent.trim());
    setIngestLoading(false);
    if (res.error || !res.data) {
      setError(res.error || 'Document ingestion failed.');
      return;
    }
    setIngestNotice(`Indexed "${res.data.title}" (${res.data.num_chunks} chunk(s)).`);
    setIngestTitle('');
    setIngestContent('');
    await loadMeta();
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-start gap-4">
          <div className="p-3.5 rounded-2xl bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20 shrink-0">
            <Bot className="h-7 w-7" />
          </div>
          <div>
            <div className="flex items-center gap-2.5 flex-wrap">
              <h2 className="text-xl font-black text-[#1A1512]">Medical Research Assistant (RAG)</h2>
              <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-800 border border-emerald-300 uppercase">
                {status ? `${status.total_documents} Docs • ${status.total_chunks} Chunks` : 'INDEXING'}
              </span>
            </div>
            <p className="mt-1 text-xs text-[#61554E]">
              Retrieval-Augmented Generation grounded in curated biomedical references, uploaded notes, and optional live PubMed E-utilities citations.
            </p>
          </div>
        </div>
        <button
          onClick={onBackToDashboard}
          className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#F8F3F0] hover:bg-[#014BAA] hover:text-white text-xs font-bold text-[#1A1512] border border-[#EAE3DD]"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Dashboard
        </button>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-300 bg-rose-50 px-4 py-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="h-4 w-4 text-rose-600 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Query & Cited Answers */}
        <div className="lg:col-span-2 space-y-4">
          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
            <div className="flex flex-wrap gap-2">
              {SUGGESTED_QUERIES.map((sq) => (
                <button
                  key={sq}
                  onClick={() => handleAsk(sq)}
                  className="text-[11px] px-2.5 py-1 rounded-full bg-[#FAF7F5] hover:bg-[#014BAA]/10 text-[#014BAA] border border-[#014BAA]/20 transition-colors"
                >
                  {sq}
                </button>
              ))}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleAsk()}
                placeholder="Ask a grounded biomedical research question..."
                className="flex-1 px-4 py-2.5 rounded-xl border border-[#DFD7D0] bg-[#FAF7F5] text-xs text-[#1A1512] focus:outline-none focus:ring-2 focus:ring-[#014BAA]/30"
              />
              <button
                onClick={() => handleAsk()}
                disabled={loading || !query.trim()}
                className="flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-50"
              >
                {loading ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                Ask
              </button>
            </div>

            <label className="inline-flex items-center gap-2 text-[11px] text-[#61554E] cursor-pointer">
              <input
                type="checkbox"
                checked={includePubMed}
                onChange={(e) => setIncludePubMed(e.target.checked)}
                className="rounded border-[#D5CBC3]"
              />
              <Globe className="h-3.5 w-3.5 text-[#014BAA]" />
              Include live PubMed E-utilities search (requires internet; falls back gracefully offline)
            </label>
          </div>

          {/* Response List */}
          {messages.length === 0 ? (
            <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-10 text-center text-xs text-[#7C6E66]">
              <BookOpen className="h-8 w-8 mx-auto mb-2 text-[#B5A8A0]" />
              Ask a question above or click a prompt chip to retrieve cited evidence chunks.
            </div>
          ) : (
            <div className="space-y-4">
              {messages.map((msg, i) => (
                <div key={i} className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3">
                  <div className="flex items-center justify-between gap-2 border-b border-[#F0EAE5] pb-2">
                    <span className="text-xs font-bold text-[#014BAA]">{msg.query}</span>
                    <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#F8F3F0] border border-[#EAE3DD] text-[#61554E]">
                      {msg.synthesis_mode}
                    </span>
                  </div>
                  <pre className="whitespace-pre-wrap font-sans text-xs text-[#1A1512] leading-relaxed">
                    {msg.answer}
                  </pre>

                  {msg.citations.length > 0 && (
                    <div className="space-y-2 pt-2 border-t border-[#F0EAE5]">
                      <p className="text-[10px] font-bold uppercase tracking-wider text-[#7C6E66]">
                        Retrieved Evidence Citations
                      </p>
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                        {msg.citations.map((c, ci) => (
                          <div key={ci} className="p-2.5 rounded-lg bg-[#FAF7F5] border border-[#EAE3DD] text-[11px]">
                            <div className="flex items-center justify-between gap-1 font-bold text-[#1A1512]">
                              <span className="truncate">{c.title}</span>
                              <span className="font-mono text-[10px] text-[#014BAA]">
                                {c.score.toFixed(2)}
                              </span>
                            </div>
                            <p className="text-[10px] text-[#7C6E66] mb-1">{c.source}</p>
                            <p className="text-[10px] text-[#61554E] line-clamp-3">{c.excerpt}</p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {msg.pubmed_results.length > 0 && (
                    <div className="space-y-1.5 pt-2 border-t border-[#F0EAE5]">
                      <p className="text-[10px] font-bold uppercase tracking-wider text-[#7C6E66]">
                        Live PubMed Matches
                      </p>
                      {msg.pubmed_results.map((pm) => (
                        <a
                          key={pm.pmid}
                          href={pm.url}
                          target="_blank"
                          rel="noreferrer"
                          className="flex items-center justify-between p-2 rounded-lg bg-blue-50/60 border border-blue-200 text-[11px] text-[#014BAA] hover:bg-blue-50"
                        >
                          <span className="truncate">
                            {pm.title} ({pm.pubdate})
                          </span>
                          <ExternalLink className="h-3.5 w-3.5 shrink-0 ml-2" />
                        </a>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Corpus & Ingestion Panel */}
        <div className="space-y-4">
          <form
            onSubmit={handleIngest}
            className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-3"
          >
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <Upload className="h-4 w-4 text-[#014BAA]" />
              Ingest Research Note
            </div>
            <input
              type="text"
              value={ingestTitle}
              onChange={(e) => setIngestTitle(e.target.value)}
              placeholder="Document Title"
              className="w-full px-3 py-2 rounded-lg border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
            />
            <textarea
              value={ingestContent}
              onChange={(e) => setIngestContent(e.target.value)}
              rows={4}
              placeholder="Paste peer-reviewed abstract, protocol notes, or guideline excerpt..."
              className="w-full px-3 py-2 rounded-lg border border-[#DFD7D0] bg-[#FAF7F5] text-xs"
            />
            <button
              type="submit"
              disabled={ingestLoading}
              className="w-full py-2 rounded-xl bg-[#014BAA] hover:bg-[#01357A] text-white text-xs font-bold disabled:opacity-50"
            >
              {ingestLoading ? 'Indexing...' : 'Index Into Vector Store'}
            </button>
            {ingestNotice && <p className="text-[11px] text-emerald-700 font-semibold">{ingestNotice}</p>}
          </form>

          <div className="rounded-2xl border border-[#EAE3DD] bg-white/95 p-5 shadow-sm space-y-2.5">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1A1512]">
              <FileText className="h-4 w-4 text-[#014BAA]" />
              Indexed Corpus ({docs.length})
            </div>
            <div className="max-h-72 overflow-y-auto space-y-2 pr-1">
              {docs.map((d) => (
                <div key={d.doc_id} className="p-2.5 rounded-lg bg-[#FAF7F5] border border-[#EAE3DD]">
                  <p className="text-xs font-bold text-[#1A1512] truncate">{d.title}</p>
                  <p className="text-[10px] text-[#7C6E66]">{d.source} • {d.num_chunks} chunk(s)</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
