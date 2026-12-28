import { useState, useEffect, useCallback } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useNavigate } from 'react-router-dom';
import type { HealthResponse, ModelsStatusResponse, NavTabId } from './types';
import { fetchHealth, fetchModelsStatus } from './services/api';
import { AuthProvider, useAuth } from './context/AuthContext';
import { ProtectedRoute } from './components/auth/ProtectedRoute';
import { Sidebar } from './components/layout/Sidebar';
import { Navbar } from './components/layout/Navbar';
import { DashboardView } from './components/dashboard/DashboardView';
import { ModuleWorkbench } from './components/workbench/ModuleWorkbench';
import { ChestXRayWorkbench } from './components/workbench/ChestXRayWorkbench';
import { SkinLesionWorkbench } from './components/workbench/SkinLesionWorkbench';
import { ResearchAssistantWorkbench } from './components/workbench/ResearchAssistantWorkbench';
import { ModelEvaluationWorkbench } from './components/workbench/ModelEvaluationWorkbench';
import { SettingsWorkbench } from './components/workbench/SettingsWorkbench';
import { LoginPage } from './pages/LoginPage';
import { RegisterPage } from './pages/RegisterPage';
import { ForgotPasswordPage } from './pages/ForgotPasswordPage';
import { ResetPasswordPage } from './pages/ResetPasswordPage';
import { ProfilePage } from './pages/ProfilePage';
import { PrivateHistoryPage } from './pages/PrivateHistoryPage';
import { AdminDashboardPage } from './pages/AdminDashboardPage';

const TAB_TITLES: Record<NavTabId, string> = {
  dashboard: 'Executive Research Dashboard',
  'chest-xray': 'Chest X-ray Multi-Abnormality Analysis',
  'brain-mri': 'Brain MRI Lesion & Tumor Segmentation',
  'skin-lesion': 'Skin Lesion Dermatoscopy Classifier',
  'yolo-detection': 'Anatomical Lesion YOLO Localization',
  'clinical-ml': 'Clinical Tabular Risk Predictor',
  'explainable-ai': 'Explainable AI (XAI) Attribution Suite',
  'research-assistant': 'Medical Research Assistant (RAG)',
  'model-evaluation': 'Model Evaluation & Benchmarking',
  'analysis-history': 'Personal Analysis History & Audit Trail',
  settings: 'Platform Settings & Config',
};

function AuthenticatedShell({ pageOverride }: { pageOverride?: 'profile' | 'admin' }) {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const [activeTab, setActiveTab] = useState<NavTabId>(() => {
    try {
      const saved = sessionStorage.getItem('medivision_active_tab');
      if (saved) return saved as NavTabId;
    } catch {
      // ignore
    }
    return 'dashboard';
  });
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelsStatus, setModelsStatus] = useState<ModelsStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [lastSyncTime, setLastSyncTime] = useState<string>('');

  useEffect(() => {
    try {
      sessionStorage.setItem('medivision_active_tab', activeTab);
    } catch {
      // ignore
    }
  }, [activeTab]);

  const loadSystemState = useCallback(async (isManualRefresh = false) => {
    if (isManualRefresh) setLoading(true);
    try {
      const [healthRes, modelsRes] = await Promise.all([fetchHealth(), fetchModelsStatus()]);
      if (healthRes.data) {
        setHealth(healthRes.data);
      } else {
        setHealth({
          status: 'offline',
          version: '2.0.0',
          timestamp: new Date().toISOString(),
          database: {
            status: 'disconnected',
            engine: 'MongoDB Atlas',
            details: healthRes.error || 'Backend not responding',
          },
          environment: 'development',
        });
      }
      if (modelsRes.data) setModelsStatus(modelsRes.data);
      setLastSyncTime(new Date().toLocaleTimeString());
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([fetchHealth(), fetchModelsStatus()]).then(([healthRes, modelsRes]) => {
      if (!active) return;
      if (healthRes.data) setHealth(healthRes.data);
      if (modelsRes.data) setModelsStatus(modelsRes.data);
      setLastSyncTime(new Date().toLocaleTimeString());
      setLoading(false);
    });
    const interval = setInterval(() => loadSystemState(false), 20000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [loadSystemState]);

  const isBackendOnline = health?.status === 'online';
  const dbStatus = health?.database?.status || 'disconnected';

  const handleSelectTab = (tab: NavTabId) => {
    setActiveTab(tab);
    if (pageOverride) navigate('/');
  };

  const handleLogout = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  const navTitle =
    pageOverride === 'profile'
      ? 'User Profile & Security'
      : pageOverride === 'admin'
        ? 'Admin Dashboard & User Management'
        : TAB_TITLES[activeTab] || 'Dashboard';

  return (
    <div className="flex h-screen w-full bg-[#F8F3F0] text-[#1A1512] antialiased selection:bg-[#014BAA]/20 selection:text-[#014BAA] relative overflow-hidden">
      <div className="fixed inset-0 pointer-events-none overflow-hidden z-0">
        <div className="absolute -top-32 -right-32 w-[600px] h-[600px] rounded-full bg-[#014BAA]/12 blur-[130px] animate-float-slow" />
        <div className="absolute top-1/2 -left-32 w-[520px] h-[520px] rounded-full bg-[#1E6BEB]/10 blur-[140px] animate-float-reverse" />
        <div className="absolute -bottom-32 right-1/4 w-[500px] h-[500px] rounded-full bg-[#014BAA]/8 blur-[120px]" />
        <div className="absolute inset-0 bg-medical-grid opacity-60" />
      </div>

      <Sidebar
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        backendOnline={isBackendOnline}
        dbStatus={dbStatus}
        dbDetails={health?.database?.details}
        userName={user?.full_name}
        userRole={user?.role}
        onOpenProfile={() => navigate('/profile')}
        onOpenAdmin={() => navigate('/admin')}
        onLogout={handleLogout}
      />

      <div className="flex-1 flex flex-col h-full min-w-0 overflow-hidden relative z-10">
        <Navbar
          currentTabName={navTitle}
          health={health}
          loading={loading}
          onRefresh={() => loadSystemState(true)}
        />

        <div className="flex-1 overflow-y-auto overflow-x-hidden">
          <main className="p-6 md:p-8 max-w-7xl w-full mx-auto space-y-6">
            {pageOverride === 'profile' ? (
              <ProfilePage onBack={() => navigate('/')} />
            ) : pageOverride === 'admin' ? (
              <AdminDashboardPage />
            ) : activeTab === 'dashboard' ? (
              <>
                {user && (
                  <div className="rounded-2xl border border-[#EAE3DD] bg-gradient-to-r from-[#014BAA] to-[#013275] text-white p-5 shadow-sm flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div>
                      <p className="text-[11px] uppercase tracking-wider text-white/70 font-semibold">
                        Personalized Research Workspace • {user.role}
                      </p>
                      <h2 className="text-xl font-black mt-0.5">Welcome back, {user.full_name}</h2>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={() => navigate('/profile')}
                        className="px-3 py-1.5 rounded-xl bg-white/15 hover:bg-white/25 text-xs font-bold border border-white/20"
                      >
                        My Profile
                      </button>
                      <button
                        onClick={() => setActiveTab('analysis-history')}
                        className="px-3 py-1.5 rounded-xl bg-white text-[#014BAA] hover:bg-[#F8F3F0] text-xs font-bold"
                      >
                        My History
                      </button>
                      {user.role === 'ADMIN' && (
                        <button
                          onClick={() => navigate('/admin')}
                          className="px-3 py-1.5 rounded-xl bg-amber-400 text-[#1A1512] hover:bg-amber-300 text-xs font-bold"
                        >
                          Admin Console
                        </button>
                      )}
                    </div>
                  </div>
                )}
                <DashboardView
                  health={health}
                  modelsStatus={modelsStatus}
                  onNavigateToWorkbench={(tab) => setActiveTab(tab)}
                />
              </>
            ) : activeTab === 'chest-xray' ? (
              <ChestXRayWorkbench
                onBackToDashboard={() => setActiveTab('dashboard')}
                onNavigateToHistory={() => setActiveTab('analysis-history')}
                modelStatus={modelsStatus?.models?.cnn_chest_xray}
              />
            ) : activeTab === 'skin-lesion' ? (
              <SkinLesionWorkbench
                onBackToDashboard={() => setActiveTab('dashboard')}
                onNavigateToHistory={() => setActiveTab('analysis-history')}
              />
            ) : activeTab === 'research-assistant' ? (
              <ResearchAssistantWorkbench onBackToDashboard={() => setActiveTab('dashboard')} />
            ) : activeTab === 'model-evaluation' ? (
              <ModelEvaluationWorkbench onBackToDashboard={() => setActiveTab('dashboard')} />
            ) : activeTab === 'analysis-history' ? (
              <PrivateHistoryPage onBack={() => setActiveTab('dashboard')} />
            ) : activeTab === 'settings' ? (
              user?.role === 'ADMIN' ? (
                <SettingsWorkbench onBackToDashboard={() => setActiveTab('dashboard')} />
              ) : (
                <ProtectedRoute allowedRoles={['ADMIN']}>
                  <SettingsWorkbench onBackToDashboard={() => setActiveTab('dashboard')} />
                </ProtectedRoute>
              )
            ) : (
              <ModuleWorkbench
                tabId={activeTab}
                onBackToDashboard={() => setActiveTab('dashboard')}
                onSelectTab={(tab) => setActiveTab(tab)}
              />
            )}

            <footer className="mt-12 pt-6 border-t border-[#EAE3DD] text-center text-xs text-[#61554E] space-y-1">
              <p className="font-semibold text-[#014BAA]">
                MediVision AI • Final-Year Major Research Project • Multi-Disease Biomedical Intelligence
              </p>
              <p className="text-[11px] text-[#7C6E66]">
                Strict Medical Integrity Safeguard: Predictive algorithms are research prototypes. No clinical diagnosis is executed without validated human verification.
              </p>
              {lastSyncTime && (
                <p className="text-[10px] text-[#8A7B73] font-mono">
                  Telemetry synchronized at {lastSyncTime}
                </p>
              )}
            </footer>
          </main>
        </div>
      </div>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route path="/forgot-password" element={<ForgotPasswordPage />} />
          <Route path="/reset-password" element={<ResetPasswordPage />} />
          <Route
            path="/profile"
            element={
              <ProtectedRoute>
                <AuthenticatedShell pageOverride="profile" />
              </ProtectedRoute>
            }
          />
          <Route
            path="/admin"
            element={
              <ProtectedRoute allowedRoles={['ADMIN']}>
                <AuthenticatedShell pageOverride="admin" />
              </ProtectedRoute>
            }
          />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <AuthenticatedShell />
              </ProtectedRoute>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
