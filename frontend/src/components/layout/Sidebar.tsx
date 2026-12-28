import React from 'react';
import {
  LayoutDashboard,
  FileHeart,
  Brain,
  Microscope,
  Crosshair,
  TableProperties,
  Eye,
  Bot,
  BarChart3,
  History,
  Settings,
  ChevronRight,
  Database,
  UserCircle,
  ShieldCheck,
  LogOut,
} from 'lucide-react';
import type { NavTabId } from '../../types';
import type { UserRole } from '../../types/auth';

interface SidebarProps {
  activeTab: NavTabId;
  onSelectTab: (tab: NavTabId) => void;
  backendOnline: boolean;
  dbStatus: string;
  dbDetails?: string;
  userName?: string;
  userRole?: UserRole;
  onOpenProfile?: () => void;
  onOpenAdmin?: () => void;
  onLogout?: () => void;
}

interface NavItem {
  id: NavTabId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  badge?: string;
  category: string;
}

const NAV_ITEMS: NavItem[] = [
  {
    id: 'dashboard',
    label: 'Dashboard',
    icon: LayoutDashboard,
    category: 'Overview',
  },
  {
    id: 'chest-xray',
    label: 'Chest X-ray Analysis',
    icon: FileHeart,
    badge: 'Active',
    category: 'Imaging Modalities',
  },
  {
    id: 'brain-mri',
    label: 'Brain MRI Analysis',
    icon: Brain,
    badge: 'Active',
    category: 'Imaging Modalities',
  },
  {
    id: 'skin-lesion',
    label: 'Skin Lesion Analysis',
    icon: Microscope,
    badge: 'Active',
    category: 'Imaging Modalities',
  },
  {
    id: 'yolo-detection',
    label: 'YOLO Detection',
    icon: Crosshair,
    badge: 'Active',
    category: 'Imaging Modalities',
  },
  {
    id: 'clinical-ml',
    label: 'Clinical ML',
    icon: TableProperties,
    badge: 'Active',
    category: 'Predictive & Tabular',
  },
  {
    id: 'explainable-ai',
    label: 'Explainable AI',
    icon: Eye,
    badge: 'Active',
    category: 'Interpretability & Copilot',
  },
  {
    id: 'research-assistant',
    label: 'Medical Research Assistant',
    icon: Bot,
    badge: 'Active',
    category: 'Interpretability & Copilot',
  },
  {
    id: 'model-evaluation',
    label: 'Model Evaluation',
    icon: BarChart3,
    badge: 'Live',
    category: 'Research Governance',
  },
  {
    id: 'analysis-history',
    label: 'Analysis History',
    icon: History,
    category: 'Research Governance',
  },
  {
    id: 'settings',
    label: 'Settings',
    icon: Settings,
    category: 'Research Governance',
  },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  backendOnline,
  dbStatus,
  dbDetails,
  userName,
  userRole,
  onOpenProfile,
  onOpenAdmin,
  onLogout,
}) => {
  const categories = Array.from(new Set(NAV_ITEMS.map((item) => item.category)));

  return (
    <aside className="relative w-64 bg-gradient-to-b from-[#014BAA] via-[#013880] to-[#021E47] text-[#F8F3F0] flex flex-col h-screen shrink-0 sticky top-0 select-none shadow-2xl border-r border-white/15 z-20 overflow-hidden">
      {/* Subtle Sidebar Atmospheric Glow */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-0">
        <div className="absolute -top-20 -left-16 w-56 h-56 rounded-full bg-[#38BDF8]/20 blur-[60px]" />
        <div className="absolute bottom-24 -right-20 w-56 h-56 rounded-full bg-[#0D9488]/20 blur-[65px]" />
      </div>
      <div className="relative z-10 flex flex-col h-full">
      {/* Brand Header */}
      <div className="p-5 border-b border-white/10 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl overflow-hidden bg-white/10 p-0.5 border border-white/25 shadow-md shadow-black/20 shrink-0">
            <img
              src="/logo.png"
              alt="MediVision AI Logo"
              className="w-full h-full object-cover rounded-[10px]"
            />
          </div>
          <div>
            <h1 className="font-bold text-base tracking-tight text-[#F8F3F0] flex items-center gap-1.5">
              MediVision <span className="text-[#F8F3F0]/90 font-light">AI</span>
            </h1>
            <p className="text-[10px] text-[#F8F3F0]/70 font-semibold tracking-wider uppercase">
              Clinical Research Platform
            </p>
          </div>
        </div>
      </div>

      {/* Navigation List */}
      <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
        {categories.map((category) => (
          <div key={category} className="space-y-1">
            <h3 className="px-3 text-[10px] font-bold tracking-wider text-[#F8F3F0]/60 uppercase">
              {category}
            </h3>
            <div className="mt-1 space-y-0.5">
              {NAV_ITEMS.filter((item) => item.category === category).map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;

                return (
                  <button
                    key={item.id}
                    onClick={() => onSelectTab(item.id)}
                    className={`w-full flex items-center justify-between px-3 py-2 rounded-xl text-xs transition-all duration-150 group ${
                      isActive
                        ? 'bg-[#F8F3F0] text-[#014BAA] font-bold shadow-md shadow-black/15 translate-x-1'
                        : 'text-[#F8F3F0]/85 hover:text-white hover:bg-white/10 font-medium'
                    }`}
                  >
                    <div className="flex items-center gap-2.5 truncate">
                      <Icon
                        className={`h-4 w-4 shrink-0 transition-colors ${
                          isActive ? 'text-[#014BAA]' : 'text-[#F8F3F0]/75 group-hover:text-white'
                        }`}
                      />
                      <span className="truncate">{item.label}</span>
                    </div>

                    <div className="flex items-center gap-1.5">
                      {item.badge && (
                        <span
                          className={`text-[9px] px-1.5 py-0.5 rounded tracking-wide font-semibold ${
                            isActive
                              ? 'bg-[#014BAA]/15 text-[#014BAA]'
                              : 'bg-white/15 text-[#F8F3F0]/90 group-hover:bg-white/20'
                          }`}
                        >
                          {item.badge}
                        </span>
                      )}
                      {isActive && <ChevronRight className="h-3 w-3 text-[#014BAA]" />}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Account Actions & System Status Footer */}
      <div className="p-3 border-t border-white/10 bg-black/20 space-y-2 shrink-0">
        {(onOpenProfile || onOpenAdmin || onLogout) && (
          <div className="space-y-1 pb-2 border-b border-white/10">
            {onOpenProfile && (
              <button
                onClick={onOpenProfile}
                className="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-[#F8F3F0]/90 hover:bg-white/10"
              >
                <span className="flex items-center gap-2 truncate">
                  <UserCircle className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate">{userName || 'My Profile'}</span>
                </span>
                {userRole && (
                  <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-white/15">{userRole}</span>
                )}
              </button>
            )}
            {userRole === 'ADMIN' && onOpenAdmin && (
              <button
                onClick={onOpenAdmin}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-amber-200 hover:bg-white/10"
              >
                <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                <span>Admin Console</span>
              </button>
            )}
            {onLogout && (
              <button
                onClick={onLogout}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-[11px] font-semibold text-rose-200 hover:bg-rose-500/20"
              >
                <LogOut className="h-3.5 w-3.5 shrink-0" />
                <span>Sign Out</span>
              </button>
            )}
          </div>
        )}
        <div className="flex items-center justify-between text-[11px] px-2.5 py-1.5 rounded-lg bg-black/20 border border-white/10">
          <span className="text-[#F8F3F0]/90 flex items-center gap-1.5">
            <span
              className={`w-2 h-2 rounded-full ${
                backendOnline ? 'bg-emerald-400 animate-status-pulse' : 'bg-rose-400'
              }`}
            />
            FastAPI Server
          </span>
          <span className={backendOnline ? 'text-emerald-300 font-mono text-[10px] font-semibold' : 'text-rose-300 font-mono text-[10px]'}>
            {backendOnline ? 'Online' : 'Offline'}
          </span>
        </div>

        {(() => {
          const isDbConnected = dbStatus === 'connected';
          const isDbUnconfigured = !isDbConnected && (
            (dbDetails || '').toLowerCase().includes('not configured') ||
            (dbDetails || '').toLowerCase().includes('waiting for atlas')
          );
          const dbLabel = isDbConnected ? 'Atlas Connected' : isDbUnconfigured ? 'Unconfigured' : 'Disconnected';
          const dbColor = isDbConnected ? 'text-emerald-300 font-semibold' : isDbUnconfigured ? 'text-amber-300' : 'text-rose-300';
          const dbDotColor = isDbConnected ? 'bg-emerald-400' : isDbUnconfigured ? 'bg-amber-400' : 'bg-rose-400';

          return (
            <div
              title={dbDetails || `MongoDB: ${dbLabel}`}
              className="flex items-center justify-between text-[11px] px-2.5 py-1.5 rounded-lg bg-black/20 border border-white/10"
            >
              <span className="text-[#F8F3F0]/90 flex items-center gap-1.5">
                <span className={`w-2 h-2 rounded-full ${dbDotColor}`} />
                <Database className="h-3 w-3 text-[#F8F3F0]/70" />
                MongoDB
              </span>
              <span className={`${dbColor} font-mono text-[10px] truncate max-w-[100px]`}>
                {dbLabel}
              </span>
            </div>
          );
        })()}
      </div>
      </div>
    </aside>
  );
};
