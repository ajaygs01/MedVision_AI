import React from 'react';

interface AmbientBackgroundProps {
  variant?: 'dashboard' | 'auth';
}

export const AmbientBackground: React.FC<AmbientBackgroundProps> = ({ variant = 'dashboard' }) => {
  const isAuth = variant === 'auth';

  return (
    <div
      aria-hidden="true"
      className={`fixed inset-0 pointer-events-none overflow-hidden z-0 ${
        isAuth ? 'bg-medical-aurora-auth' : 'bg-medical-aurora-dashboard'
      }`}
    >
      {/* Flowing Aurora Light Orbs */}
      <div
        className={`absolute -top-40 -right-32 rounded-full blur-[110px] animate-float-slow ${
          isAuth
            ? 'w-[680px] h-[680px] bg-[#1E6BEB]/38'
            : 'w-[640px] h-[640px] bg-[#014BAA]/18'
        }`}
      />
      <div
        className={`absolute top-1/3 -left-40 rounded-full blur-[120px] animate-float-reverse ${
          isAuth
            ? 'w-[620px] h-[620px] bg-[#0D9488]/30'
            : 'w-[560px] h-[560px] bg-[#0D9488]/14'
        }`}
      />
      <div
        className={`absolute -bottom-44 right-1/4 rounded-full blur-[115px] animate-drift-soft ${
          isAuth
            ? 'w-[600px] h-[600px] bg-[#38BDF8]/25'
            : 'w-[540px] h-[540px] bg-[#3B82F6]/15'
        }`}
      />
      {!isAuth && (
        <div className="absolute top-12 left-1/3 w-[420px] h-[420px] rounded-full bg-[#6366F1]/8 blur-[120px] animate-drift-soft" />
      )}

      {/* Precision Medical Drafting Grid (faded toward edges) */}
      <div
        className={`absolute inset-0 bg-medical-grid ${
          isAuth ? 'opacity-45' : 'opacity-70'
        }`}
      />
      <div
        className={`absolute inset-0 bg-medical-fine-grid ${
          isAuth ? 'opacity-25' : 'opacity-40'
        }`}
      />

      {/* Subtle Concentric Diagnostic Rings (SVG) */}
      <svg
        className={`absolute -right-40 -bottom-40 w-[680px] h-[680px] ${
          isAuth ? 'text-white/12' : 'text-[#014BAA]/[0.07]'
        }`}
        viewBox="0 0 600 600"
        fill="none"
      >
        <circle cx="300" cy="300" r="90" stroke="currentColor" strokeWidth="1" strokeDasharray="4 6" />
        <circle cx="300" cy="300" r="155" stroke="currentColor" strokeWidth="1" />
        <circle cx="300" cy="300" r="220" stroke="currentColor" strokeWidth="0.9" strokeDasharray="2 8" />
        <circle cx="300" cy="300" r="285" stroke="currentColor" strokeWidth="0.8" />
        <line x1="300" y1="0" x2="300" y2="600" stroke="currentColor" strokeWidth="0.6" strokeDasharray="3 9" />
        <line x1="0" y1="300" x2="600" y2="300" stroke="currentColor" strokeWidth="0.6" strokeDasharray="3 9" />
      </svg>

      <svg
        className={`absolute -left-24 -top-24 w-[460px] h-[460px] ${
          isAuth ? 'text-teal-200/15' : 'text-[#0D9488]/[0.08]'
        }`}
        viewBox="0 0 400 400"
        fill="none"
      >
        <circle cx="200" cy="200" r="70" stroke="currentColor" strokeWidth="1" />
        <circle cx="200" cy="200" r="125" stroke="currentColor" strokeWidth="0.9" strokeDasharray="5 7" />
        <circle cx="200" cy="200" r="185" stroke="currentColor" strokeWidth="0.8" />
      </svg>

      {/* Subtle Soft Top Light Sheen */}
      <div
        className={`absolute inset-x-0 top-0 h-44 ${
          isAuth
            ? 'bg-gradient-to-b from-white/10 to-transparent'
            : 'bg-gradient-to-b from-white/60 to-transparent'
        }`}
      />
    </div>
  );
};
