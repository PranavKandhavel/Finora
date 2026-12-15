import React from 'react';
import { Download, FileText, Home } from 'lucide-react';

export default function Header({ meta, onExportCsv, onExportJson, onNavigateHome }) {
  const period = meta?.test_period;
  return (
    <header className="top-nav">
      <div
        className="brand-section"
        onClick={onNavigateHome}
        style={{ cursor: onNavigateHome ? 'pointer' : 'default' }}
        title="Return to landing page"
      >
        <div className="brand-logo">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M3 3v18h18" />
            <path d="m19 9-5 5-4-4-3 3" />
            <circle cx="19" cy="9" r="2" fill="currentColor" />
          </svg>
        </div>
        <div className="brand-title">
          <h1>Finora</h1>
          <span className="brand-badge">GNN + RL portfolio study</span>
        </div>
      </div>

      <div className="nav-controls">
        {onNavigateHome && (
          <button type="button" className="btn-secondary" onClick={onNavigateHome} style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Home size={14} />
            <span>Home</span>
          </button>
        )}
        {period && (
          <div className="badge-tag">
            <span className="badge-dot" />
            <span>Out-of-sample test: {period.start} to {period.end} ({period.days} days)</span>
          </div>
        )}
        <button type="button" className="btn-secondary" onClick={onExportCsv} title="Download the results table as CSV">
          <FileText size={14} />
          CSV
        </button>
        <button type="button" className="btn-secondary" onClick={onExportJson} title="Download all dashboard data as JSON">
          <Download size={14} />
          JSON
        </button>
      </div>
    </header>
  );
}
