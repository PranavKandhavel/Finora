import React, { useState, useEffect, useCallback } from 'react';
import Header from './components/Header';
import TabsNav from './components/TabsNav';
import ExecutiveCockpitTab from './components/tabs/ExecutiveCockpitTab';
import NetworkGraphTab from './components/tabs/NetworkGraphTab';
import AllocationsTab from './components/tabs/AllocationsTab';
import TransactionFrictionTab from './components/tabs/TransactionFrictionTab';
import SimulatorTab from './components/tabs/SimulatorTab';
import ModelAblationsTab from './components/tabs/ModelAblationsTab';
import Footer from './components/Footer';
import LandingPage from './components/LandingPage';
import { fetchAllData } from './api/finoraApi';

export default function App() {
  const [appData, setAppData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('tab-cockpit');
  const [currentView, setCurrentView] = useState('landing'); // 'landing' | 'dashboard'

  // Load dataset
  const loadData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchAllData();
      setAppData(data);
    } catch (err) {
      console.error('Failed to load Finora data:', err);
      setError('Could not load the results data.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Export CSV handler
  const handleExportCsv = useCallback(() => {
    if (!appData?.results_table) return;

    let csv = 'strategy,category,alpha,n_seeds,sharpe_mean,sharpe_std,sharpe_ci_low,sharpe_ci_high,ann_return_mean,volatility_mean,max_drawdown_mean,sortino_mean,turnover_mean\n';
    appData.results_table.forEach((r) => {
      csv += `"${r.name}",${r.category},${r.alpha ?? ''},${r.n_seeds},${r.sharpe.mean},${r.sharpe.std},${r.sharpe_ci[0]},${r.sharpe_ci[1]},${r.ann_return.mean},${r.volatility.mean},${r.max_drawdown.mean},${r.sortino.mean},${r.turnover.mean}\n`;
    });

    const blob = new Blob([csv], { type: 'text/csv' });
    downloadBlob(blob, 'finora_strategy_comparison.csv');
  }, [appData]);

  // Export JSON handler
  const handleExportJson = useCallback(() => {
    if (!appData) return;
    const blob = new Blob([JSON.stringify(appData, null, 2)], { type: 'application/json' });
    downloadBlob(blob, 'finora_model_evaluation.json');
  }, [appData]);

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  if (currentView === 'landing') {
    return (
      <LandingPage onEnterDashboard={() => setCurrentView('dashboard')} />
    );
  }

  return (
    <div className="app-container">
      <Header
        meta={appData?.meta}
        onExportCsv={handleExportCsv}
        onExportJson={handleExportJson}
        onNavigateHome={() => setCurrentView('landing')}
      />

      <TabsNav activeTab={activeTab} setActiveTab={setActiveTab} />

      {loading && (
        <div style={{ textAlign: 'center', padding: '6rem 0', color: '#fbbf24' }}>
          <div style={{ fontSize: '2rem', marginBottom: '1rem', animation: 'spin 1s linear infinite' }}>⟳</div>
          <div style={{ fontFamily: "'Outfit', sans-serif", fontSize: '1.2rem', fontWeight: 600 }}>
            Loading Finora results...
          </div>
          <div style={{ color: '#94a3b8', fontSize: '0.85rem', marginTop: '0.5rem' }}>
            Out-of-sample results, correlations and allocations
          </div>
        </div>
      )}

      {error && !loading && (
        <div style={{ textAlign: 'center', padding: '4rem 0', color: '#f43f5e' }}>
          <div style={{ fontSize: '1.2rem', fontWeight: 700, marginBottom: '0.5rem' }}>{error}</div>
          <button
            type="button"
            className="btn-secondary"
            onClick={loadData}
            style={{ marginTop: '1rem' }}
          >
            Retry Connection
          </button>
        </div>
      )}

      {!loading && appData && (
        <main>
          {activeTab === 'tab-cockpit' && (
            <ExecutiveCockpitTab appData={appData} />
          )}
          {activeTab === 'tab-evidence' && (
            <ModelAblationsTab appData={appData} />
          )}
          {activeTab === 'tab-network' && (
            <NetworkGraphTab appData={appData} />
          )}
          {activeTab === 'tab-weights' && (
            <AllocationsTab appData={appData} />
          )}
          {activeTab === 'tab-friction' && (
            <TransactionFrictionTab appData={appData} />
          )}
          {activeTab === 'tab-simulator' && (
            <SimulatorTab appData={appData} />
          )}
        </main>
      )}

      <Footer />
    </div>
  );
}
