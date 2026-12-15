import React, { useCallback, useMemo, useState } from 'react';
import { Play, Info } from 'lucide-react';
import ChartCanvas from '../ChartCanvas';
import { runSimulation } from '../../api/finoraApi';
import { darkScales, num } from '../../utils/chartConfig';

const STRATEGIES = [
  { id: 'momentum_tilt', label: 'Momentum tilt on equal weight (same residual form as the RL policy)' },
  { id: 'equal_weight', label: 'Equal weight, periodically rebalanced' },
  { id: 'buy_and_hold', label: 'Buy & hold (equal weight on day one)' },
  { id: 'momentum_top5', label: 'Momentum: top 5 stocks by trailing return' },
  { id: 'inverse_volatility', label: 'Inverse volatility' },
];
const SECTORS = ['Technology', 'Financials', 'Energy', 'Utilities', 'Real Estate'];

export default function SimulatorTab({ appData }) {
  const [form, setForm] = useState({
    strategy: 'momentum_tilt', initial_capital: 100000, transaction_cost_bps: 10,
    rebalance_interval: 5, lookback: 60, alpha: 0.5,
  });
  const [tilts, setTilts] = useState(Object.fromEntries(SECTORS.map((s) => [s, 1])));
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const set = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.type === 'select-one' ? e.target.value : Number(e.target.value) }));

  const simulate = useCallback(async () => {
    setLoading(true);
    setError(null);
    const useTilts = SECTORS.some((s) => tilts[s] !== 1);
    const res = await runSimulation({ ...form, sector_tilts: useTilts ? tilts : null });
    if (res.ok) setResult(res.data);
    else { setResult(null); setError(res.error); }
    setLoading(false);
  }, [form, tilts]);

  const benchmark = appData.trajectories_test.strategies['Buy & Hold'];
  const config = useMemo(() => {
    if (!result) return null;
    return {
      type: 'line',
      data: {
        labels: result.dates,
        datasets: [
          { label: 'Simulated strategy', data: result.portfolio_value, borderColor: '#fbbf24', borderWidth: 2.2, pointRadius: 0, tension: 0.1 },
          { label: 'Buy & Hold (research baseline)', data: benchmark.portfolio_value.map((v) => v * form.initial_capital),
            borderColor: '#e2e8f0', borderDash: [5, 4], borderWidth: 1.4, pointRadius: 0, tension: 0.1 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: { legend: { position: 'top' }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: $${Math.round(c.parsed.y).toLocaleString()}` } } },
        scales: darkScales((v) => `$${Math.round(v / 1000)}k`),
      },
    };
  }, [result, benchmark, form.initial_capital]);

  const m = result?.metrics;

  return (
    <div className="tab-pane active">
      <section className="panel-card full-width">
        <div className="callout" style={{ marginBottom: '1rem' }}>
          <div className="callout-title"><Info size={16} /> What this simulator is</div>
          <div className="callout-body">
            A what-if replay of the {appData.meta.test_period.start} to {appData.meta.test_period.end} test period using transparent,
            rule-based strategies and the same backtest engine and cost model as the research code. It does <b>not</b> run the trained
            PPO or GNN models; their results are on the Results and Evidence tabs.
          </div>
        </div>
        <div className="sim-controls" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '1rem' }}>
          <Field label="Strategy">
            <select className="sim-select" value={form.strategy} onChange={set('strategy')}>
              {STRATEGIES.map((s) => <option key={s.id} value={s.id}>{s.label}</option>)}
            </select>
          </Field>
          <Field label="Initial capital ($)">
            <input className="sim-input" type="number" min={1} value={form.initial_capital} onChange={set('initial_capital')} />
          </Field>
          <Field label={`Transaction cost: ${form.transaction_cost_bps} bps`}>
            <input className="sim-slider" type="range" min={0} max={50} step={1} value={form.transaction_cost_bps} onChange={set('transaction_cost_bps')} />
          </Field>
          <Field label="Rebalance every">
            <select className="sim-select" value={form.rebalance_interval} onChange={(e) => setForm((f) => ({ ...f, rebalance_interval: Number(e.target.value) }))}
              disabled={form.strategy === 'buy_and_hold'}>
              <option value={1}>1 day</option><option value={5}>5 days (weekly)</option><option value={21}>21 days (monthly)</option>
            </select>
          </Field>
          <Field label={`Lookback: ${form.lookback} days`}>
            <input className="sim-slider" type="range" min={20} max={252} step={1} value={form.lookback} onChange={set('lookback')}
              disabled={['equal_weight', 'buy_and_hold'].includes(form.strategy)} />
          </Field>
          <Field label={`Tilt strength α: ${form.alpha.toFixed(2)}`}>
            <input className="sim-slider" type="range" min={0} max={2} step={0.05} value={form.alpha} onChange={set('alpha')}
              disabled={form.strategy !== 'momentum_tilt'} />
          </Field>
        </div>
        <div style={{ marginTop: '1rem' }}>
          <div className="control-label" style={{ marginBottom: 6 }}>Sector tilts (multiplier on each sector&apos;s weights; 1 = neutral, 0 = exclude)</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '0.75rem' }}>
            {SECTORS.map((s) => (
              <Field key={s} label={`${s}: ${tilts[s].toFixed(1)}×`}>
                <input className="sim-slider" type="range" min={0} max={3} step={0.1} value={tilts[s]}
                  onChange={(e) => setTilts((t) => ({ ...t, [s]: Number(e.target.value) }))} />
              </Field>
            ))}
          </div>
        </div>
        <button type="button" className="btn-primary" onClick={simulate} disabled={loading} style={{ marginTop: '1.25rem' }}>
          <Play size={14} /> {loading ? 'Running…' : 'Run simulation'}
        </button>
        {error && <div style={{ marginTop: '1rem', color: '#f43f5e' }}>{error}</div>}
      </section>

      {result && (
        <>
          <section className="kpi-grid">
            {[
              ['Final value', `$${Math.round(m['Final Portfolio Value']).toLocaleString()}`],
              ['Annualized return', `${num(m['Annualized Return'])}%`],
              ['Sharpe (excess of T-bill)', num(m['Sharpe Ratio'])],
              ['Max drawdown', `${num(m['Max Drawdown'])}%`],
              ['Avg. daily turnover', num(m['Average Turnover'], 4)],
            ].map(([t, v]) => (
              <div key={t} className="kpi-card" style={{ '--card-accent': '#fbbf24' }}>
                <div className="kpi-header"><span className="kpi-title">{t}</span></div>
                <div className="kpi-value" style={{ fontSize: '1.5rem' }}>{v}</div>
              </div>
            ))}
          </section>
          <section className="panel-card full-width">
            <ChartCanvas config={config} height={380} />
          </section>
        </>
      )}
    </div>
  );
}

function Field({ label, children }) {
  return (
    <div className="control-group">
      <label className="control-label" style={{ fontSize: '0.8rem', color: '#94a3b8', fontWeight: 600 }}>{label}</label>
      {children}
    </div>
  );
}
