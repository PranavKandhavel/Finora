import React, { useMemo, useState } from 'react';
import { Activity, Award, ShieldAlert, TrendingUp, RefreshCw, Lightbulb } from 'lucide-react';
import ChartCanvas from '../ChartCanvas';
import { colorFor, darkScales, meanStd, num, pct } from '../../utils/chartConfig';

const DEFAULT_ACTIVE = ['Buy & Hold', 'Equal Weight (Daily)', 'Mean-Variance', 'PPO (returns only)', 'PPO + GAT'];
const TAGS = { Baseline: 'tag-baseline', RL: 'tag-proposed', Diagnostic: 'tag-ablation' };

export default function ExecutiveCockpitTab({ appData }) {
  const { dates, strategies } = appData.trajectories_test;
  const rows = appData.results_table;
  const names = rows.map((r) => r.name);
  const [active, setActive] = useState(DEFAULT_ACTIVE.filter((n) => strategies[n]));
  const [focus, setFocus] = useState(names.includes('PPO + GAT') ? 'PPO + GAT' : names[0]);

  const toggle = (name) =>
    setActive((prev) => (prev.includes(name) ? (prev.length > 1 ? prev.filter((n) => n !== name) : prev) : [...prev, name]));

  const equityConfig = useMemo(() => ({
    type: 'line',
    data: {
      labels: dates,
      datasets: active.map((n, i) => ({
        label: strategies[n].label,
        data: strategies[n].portfolio_value,
        borderColor: colorFor(n, i),
        borderWidth: n.startsWith('PPO') ? 2.4 : 1.6,
        borderDash: strategies[n].category === 'Diagnostic' ? [5, 4] : [],
        pointRadius: 0,
        tension: 0.1,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(3)} (${((c.parsed.y - 1) * 100).toFixed(1)}%)` } },
      },
      scales: darkScales((v) => Number(v).toFixed(2)),
    },
  }), [active, dates, strategies]);

  const drawdownConfig = useMemo(() => ({
    type: 'line',
    data: {
      labels: dates,
      datasets: active.map((n, i) => ({
        label: strategies[n].label,
        data: strategies[n].drawdown.map((v) => v * 100),
        borderColor: colorFor(n, i),
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.1,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(2)}%` } } },
      scales: darkScales((v) => `${Number(v).toFixed(0)}%`),
    },
  }), [active, dates, strategies]);

  const f = rows.find((r) => r.name === focus) || rows[0];
  const seedNote = f.n_seeds > 1 ? `mean ± std over ${f.n_seeds} seeds` : 'deterministic baseline';
  const meta = appData.meta;

  return (
    <div className="tab-pane active">
      <section className="panel-card full-width">
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title"><Lightbulb size={18} color="#fbbf24" /> Key findings (out-of-sample test)</div>
            <span className="panel-subtitle">
              {meta.test_period.start} to {meta.test_period.end} · {meta.test_period.days} trading days ·{' '}
              {meta.transaction_cost_bps} bps per unit traded · Sharpe uses excess returns over the 3-month T-bill
            </span>
          </div>
        </div>
        <ul style={{ margin: 0, paddingLeft: '1.2rem', lineHeight: 1.7, color: '#cbd5e1' }}>
          {appData.findings.map((t) => <li key={t}>{t}</li>)}
        </ul>
      </section>

      <section className="panel-card full-width" style={{ paddingBottom: '0.5rem' }}>
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title"><Award size={18} color="#10b981" /> Strategy snapshot</div>
            <span className="panel-subtitle">Pick a strategy to see its test metrics ({seedNote})</span>
          </div>
          <select className="sim-select" value={focus} onChange={(e) => setFocus(e.target.value)} style={{ maxWidth: 340 }}>
            {names.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </div>
        <div className="kpi-grid">
          <Kpi icon={Award} title="Sharpe ratio" value={meanStd(f.sharpe)} sub={`95% CI ${num(f.sharpe_ci[0])} to ${num(f.sharpe_ci[1])}`} />
          <Kpi icon={TrendingUp} title="Annualized return" value={meanStd(f.ann_return, pct)} sub={`Sortino ${meanStd(f.sortino)}`} />
          <Kpi icon={Activity} title="Volatility" value={meanStd(f.volatility, pct)} sub="annualized" />
          <Kpi icon={ShieldAlert} title="Max drawdown" value={meanStd(f.max_drawdown, pct)} sub="peak to trough" />
          <Kpi icon={RefreshCw} title="Daily turnover" value={meanStd(f.turnover, (x) => num(x, 4))} sub="one-way, average" />
        </div>
      </section>

      <section className="panel-card full-width">
        <div>
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><Activity size={18} color="#fbbf24" /> Growth of $1 (test period)</div>
              <span className="panel-subtitle">PPO lines are the equal-capital ensemble of the seed models; all start in cash and pay entry costs</span>
            </div>
          </div>
          <div className="filter-pills" style={{ marginBottom: '1rem', display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {names.map((n, i) => (
              <button key={n} type="button" className={`filter-pill ${active.includes(n) ? 'active' : ''}`} onClick={() => toggle(n)}>
                <span className="pill-color" style={{ background: colorFor(n, i) }} />
                {n}
              </button>
            ))}
          </div>
          <ChartCanvas config={equityConfig} height={380} />
        </div>
      </section>

      <section className="panel-card full-width">
        <div>
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><ShieldAlert size={18} color="#f43f5e" /> Drawdown</div>
              <span className="panel-subtitle">Loss from running peak (%)</span>
            </div>
          </div>
          <ChartCanvas config={drawdownConfig} height={260} />
        </div>
      </section>

      <section className="panel-card full-width">
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title"><Award size={18} color="#10b981" /> Results table</div>
            <span className="panel-subtitle">
              PPO rows: mean ± std over seeds {meta.seeds.join(', ')}; Sharpe CI from a block bootstrap of the seed ensemble.
              α is the residual tilt strength chosen on the 2022 validation year.
            </span>
          </div>
        </div>
        <div className="table-responsive">
          <table className="data-table">
            <thead>
              <tr>
                <th>Strategy</th><th>Sharpe</th><th>Sharpe 95% CI</th><th>Ann. return</th><th>Volatility</th>
                <th>Max drawdown</th><th>Sortino</th><th>Turnover</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={r.name}>
                  <td>
                    <div className="strategy-badge" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span className="strategy-dot" style={{ background: colorFor(r.name, i) }} />
                      <span style={{ fontWeight: 600 }}>{r.name}</span>
                      {r.alpha !== null && r.category !== 'Baseline' && <span className="mono" style={{ color: '#94a3b8' }}>α={r.alpha}</span>}
                      <span className={`tag-label ${TAGS[r.category]}`}>{r.category}</span>
                    </div>
                  </td>
                  <td className="mono" style={{ fontWeight: 700, color: '#f8fafc' }}>{meanStd(r.sharpe)}</td>
                  <td className="mono" style={{ color: '#94a3b8' }}>[{num(r.sharpe_ci[0])}, {num(r.sharpe_ci[1])}]</td>
                  <td className="mono" style={{ color: '#10b981' }}>{meanStd(r.ann_return, pct)}</td>
                  <td className="mono" style={{ color: '#f59e0b' }}>{meanStd(r.volatility, pct)}</td>
                  <td className="mono" style={{ color: '#f43f5e' }}>{meanStd(r.max_drawdown, pct)}</td>
                  <td className="mono">{meanStd(r.sortino)}</td>
                  <td className="mono" style={{ color: '#94a3b8' }}>{num(r.turnover.mean, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function Kpi({ icon: Icon, title, value, sub }) {
  return (
    <div className="kpi-card" style={{ '--card-accent': '#fbbf24' }}>
      <div className="kpi-header">
        <span className="kpi-title">{title}</span>
        <div className="kpi-icon"><Icon size={18} /></div>
      </div>
      <div className="kpi-value" style={{ fontSize: '1.5rem' }}>{value}</div>
      <div className="kpi-meta"><span>{sub}</span></div>
    </div>
  );
}
