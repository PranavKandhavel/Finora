import React, { useMemo } from 'react';
import { FlaskConical, Scale, SlidersHorizontal, Network } from 'lucide-react';
import ChartCanvas from '../ChartCanvas';
import { num } from '../../utils/chartConfig';

/** Statistical evidence: significance tests, validation tuning, proxy-task IC and the positive control. */
export default function ModelAblationsTab({ appData }) {
  const { significance, alpha_tuning: tuning, proxy_ic: ic, results_table: rows } = appData;
  const oracle = rows.find((r) => r.category === 'Diagnostic');

  const diffConfig = useMemo(() => {
    const items = significance;
    return {
      type: 'bar',
      data: {
        labels: items.map((t) => t.comparison),
        datasets: [{
          label: 'ΔSharpe',
          data: items.map((t) => t.sharpe_diff),
          backgroundColor: items.map((t) => (t.p_value < 0.05 ? (t.sharpe_diff > 0 ? '#10b981' : '#f43f5e') : 'rgba(148,163,184,0.55)')),
        }, {
          type: 'line',
          label: '95% CI low',
          data: items.map((t) => t.ci_low),
          borderWidth: 0, pointStyle: 'line', pointRadius: 6, pointBorderColor: '#e2e8f0', showLine: false,
        }, {
          type: 'line',
          label: '95% CI high',
          data: items.map((t) => t.ci_high),
          borderWidth: 0, pointStyle: 'line', pointRadius: 6, pointBorderColor: '#e2e8f0', showLine: false,
        }],
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { grid: { color: 'rgba(255,255,255,0.05)' }, title: { display: true, text: 'Difference in annualized Sharpe ratio' } },
          y: { ticks: { font: { size: 11 } }, grid: { display: false } },
        },
      },
    };
  }, [significance]);

  return (
    <div className="tab-pane active">
      <section className="panel-card full-width">
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title"><Scale size={18} color="#fbbf24" /> Are the differences real? Paired block-bootstrap tests</div>
            <span className="panel-subtitle">
              Each bar is the Sharpe difference between two strategies on the same 504 test days (PPO = 5-seed ensemble).
              Green/red bars are significant at 5%; grey bars are not distinguishable from zero. Ticks mark the 95% CI.
            </span>
          </div>
        </div>
        <ChartCanvas config={diffConfig} height={Math.max(320, significance.length * 30)} />
        <div className="table-responsive" style={{ marginTop: '1rem' }}>
          <table className="data-table">
            <thead><tr><th>Comparison</th><th>ΔSharpe</th><th>95% CI</th><th>p-value</th></tr></thead>
            <tbody>
              {significance.map((t) => (
                <tr key={t.comparison}>
                  <td>{t.comparison}</td>
                  <td className="mono">{t.sharpe_diff >= 0 ? '+' : ''}{num(t.sharpe_diff)}</td>
                  <td className="mono">[{num(t.ci_low)}, {num(t.ci_high)}]</td>
                  <td className="mono" style={{ color: t.p_value < 0.05 ? '#10b981' : '#94a3b8' }}>{num(t.p_value, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="dashboard-grid-2col">
        <div className="panel-card">
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><SlidersHorizontal size={18} color="#38bdf8" /> Validation-only tuning of α</div>
              <span className="panel-subtitle">Mean 2022 validation Sharpe; the test period was never used for any choice</span>
            </div>
          </div>
          <div className="table-responsive">
            <table className="data-table">
              <thead><tr><th>Variant</th>{tuning.grid.map((a) => <th key={a}>α = {a}</th>)}<th>Selected</th></tr></thead>
              <tbody>
                {Object.entries(tuning.val_sharpe).map(([name, grid]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    {tuning.grid.map((a) => (
                      <td key={a} className="mono" style={{ color: Number(tuning.selected[name]) === a ? '#fbbf24' : undefined }}>
                        {num(grid[String(a)])}
                      </td>
                    ))}
                    <td className="mono">{tuning.selected[name]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel-card">
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><Network size={18} color="#a78bfa" /> GNN proxy task: rank IC</div>
              <span className="panel-subtitle">
                Spearman correlation between predicted and realized same-day returns across the 20 stocks, using only t−1 inputs.
                |t| &lt; 2 means no reliable predictive signal.
              </span>
            </div>
          </div>
          <div className="table-responsive">
            <table className="data-table">
              <thead><tr><th>Encoder</th><th>Val IC</th><th>Val t</th><th>Test IC</th><th>Test t</th></tr></thead>
              <tbody>
                {Object.entries(ic).map(([k, v]) => (
                  <tr key={k}>
                    <td style={{ textTransform: 'uppercase' }}>{k}</td>
                    <td className="mono">{num(v.val.mean_ic, 4)}</td>
                    <td className="mono">{num(v.val.t_stat)}</td>
                    <td className="mono">{num(v.test.mean_ic, 4)}</td>
                    <td className="mono">{num(v.test.t_stat)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {oracle && (
        <section className="panel-card full-width">
          <div className="callout">
            <div className="callout-title"><FlaskConical size={16} /> Positive control</div>
            <div className="callout-body">
              An agent that is (impossibly) shown each day&apos;s actual returns reaches a test Sharpe of{' '}
              <b>{num(oracle.sharpe.mean)}</b> with the same PPO settings. The RL pipeline therefore learns when a real signal exists,
              so the null results for the graph variants reflect a lack of predictive signal in the inputs, not a broken agent.
              This agent is a diagnostic only and is never a candidate strategy.
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
