import React, { useMemo } from 'react';
import { DollarSign, RefreshCw } from 'lucide-react';
import ChartCanvas from '../ChartCanvas';
import { colorFor, darkScales } from '../../utils/chartConfig';

export default function TransactionFrictionTab({ appData }) {
  const { levels_bps: levels, series } = appData.cost_sensitivity;
  const rows = appData.results_table.filter((r) => r.category !== 'Diagnostic');

  const costConfig = useMemo(() => ({
    type: 'line',
    data: {
      labels: levels.map((c) => `${c} bps`),
      datasets: Object.entries(series).map(([name, values], i) => ({
        label: name,
        data: values,
        borderColor: colorFor(name, i),
        backgroundColor: colorFor(name, i),
        borderWidth: name.startsWith('PPO') ? 2.2 : 1.6,
        borderDash: name.startsWith('PPO') ? [] : [5, 4],
        pointRadius: 3,
        tension: 0.15,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } } },
      scales: darkScales((v) => Number(v).toFixed(2)),
    },
  }), [levels, series]);

  const turnoverConfig = useMemo(() => ({
    type: 'bar',
    data: {
      labels: rows.map((r) => r.name),
      datasets: [{
        label: 'Average one-way daily turnover',
        data: rows.map((r) => r.turnover.mean * 100),
        backgroundColor: rows.map((r, i) => colorFor(r.name, i)),
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.parsed.x.toFixed(2)}% of portfolio per day` } } },
      scales: {
        x: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { callback: (v) => `${v}%` } },
        y: { grid: { display: false }, ticks: { font: { size: 11 } } },
      },
    },
  }), [rows]);

  return (
    <div className="tab-pane active">
      <section className="dashboard-grid-2col">
        <div className="panel-card">
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><DollarSign size={18} color="#fbbf24" /> Sharpe ratio vs. transaction cost</div>
              <span className="panel-subtitle">
                PPO models were trained at 10 bps and re-evaluated at each cost (mean over seeds); baselines are re-simulated.
                Steeper lines mean the strategy depends more on cheap trading.
              </span>
            </div>
          </div>
          <ChartCanvas config={costConfig} height={380} />
        </div>
        <div className="panel-card">
          <div className="panel-header">
            <div className="panel-title-group">
              <div className="panel-title"><RefreshCw size={18} color="#38bdf8" /> How much each strategy trades</div>
              <span className="panel-subtitle">Average one-way turnover per day on the test period</span>
            </div>
          </div>
          <ChartCanvas config={turnoverConfig} height={380} />
        </div>
      </section>
    </div>
  );
}
