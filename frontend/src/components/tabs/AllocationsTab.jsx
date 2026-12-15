import React, { useMemo, useState } from 'react';
import { PieChart } from 'lucide-react';
import ChartCanvas from '../ChartCanvas';
import { darkScales, hexToRgba } from '../../utils/chartConfig';

export default function AllocationsTab({ appData }) {
  const alloc = appData.allocations;
  const names = Object.keys(alloc.strategies);
  const [strategy, setStrategy] = useState(names[0]);
  const [idx, setIdx] = useState(alloc.dates.length - 1);
  const weights = alloc.strategies[strategy] || [];
  const sectors = Object.keys(alloc.sector_colors);

  const sectorSeries = useMemo(() => sectors.map((sec) => weights.map((row) =>
    row.reduce((acc, w, j) => acc + (alloc.sectors[alloc.tickers[j]] === sec ? w : 0), 0) * 100)), [weights, sectors, alloc]);

  const areaConfig = useMemo(() => ({
    type: 'line',
    data: {
      labels: alloc.dates,
      datasets: sectors.map((sec, k) => ({
        label: sec,
        data: sectorSeries[k],
        borderColor: alloc.sector_colors[sec],
        backgroundColor: hexToRgba(alloc.sector_colors[sec], 0.5),
        fill: true,
        borderWidth: 1,
        pointRadius: 0,
        tension: 0.2,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { position: 'top', labels: { boxWidth: 12 } }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.parsed.y.toFixed(1)}%` } } },
      scales: { ...darkScales((v) => `${v}%`), y: { ...darkScales((v) => `${v}%`).y, stacked: true, min: 0, max: 100 } },
    },
  }), [alloc, sectors, sectorSeries]);

  const snapshot = (weights[idx] || []).map((w, j) => ({ ticker: alloc.tickers[j], sector: alloc.sectors[alloc.tickers[j]], w }))
    .sort((a, b) => b.w - a.w);

  const barConfig = useMemo(() => ({
    type: 'bar',
    data: {
      labels: snapshot.map((s) => s.ticker),
      datasets: [{ data: snapshot.map((s) => s.w * 100), backgroundColor: snapshot.map((s) => alloc.sector_colors[s.sector]) }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => `${c.parsed.y.toFixed(2)}%` } } },
      scales: { x: { grid: { display: false } }, y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { callback: (v) => `${v}%` } } },
    },
  }), [snapshot, alloc]);

  return (
    <div className="tab-pane active">
      <section className="panel-card full-width">
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title"><PieChart size={18} color="#fbbf24" /> Sector exposure over the test period</div>
            <span className="panel-subtitle">Target weights chosen each day (sampled weekly). Equal weight is 20% per sector.</span>
          </div>
          <select className="sim-select" value={strategy} onChange={(e) => setStrategy(e.target.value)} style={{ maxWidth: 320 }}>
            {names.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        </div>
        <ChartCanvas config={areaConfig} height={340} />
      </section>

      <section className="panel-card full-width">
        <div className="panel-header">
          <div className="panel-title-group">
            <div className="panel-title">Holdings on {alloc.dates[idx]}</div>
            <span className="panel-subtitle">Drag to move through time</span>
          </div>
        </div>
        <input type="range" className="sim-slider" min={0} max={alloc.dates.length - 1} value={idx}
          onChange={(e) => setIdx(Number(e.target.value))} style={{ width: '100%', marginBottom: '1rem' }} />
        <ChartCanvas config={barConfig} height={280} />
      </section>
    </div>
  );
}
