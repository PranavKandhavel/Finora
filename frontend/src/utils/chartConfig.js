import { Chart, registerables } from 'chart.js';

Chart.register(...registerables);

Chart.defaults.color = '#94a3b8';
Chart.defaults.font.family = "'Inter', -apple-system, sans-serif";
Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(19, 23, 32, 0.95)';
Chart.defaults.plugins.tooltip.titleColor = '#f8fafc';
Chart.defaults.plugins.tooltip.titleFont = { family: "'Outfit', sans-serif", size: 13, weight: 'bold' };
Chart.defaults.plugins.tooltip.bodyColor = '#cbd5e1';
Chart.defaults.plugins.tooltip.bodyFont = { family: "'JetBrains Mono', monospace", size: 12 };
Chart.defaults.plugins.tooltip.borderColor = 'rgba(245, 158, 11, 0.4)';
Chart.defaults.plugins.tooltip.borderWidth = 1;
Chart.defaults.plugins.tooltip.padding = 12;
Chart.defaults.plugins.tooltip.boxPadding = 6;
Chart.defaults.plugins.tooltip.usePointStyle = true;

const FIXED_COLORS = {
  'Buy & Hold': '#e2e8f0',
  'Equal Weight (Daily)': '#d97706',
  'Equal Weight (Monthly)': '#b45309',
  'Momentum 12-1': '#a16207',
  'Minimum Variance': '#94a3b8',
  'Mean-Variance': '#fde68a',
  'PPO (returns only)': '#38bdf8',
  'PPO + Node features': '#22d3ee',
  'PPO + Random GNN': '#78716c',
  'PPO + GCN': '#a78bfa',
  'PPO + GAT': '#fbbf24',
  'PPO + GAT (free-form)': '#f43f5e',
};
const FALLBACK = ['#10b981', '#ec4899', '#60a5fa', '#f97316', '#84cc16'];

export function colorFor(name, index = 0) {
  if (FIXED_COLORS[name]) return FIXED_COLORS[name];
  if (name && name.startsWith('Positive control')) return '#10b981';
  return FALLBACK[index % FALLBACK.length];
}

export function hexToRgba(hex, alpha) {
  const h = hex.replace('#', '');
  const n = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

export const pct = (x, digits = 1) => (x === null || x === undefined ? '—' : `${(x * 100).toFixed(digits)}%`);
export const num = (x, digits = 2) => (x === null || x === undefined ? '—' : Number(x).toFixed(digits));
export const meanStd = (ms, fmt = num) => (ms.std ? `${fmt(ms.mean)} ± ${fmt(ms.std)}` : fmt(ms.mean));

export const darkScales = (yFormat) => ({
  x: { grid: { color: 'rgba(255, 255, 255, 0.04)' }, ticks: { maxTicksLimit: 10, font: { size: 11 } } },
  y: {
    grid: { color: 'rgba(255, 255, 255, 0.05)' },
    ticks: { callback: yFormat, font: { family: "'JetBrains Mono', monospace", size: 11 } },
  },
});

export { Chart };
