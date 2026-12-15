import React from 'react';
import { LayoutGrid, Share2, PieChart, DollarSign, Play, Scale } from 'lucide-react';

const TABS = [
  { id: 'tab-cockpit', label: 'Results', icon: LayoutGrid },
  { id: 'tab-evidence', label: 'Statistical Evidence', icon: Scale },
  { id: 'tab-network', label: 'Correlation Graph', icon: Share2 },
  { id: 'tab-weights', label: 'Allocations', icon: PieChart },
  { id: 'tab-friction', label: 'Transaction Costs', icon: DollarSign },
  { id: 'tab-simulator', label: 'What-If Simulator', icon: Play },
];

export default function TabsNav({ activeTab, setActiveTab }) {
  return (
    <nav className="tab-strip">
      {TABS.map((tab) => {
        const Icon = tab.icon;
        const isActive = activeTab === tab.id;
        return (
          <button
            key={tab.id}
            type="button"
            className={`tab-btn ${isActive ? 'active' : ''}`}
            onClick={() => setActiveTab(tab.id)}
          >
            <Icon size={17} />
            {tab.label}
          </button>
        );
      })}
    </nav>
  );
}
