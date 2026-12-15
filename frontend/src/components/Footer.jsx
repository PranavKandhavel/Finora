import React from 'react';

export default function Footer() {
  return (
    <footer className="app-footer" style={{ borderTop: '1px solid rgba(255,255,255,0.06)', marginTop: '2rem', padding: '1.5rem 0', display: 'flex', justifyContent: 'space-between', color: '#64748b', fontSize: '0.8rem' }}>
      <div>Finora · research project, not investment advice</div>
      <div>Results regenerate with <code>python scripts/reproduce.py</code></div>
    </footer>
  );
}
