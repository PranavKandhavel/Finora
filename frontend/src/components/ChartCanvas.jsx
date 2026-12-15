import React, { useEffect, useRef } from 'react';
import { Chart } from '../utils/chartConfig';

/** Renders a Chart.js chart from a config object and rebuilds it when the config changes. */
export default function ChartCanvas({ config, height = 360 }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !config) return undefined;
    const chart = new Chart(canvasRef.current, config);
    return () => chart.destroy();
  }, [config]);

  return (
    <div className="chart-container" style={{ position: 'relative', height: `${height}px` }}>
      <canvas ref={canvasRef} />
    </div>
  );
}
