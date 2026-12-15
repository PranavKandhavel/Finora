/**
 * Finora API client.
 * Works with a same-origin deployment (relative /api) or a separate API host (VITE_API_URL).
 * Results fall back to the static /data/model_outputs.json bundled with the site; the
 * simulator needs the API and reports an error instead of inventing numbers.
 */

const API_BASE = import.meta.env.VITE_API_URL || '';

export async function fetchAllData() {
  try {
    const res = await fetch(`${API_BASE}/api/data`);
    if (res.ok) return await res.json();
  } catch {
    // fall through to the static copy
  }
  const fallback = await fetch('/data/model_outputs.json');
  if (fallback.ok) return fallback.json();
  throw new Error('Unable to load Finora results from the API or the static bundle.');
}

export async function runSimulation(payload) {
  let res;
  try {
    res = await fetch(`${API_BASE}/api/simulate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  } catch {
    return { ok: false, error: 'The simulation API is unreachable. On the free hosting tier it can take up to a minute to wake up; please retry.' };
  }
  if (res.ok) return { ok: true, data: await res.json() };
  let detail = `Request failed (${res.status}).`;
  try {
    const body = await res.json();
    if (Array.isArray(body.detail)) detail = body.detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join('; ');
    else if (body.detail) detail = String(body.detail);
  } catch {
    // keep generic message
  }
  return { ok: false, error: detail };
}
