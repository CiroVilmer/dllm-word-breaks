/** Helpers of the approvals panel on /agents: how long a pending approval has left. The server
 * decides expiry (`serving/approvals.py`); this only words the countdown. */

export function secondsLeft(expiresAt: number, nowMs: number): number {
  return Math.max(0, Math.floor(expiresAt - nowMs / 1000));
}

export function timeLeftLabel(seconds: number): string {
  if (seconds <= 0) return "vencida";
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return m > 0 ? `quedan ${m} min ${s} s` : `quedan ${s} s`;
}
