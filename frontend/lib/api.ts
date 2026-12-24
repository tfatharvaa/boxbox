import type { ReplayRace, ReplaySnapshot } from "@/lib/predictionTypes";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

export async function getRaces() {
  const res = await fetch(`${API_BASE}/races`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load races");
  return res.json();
}

export async function predictEnsemble(year: number, event: string) {
  const res = await fetch(`${API_BASE}/predict/ensemble`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ year, event }),
  });

  if (!res.ok) throw new Error("Failed to predict ensemble");
  return res.json();
}

export async function predictSingleModel(
  year: number,
  event: string,
  model: string
) {
  const res = await fetch(`${API_BASE}/predict/single-model`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ year, event, model }),
  });

  if (!res.ok) throw new Error("Failed to predict single model");
  return res.json();
}

export async function getReplayRaces(): Promise<{ races: ReplayRace[] }> {
  const res = await fetch(`${API_BASE}/replay/races`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load replay races");
  return res.json();
}

export async function getReplayState(
  race: ReplayRace,
  lap: number,
  signal?: AbortSignal,
): Promise<ReplaySnapshot> {
  const query = new URLSearchParams({
    year: String(race.year),
    round_number: String(race.round),
    event: race.event,
    lap: String(lap),
  });
  const res = await fetch(`${API_BASE}/replay/state?${query}`, {
    cache: "no-store",
    signal,
  });
  if (!res.ok) throw new Error("Failed to load this replay lap");
  return res.json();
}
