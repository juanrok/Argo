import type { Analysis } from "./api";
import { ApiError } from "./api";
import { decodeAudio } from "./wav";

// Mismas reglas de ventaneo que el Colab: 4 s sin solapamiento, la última se descarta si dura menos de 2 s.
const WINDOW_S = 4;
const MIN_LAST_S = 2;
const THRESHOLD = 0.5; // shortcut: umbral inventado, cambiar por el calibrado al 5 % de FPR cuando exista

export function windows(duration: number): [number, number][] {
  const out: [number, number][] = [];
  for (let start = 0; start < duration; start += WINDOW_S) {
    const end = Math.min(start + WINDOW_S, duration);
    if (end - start < WINDOW_S && end - start < MIN_LAST_S) break;
    out.push([start, end]);
  }
  return out;
}

/** Resultado de prueba, determinista por archivo para que el mismo audio dé siempre lo mismo. */
export function mockAnalysis(file: { name: string; size: number }, duration: number): Analysis {
  let seed = file.size % 2147483647 || 1;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const synthetic = rand() > 0.5;

  const segments = windows(duration).map(([start_s, end_s]) => {
    const p = synthetic ? 0.55 + rand() * 0.44 : rand() * 0.35;
    return { start_s, end_s, p_synthetic: +p.toFixed(3), suspicious: p >= THRESHOLD };
  });
  const mean = segments.reduce((s, x) => s + x.p_synthetic, 0) / segments.length;
  const risk_score = Math.round(mean * 1000) / 10;

  return {
    id: `mock_${file.size}`,
    created_at: new Date().toISOString(),
    filename: file.name,
    status: "done",
    duration_s: +duration.toFixed(2),
    risk_score,
    label: risk_score >= THRESHOLD * 100 ? "escalate" : "human",
    aggregation: "mean",
    threshold: THRESHOLD,
    model_version: "mock",
    segments,
    note: "",
    error: null,
  };
}

export async function mockAnalyze(file: File): Promise<Analysis> {
  const duration = (await decodeAudio(file)).duration;
  await new Promise((r) => setTimeout(r, 1200));
  if (windows(duration).length === 0) {
    throw new ApiError("audio_too_short", "El audio dura menos de 2 segundos. Graba o sube uno más largo.");
  }
  return mockAnalysis(file, duration);
}
