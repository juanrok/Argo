import { z } from "zod";
import { mockAnalyze } from "./mock";

// Contrato acordado con el backend (ver README). Si el backend cambia un campo, falla aquí.
const SegmentSchema = z.object({
  start_s: z.number(),
  end_s: z.number(),
  p_synthetic: z.number().min(0).max(1),
  suspicious: z.boolean(),
});

export const AnalysisSchema = z.object({
  id: z.string(),
  created_at: z.string(),
  filename: z.string(),
  status: z.enum(["pending", "processing", "done", "error"]),
  duration_s: z.number().nullable(),
  risk_score: z.number().min(0).max(100).nullable(),
  label: z.enum(["human", "escalate"]).nullable(),
  aggregation: z.enum(["mean", "max"]).nullable(),
  threshold: z.number().nullable(),
  model_version: z.string().nullable(),
  segments: z.array(SegmentSchema),
  note: z.string(),
  error: z.object({ code: z.string(), message: z.string() }).nullable(),
});

export type Analysis = z.infer<typeof AnalysisSchema>;
export type Segment = z.infer<typeof SegmentSchema>;

export class ApiError extends Error {
  constructor(public code: string, message: string) {
    super(message);
  }
}

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "";
// Sin URL del backend se usa el mock, para trabajar antes de que exista el modelo.
export const USE_MOCK = API_URL === "";

export const MAX_FILE_MB = 25;
const AUDIO_EXT = /\.(wav|mp3|ogg)$/i;

/** Devuelve un mensaje de error o null si el archivo se puede enviar. */
export function validateFile(file: File): string | null {
  if (!AUDIO_EXT.test(file.name)) return "Formato no soportado. Usa un archivo wav, mp3 u ogg.";
  if (file.size === 0) return "El archivo está vacío.";
  if (file.size > MAX_FILE_MB * 1024 * 1024) return `El archivo pesa más de ${MAX_FILE_MB} MB.`;
  return null;
}

async function request(path: string, init?: RequestInit): Promise<Analysis> {
  let res: Response;
  try {
    res = await fetch(API_URL + path, init);
  } catch {
    throw new ApiError("network", "No se pudo conectar con el servidor de análisis.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const e = body?.error;
    throw new ApiError(e?.code ?? `http_${res.status}`, e?.message ?? `El servidor respondió con error ${res.status}.`);
  }
  return AnalysisSchema.parse(body);
}

const POLL_MS = 2000;
const MAX_POLLS = 150; // 5 minutos

export async function analyze(file: File): Promise<Analysis> {
  if (USE_MOCK) return mockAnalyze(file);

  const form = new FormData();
  form.append("file", file);
  let a = await request("/analyses", { method: "POST", body: form });
  for (let i = 0; (a.status === "pending" || a.status === "processing") && i < MAX_POLLS; i++) {
    await new Promise((r) => setTimeout(r, POLL_MS));
    a = await request(`/analyses/${encodeURIComponent(a.id)}`);
  }
  if (a.status === "error") throw new ApiError(a.error?.code ?? "error", a.error?.message ?? "El análisis falló.");
  if (a.status !== "done") throw new ApiError("timeout", "El análisis tardó demasiado. Intenta de nuevo.");
  return a;
}
