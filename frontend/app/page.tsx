"use client";

import { useRef, useState } from "react";
import { analyze, ApiError, MAX_FILE_MB, USE_MOCK, validateFile, type Analysis } from "@/lib/api";
import { toWav16k } from "@/lib/wav";
import Result, { clock } from "@/components/Result";

type State =
  | { kind: "idle" }
  | { kind: "recording"; seconds: number }
  | { kind: "analyzing"; name: string }
  | { kind: "done"; analysis: Analysis; file: File }
  | { kind: "error"; message: string };

const primary =
  "inline-flex min-h-11 items-center justify-center rounded-md bg-accent px-5 font-medium text-on-accent hover:opacity-90 active:translate-y-px disabled:opacity-50";
const secondary =
  "inline-flex min-h-11 items-center justify-center rounded-md border border-edge px-5 font-medium text-ink hover:bg-line active:translate-y-px";

export default function Home() {
  const [state, setState] = useState<State>({ kind: "idle" });
  const recorder = useRef<MediaRecorder | null>(null);

  async function run(file: File) {
    setState({ kind: "analyzing", name: file.name });
    try {
      setState({ kind: "done", analysis: await analyze(file), file });
    } catch (e) {
      const message = e instanceof ApiError ? e.message : "No se pudo analizar el audio. Revisa que el archivo no esté dañado.";
      setState({ kind: "error", message });
    }
  }

  function onFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = ""; // permite volver a elegir el mismo archivo
    if (!file) return;
    const problem = validateFile(file);
    if (problem) setState({ kind: "error", message: problem });
    else void run(file);
  }

  async function startRecording() {
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setState({ kind: "error", message: "No se pudo usar el micrófono. Revisa el permiso del navegador para este sitio." });
      return;
    }
    const chunks: Blob[] = [];
    const r = new MediaRecorder(stream);
    const timer = setInterval(() => setState((s) => (s.kind === "recording" ? { ...s, seconds: s.seconds + 1 } : s)), 1000);
    r.ondataavailable = (e) => chunks.push(e.data);
    r.onstop = async () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      try {
        const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
        await run(await toWav16k(new Blob(chunks, { type: r.mimeType }), `grabacion-${stamp}.wav`));
      } catch {
        setState({ kind: "error", message: "No se pudo procesar la grabación. Intenta grabar de nuevo." });
      }
    };
    recorder.current = r;
    r.start();
    setState({ kind: "recording", seconds: 0 });
  }

  const busy = state.kind === "analyzing";

  return (
    <div className="mx-auto max-w-3xl px-5 py-10 sm:py-14">
      <header className="mb-10 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 border-b border-line pb-4">
        <p className="font-serif text-2xl font-semibold text-ink">Argo</p>
        <p className="text-sm text-muted">Detector de voz sintética en llamadas</p>
      </header>

      {USE_MOCK && (
        <p role="note" className="mb-8 rounded-md border border-edge px-4 py-3 text-sm">
          Modo simulado: no hay un backend configurado, así que los resultados son de prueba y no vienen del modelo.
        </p>
      )}

      <main>
        {state.kind === "done" ? (
          <Result analysis={state.analysis} file={state.file} onReset={() => setState({ kind: "idle" })} />
        ) : (
          <section>
            <h1 className="font-serif text-3xl font-semibold text-ink sm:text-4xl">Analizar una llamada</h1>
            <p className="mt-3 max-w-prose">
              Graba la voz con el micrófono o sube la grabación de una llamada en wav, mp3 u ogg, de hasta {MAX_FILE_MB} MB.
              Argo la escucha en tramos de 4 segundos y marca los que suenan a voz generada.
            </p>

            <div className="mt-8 flex flex-col gap-3 sm:flex-row sm:items-center">
              {state.kind === "recording" ? (
                <>
                  <button type="button" className={primary} onClick={() => recorder.current?.stop()}>
                    Detener y analizar
                  </button>
                  <p className="tabular-nums text-ink" aria-live="polite">
                    Grabando {clock(state.seconds)}
                  </p>
                </>
              ) : (
                <>
                  <button type="button" className={primary} onClick={startRecording} disabled={busy}>
                    Grabar con el micrófono
                  </button>
                  <input id="audio" type="file" accept=".wav,.mp3,.ogg" className="peer sr-only" onChange={onFile} disabled={busy} />
                  <label
                    htmlFor="audio"
                    className={`${secondary} peer-focus-visible:outline-3 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-accent peer-disabled:opacity-50`}
                  >
                    Subir una grabación
                  </label>
                </>
              )}
            </div>
            <p className="mt-3 text-sm text-muted">Graba al menos 4 segundos: es lo que dura un tramo del modelo.</p>

            <div className="mt-8 min-h-12" aria-live="polite">
              {state.kind === "analyzing" && <p className="text-ink">Analizando {state.name}…</p>}
              {state.kind === "error" && (
                <p role="alert" className="font-medium text-risk">
                  {state.message}
                </p>
              )}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
