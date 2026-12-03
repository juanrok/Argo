"use client";

import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/plugins/regions";
import type { Analysis } from "@/lib/api";

export const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const pct = (p: number) => `${Math.round(p * 100)} %`;
const css = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export default function Result({ analysis: a, file, onReset }: { analysis: Analysis; file: File; onReset: () => void }) {
  const box = useRef<HTMLDivElement>(null);
  const ws = useRef<WaveSurfer | null>(null);
  const stopAt = useRef<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const url = URL.createObjectURL(file);
    const w = WaveSurfer.create({
      container: box.current!,
      url,
      height: 96,
      waveColor: css("--muted"),
      progressColor: css("--accent"),
      cursorColor: css("--ink"),
      barWidth: 2,
      barGap: 1,
      normalize: true,
    });
    const regions = w.registerPlugin(RegionsPlugin.create());
    w.on("decode", () => {
      setReady(true);
      a.segments
        .filter((s) => s.suspicious)
        .forEach((s) => regions.addRegion({ start: s.start_s, end: s.end_s, color: css("--risk-band"), drag: false, resize: false }));
    });
    w.on("play", () => setPlaying(true));
    w.on("pause", () => setPlaying(false));
    w.on("timeupdate", (t) => {
      if (stopAt.current !== null && t >= stopAt.current) {
        stopAt.current = null;
        w.pause();
      }
    });
    ws.current = w;
    return () => {
      w.destroy();
      URL.revokeObjectURL(url);
    };
  }, [a, file]);

  function playRange(start: number, end: number) {
    stopAt.current = end;
    ws.current?.setTime(start);
    void ws.current?.play();
  }

  const escalate = a.label === "escalate";
  const suspicious = a.segments.filter((s) => s.suspicious).length;

  return (
    <section>
      <p className="text-sm text-muted">
        {a.filename}
        {a.duration_s !== null && ` · ${clock(a.duration_s)}`}
      </p>
      <h1 className={`mt-2 font-serif text-3xl font-semibold sm:text-4xl ${escalate ? "text-risk" : "text-accent"}`}>
        {escalate ? "Escalar a verificación adicional" : "Voz consistente con persona real"}
      </h1>

      <p className="mt-6 flex items-baseline gap-3">
        <span className="font-serif text-7xl font-semibold tabular-nums text-ink">{a.risk_score?.toLocaleString("es-CO", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}</span>
        <span className="text-muted">de 100 de riesgo</span>
      </p>
      <p className="mt-2 max-w-prose">
        {a.aggregation === "max" ? "Probabilidad más alta" : "Probabilidad promedio"} de voz sintética en {a.segments.length}{" "}
        {a.segments.length === 1 ? "tramo" : "tramos"} de 4 s, {suspicious} {suspicious === 1 ? "marcado" : "marcados"} como{" "}
        {suspicious === 1 ? "sospechoso" : "sospechosos"}.
        {a.threshold !== null && ` Desde ${Math.round(a.threshold * 100)} se recomienda escalar.`}
      </p>
      <p className="mt-4 max-w-prose border-l-2 border-edge pl-4 text-sm">
        Argo solo escala a verificación adicional, nunca niega un servicio. Puede equivocarse más con acentos, personas mayores
        o alteraciones del habla poco representadas en sus datos.
      </p>

      <h2 className="mt-12 font-serif text-xl font-semibold text-ink">Línea de tiempo de la llamada</h2>
      <p className="mt-1 text-sm text-muted">Las bandas rojas son los tramos sospechosos. Haz clic en la onda para saltar a un punto.</p>
      <div ref={box} className="mt-4 min-h-24 rounded-md border border-line" aria-label="Forma de onda de la llamada" role="img" />
      <button
        type="button"
        className="mt-3 inline-flex min-h-11 items-center rounded-md border border-edge px-4 text-ink hover:bg-line active:translate-y-px disabled:opacity-50"
        onClick={() => {
          stopAt.current = null;
          void ws.current?.playPause();
        }}
        disabled={!ready}
      >
        {playing ? "Pausar" : "Reproducir la llamada"}
      </button>

      <div className="mt-8 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <caption className="sr-only">Probabilidad de voz sintética por tramo</caption>
          <thead className="text-muted">
            <tr className="border-b border-line">
              <th scope="col" className="py-2 pr-4 font-medium">Tramo</th>
              <th scope="col" className="py-2 pr-4 font-medium">Sintética</th>
              <th scope="col" className="py-2 pr-4 font-medium">Estado</th>
              <th scope="col" className="py-2 font-medium"><span className="sr-only">Escuchar</span></th>
            </tr>
          </thead>
          <tbody>
            {a.segments.map((s) => {
              const range = `${clock(s.start_s)}–${clock(s.end_s)}`;
              return (
                <tr key={s.start_s} className="border-b border-line">
                  <td className="whitespace-nowrap py-2 pr-4 tabular-nums text-ink">{range}</td>
                  <td className="py-2 pr-4 tabular-nums">{pct(s.p_synthetic)}</td>
                  <td className={`py-2 pr-4 ${s.suspicious ? "font-medium text-risk" : ""}`}>{s.suspicious ? "Sospechoso" : "Normal"}</td>
                  <td className="py-1 text-right">
                    <button
                      type="button"
                      className="min-h-11 rounded-md px-3 text-accent underline-offset-4 hover:underline active:translate-y-px disabled:opacity-50"
                      onClick={() => playRange(s.start_s, s.end_s)}
                      disabled={!ready}
                      aria-label={`Escuchar el tramo ${range}`}
                    >
                      Escuchar
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="mt-10 flex flex-wrap items-center justify-between gap-4">
        <button
          type="button"
          className="inline-flex min-h-11 items-center rounded-md bg-accent px-5 font-medium text-on-accent hover:opacity-90 active:translate-y-px"
          onClick={onReset}
        >
          Analizar otra llamada
        </button>
        {a.model_version && <p className="text-sm text-muted">Modelo: {a.model_version}</p>}
      </div>
    </section>
  );
}
