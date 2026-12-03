import { describe, expect, it } from "vitest";
import { encodeWav } from "./wav";
import { mockAnalysis, windows } from "./mock";
import { AnalysisSchema, validateFile } from "./api";

describe("windows", () => {
  it("corta en ventanas de 4 s y descarta la última si dura menos de 2 s", () => {
    expect(windows(10.4)).toEqual([[0, 4], [4, 8], [8, 10.4]]);
    expect(windows(9.5)).toEqual([[0, 4], [4, 8]]);
    expect(windows(1.5)).toEqual([]);
  });
});

describe("mockAnalysis", () => {
  it("cumple el contrato y es coherente consigo mismo", () => {
    for (const size of [1000, 12345, 999999]) {
      const a = AnalysisSchema.parse(mockAnalysis({ name: "x.wav", size }, 30));
      expect(a.segments).toHaveLength(8);
      expect(a.label).toBe(a.risk_score! >= a.threshold! * 100 ? "escalate" : "human");
      a.segments.forEach((s) => expect(s.suspicious).toBe(s.p_synthetic >= a.threshold!));
    }
  });

  it("es determinista para el mismo archivo", () => {
    expect(mockAnalysis({ name: "a.wav", size: 42 }, 10).risk_score).toBe(
      mockAnalysis({ name: "a.wav", size: 42 }, 10).risk_score,
    );
  });
});

describe("encodeWav", () => {
  it("escribe una cabecera RIFF válida de 16 bits mono", () => {
    const v = new DataView(encodeWav(new Float32Array([0, 1, -1]), 16000));
    const tag = (o: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => v.getUint8(o + i)));
    expect([tag(0), tag(8), tag(36)]).toEqual(["RIFF", "WAVE", "data"]);
    expect(v.getUint32(24, true)).toBe(16000);
    expect(v.getUint32(40, true)).toBe(6);
    expect([v.getInt16(44, true), v.getInt16(46, true), v.getInt16(48, true)]).toEqual([0, 32767, -32768]);
  });
});

describe("validateFile", () => {
  const f = (name: string, size: number) => ({ name, size }) as File;
  it("acepta wav, mp3 y ogg y rechaza lo demás", () => {
    expect(validateFile(f("a.WAV", 10))).toBeNull();
    expect(validateFile(f("a.ogg", 10))).toBeNull();
    expect(validateFile(f("a.m4a", 10))).toMatch(/Formato/);
    expect(validateFile(f("a.mp3", 0))).toMatch(/vacío/);
    expect(validateFile(f("a.mp3", 26 * 1024 * 1024))).toMatch(/25 MB/);
  });
});
