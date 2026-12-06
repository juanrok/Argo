"""Persistencia de los análisis en SQLite (biblioteca estándar, sin ORM).

Cada análisis es un caso: metadatos y resultado en la tabla `analyses`, y el
audio original en data/audios/<id><ext>.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

ESQUEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id                TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    filename          TEXT NOT NULL,
    audio_path        TEXT NOT NULL,
    status            TEXT NOT NULL,
    duration_s        REAL,
    risk_score        REAL,
    label             TEXT,
    aggregation       TEXT,
    threshold         REAL,
    model_version     TEXT,
    segments          TEXT NOT NULL,
    mode              TEXT NOT NULL,
    processing_time_s REAL NOT NULL,
    note              TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses (created_at DESC);
"""


class Repositorio:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conexion() as c:
            c.executescript(ESQUEMA)

    @contextmanager
    def _conexion(self):
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _a_dict(fila: sqlite3.Row) -> dict:
        d = dict(fila)
        d["segments"] = json.loads(d["segments"])
        for s in d["segments"]:
            s["suspicious"] = bool(s["suspicious"])
        return d

    def crear(self, analisis: dict) -> None:
        fila = dict(analisis, segments=json.dumps(analisis["segments"]))
        columnas = ", ".join(fila)
        marcas = ", ".join(f":{k}" for k in fila)
        with self._conexion() as c:
            c.execute(f"INSERT INTO analyses ({columnas}) VALUES ({marcas})", fila)

    def obtener(self, analisis_id: str) -> dict | None:
        with self._conexion() as c:
            fila = c.execute("SELECT * FROM analyses WHERE id = ?", (analisis_id,)).fetchone()
        return self._a_dict(fila) if fila else None

    def listar(self, limite: int, desplazamiento: int) -> tuple[int, list[dict]]:
        with self._conexion() as c:
            total = c.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            filas = c.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limite, desplazamiento)).fetchall()
        return total, [self._a_dict(f) for f in filas]

    def actualizar_nota(self, analisis_id: str, nota: str) -> bool:
        with self._conexion() as c:
            cur = c.execute("UPDATE analyses SET note = ? WHERE id = ?", (nota, analisis_id))
        return cur.rowcount > 0

    def borrar(self, analisis_id: str) -> bool:
        with self._conexion() as c:
            cur = c.execute("DELETE FROM analyses WHERE id = ?", (analisis_id,))
        return cur.rowcount > 0
