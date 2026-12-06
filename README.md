# Argo · Detector de voz generada por IA

> Detecta si la voz al otro lado de la línea es de una persona o de una
> máquina, antes de que autorices algo que no debías.

Proyecto final de *Introducción a los Sistemas Inteligentes* (UNAL, 2026-2).
La propuesta completa está en
[introsistemasinteligentes.com/proyectos/argo](https://introsistemasinteligentes.com/proyectos/argo).

Andrea es analista de prevención de fraude en el call center de un banco.
Sube la grabación de una llamada y Argo le devuelve un **riesgo de 0 a 100**,
una recomendación (*voz consistente con persona real* o *escalar a
verificación adicional*) y los **tramos sospechosos** sobre la forma de onda.
Cada análisis queda guardado como un caso con su nota.

## Cómo funciona

```
grabación ─► mono, 16 kHz ─► canal telefónico simulado (300–3400 Hz, 8 kHz, mu-law)
          ─► tramos de 4 s ─► wav2vec 2.0 XLS-R 300M congelado (vector de 1024)
          ─► MLP 1024→256→1 ─► P(sintético) por tramo ─► riesgo de la llamada
```

| Tema del curso | Dónde está |
|---|---|
| Partición sin fugas (semana 4) | Split por hablante; generadores Diff y TTS-VC solo en prueba (`entrenamiento/`) |
| Evaluación contra línea base, IC por bootstrap (semana 6) | `evaluacion/` |
| Redes neuronales y retropropagación (semana 7) | El MLP entrenado con Adam y BCE ponderada (`entrenamiento/`) |
| Representaciones preentrenadas (semana 10) | XLS-R como extractor de características congelado |

## Estructura

```
backend/        API FastAPI + modelo (ver backend/README.md)
frontend/       Panel en Next.js (rama frontend/base)
entrenamiento/  Notebook de Colab y paquete del modelo entregado
evaluacion/     Informe de métricas reproducible
docs/API.md     Contrato entre front y back
```

## Correr todo en local

```bash
# 1) Backend (http://localhost:8000/docs)
cd backend && pip install -r requirements.txt && uvicorn app.main:app

# 2) Frontend (http://localhost:3000)
cd frontend && npm install && NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

Sin torch, el backend corre en modo simulado con `ARGO_SIMULADO=1`
(resultados falsos, misma forma). También se puede usar Docker:
`docker compose up --build`.

## Resultados (preliminares)

Modelo entregado, en una submuestra de HABLA con canal telefónico, a nivel de
tramo de 4 s: **EER de prueba 12,1 %**. Por generador: CycleGAN 3,1 %,
StarGAN 5,8 %, TTS 6,6 %, TTS-VC (no visto) 2,0 % y **Diff (no visto, de
difusión) 20,7 %**. Las cifras con intervalos de confianza, la detección al
1 % y al 5 % de falsas alarmas y las líneas base se publican en `evaluacion/`.

## Límites

- **Generalización**: los generadores nuevos, como los de difusión, se
  detectan peor. La cifra que importa es la de generadores no vistos.
- **Calidad telefónica**: borra parte de las huellas de la voz sintética.
- **Sesgo**: puede fallar más con acentos, personas mayores o alteraciones
  del habla poco representadas en los datos. Por eso Argo **solo escala a
  verificación adicional; nunca niega un servicio por sí solo**.
- **Privacidad**: la voz es un dato biométrico sensible. El MVP usa datasets
  públicos y grabaciones propias, y cada caso se puede borrar.
- **Uso indebido**: el detector también le sirve a quien fabrica voces falsas.
  Publicamos el código y el informe, no un servicio abierto.

## Equipo

- Juan Camilo Rosero Santisteban: datos, entorno y entrenamiento
- Diego Fernando Vesga Ocampo: informe de métricas y backend
- Juan Esteban Peña Burgos: frontend, integración y pruebas

## Uso de herramientas de IA

Como pide el curso, declaramos dónde las usamos:

- **Backend, documentación y verificación** (`backend/`, `docs/`, READMEs):
  escritos con apoyo de Claude (Anthropic) mediante Claude Code. El equipo
  revisó el código, corrió las pruebas y verificó que el detector da los
  mismos resultados que el modelo entregado.
- *Pendiente de completar por cada integrante*: entrenamiento, frontend e informe.
