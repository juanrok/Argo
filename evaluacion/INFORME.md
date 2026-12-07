# Informe de evaluación de Argo

Este informe dice qué tan bien distingue Argo una voz real de una sintética en
audio de calidad telefónica, con qué incertidumbre y en qué casos falla. Todas
las cifras salen de [`evaluar.py`](evaluar.py) y quedan en
[`resultados/metricas.json`](resultados/metricas.json).

## En resumen

- En el conjunto de prueba, con hablantes que el modelo nunca vio, Argo tiene
  un **EER de 8,0 % por audio** (IC95 6,4–9,8 %).
- Con el umbral que usa el backend (0,348), Argo **marca como sospechoso el
  1,0 % de las voces reales y detecta el 85,2 % de las sintéticas**.
- **Los generadores de difusión son el punto débil.** Diff es un generador que
  no estaba en entrenamiento, y Argo detecta solo el 62 % de sus audios. TTS-VC,
  el otro generador no visto, se detecta casi por completo (98,6 %).
- **La línea base clásica no sirve en audio telefónico.** MFCC con regresión
  logística queda en un EER de 41,3 %, cerca del azar. La representación
  preentrenada XLS-R es la que hace el trabajo.
- **"Siempre falso" acierta el 74,9 % de las veces y no detecta nada.** Por eso
  no se reporta exactitud.

## 1. Qué se evaluó

**El modelo.** Es el que corre en el backend: wav2vec 2.0 XLS-R 300M congelado,
seguido de un MLP de dos capas (1024 → 256 → 1). Sus pesos son idénticos a los
del checkpoint del entrenamiento 2 del notebook (`argo_mlp_fix.pt`).

**Los datos.** Son una submuestra de 4.182 audios de HABLA (Latin-American Voice
Anti-spoofing Dataset, Universidad de los Andes):

- Todo el audio pasa por el canal telefónico simulado: banda de 300 a 3.400 Hz,
  8 kHz y mu-law.
- Cada audio se corta en tramos de 4 s.

| Partición | Audios | Tramos de 4 s | Hablantes | Generadores |
|---|---|---|---|---|
| Entrenamiento | 2.393 | 3.179 | 117 | Real, CycleGAN, StarGAN, TTS |
| Validación | 596 | 845 | 25 | Real, CycleGAN, StarGAN, TTS |
| Prueba | 1.193 | 1.518 | 25 | Real, CycleGAN, StarGAN, TTS, **Diff**, **TTS-VC** |

Prueba tiene 300 audios reales y 893 sintéticos.

**La partición.** Los hablantes de prueba no aparecen en entrenamiento ni en
validación. Diff y TTS-VC solo aparecen en prueba, para medir qué pasa con
generadores nuevos. La sección 7 detalla un cruce de identidades que esta
partición no controla.

**Qué se ajustó en validación.** Validación se usó para tres cosas:

- el *early stopping* del entrenamiento;
- elegir cómo se agregan los tramos;
- calibrar el umbral.

Prueba se usó una sola vez, para medir.

## 2. Cómo se mide

- **EER (tasa de error igual).** Es el punto donde el porcentaje de voces reales
  marcadas como sospechosas iguala al de voces sintéticas que se escapan. Es la
  métrica estándar del área y no depende de cuántos audios haya de cada clase.
- **Detección al 1 % y al 5 % de falsas alarmas.** Es la proporción de voces
  sintéticas detectadas cuando solo se permite marcar al 1 % o al 5 % de los
  clientes reales. Es la cifra que le importa al banco: una alerta no bloquea al
  cliente, lo pasa a una verificación adicional.
- **Por audio y por tramo.** El backend da un riesgo por llamada: el promedio de
  sus tramos. Por eso la cifra principal es **por audio**. Las cifras por tramo
  se reportan para compararlas con el notebook.
- **Intervalos de confianza al 95 %.** Se calculan por bootstrap con 2.000
  réplicas, estratificado por clase. Se remuestrean **audios completos**, no
  tramos sueltos, porque los tramos de un mismo audio no son independientes. La
  sección 6 repite el cálculo remuestreando hablantes.

**Reproducción.** El script vuelve a calcular las cifras del notebook y las
obtiene exactas: EER por tramo de 9,11 % en validación y 12,13 % en prueba.

## 3. Resultados principales (prueba, por audio)

| Modelo | EER % (IC95) | Detección @1 % FA (IC95) | Detección @5 % FA (IC95) |
|---|---|---|---|
| **Argo** (XLS-R + MLP) | **8,0** (6,4–9,8) | **85,7** (81,0–89,6) | **89,8** (87,8–92,7) |
| MFCC + regresión logística | 41,3 (38,0–44,3) | 1,3 (0,4–5,8) | 9,3 (5,1–15,6) |
| Siempre "falso" | 50,0 | 0,0 | 0,0 |

![Curva ROC](resultados/figuras/roc_prueba.png)

**La línea base MFCC.** Usa los mismos audios, el mismo canal telefónico y los
mismos tramos que Argo:

- Toma 20 MFCC por tramo, con su media y su desviación en el tiempo.
- La regularización se eligió en validación.

Que quede cerca del azar indica que el canal telefónico borra las huellas
espectrales simples. Lo que separa las voces es la representación preentrenada.

**Siempre "falso".** En prueba hay más audios sintéticos que reales, así que
decir siempre "falso" acierta el 74,9 % de las veces. Aun así tiene un EER de
50 % y no detecta nada sin marcar a todos los clientes. Por eso la exactitud no
sirve como métrica aquí.

## 4. Por generador

| Generador | ¿Visto en entrenamiento? | EER % por audio (IC95) | Detección @5 % FA |
|---|---|---|---|
| CycleGAN | sí | 0,0 (0,0–0,0) | 100,0 |
| StarGAN | sí | 3,0 (1,2–5,8) | 98,0 |
| TTS | sí | 3,9 (1,3–6,2) | 96,9 |
| **Diff** | **no** | **14,7** (11,3–17,3) | **72,3** |
| TTS-VC | no | 1,3 (0,3–2,4) | 99,0 |
| *Vistos* | | 3,0 (1,5–4,2) | 98,3 |
| *No vistos* | | 9,4 (7,6–11,6) | 85,5 |

![EER por generador](resultados/figuras/eer_por_generador.png)

**La cifra que importa es la de los generadores no vistos, 9,4 %.** El modelo
generaliza a TTS-VC, que combina TTS con conversión de voz, dos técnicas que sí
vio. **No generaliza igual de bien a la difusión**, una familia de generadores
distinta. Es el riesgo principal que anticipaba la propuesta: los generadores
cambian cada mes, y los nuevos se parecen más a Diff que a CycleGAN.

## 5. Punto de operación del backend

El umbral se calibró **en validación**: es el que marca como sospechoso al 5 %
de los audios reales de validación. Su valor es **0,348**, y el backend lo toma de
[`backend/modelo/metricas.json`](../backend/modelo/metricas.json). Un audio se
escala si el promedio de la probabilidad de sus tramos es mayor o igual a ese
valor.

| En prueba, con el umbral 0,348 | Valor (IC95) |
|---|---|
| Voces reales marcadas como sospechosas | 1,0 % (0,0–2,3) |
| Voces sintéticas detectadas | 85,2 % (83,0–87,6) |
| Detección por generador | CycleGAN 100 %, TTS-VC 98,6 %, StarGAN 94 %, TTS 91,8 %, **Diff 62 %** |

En prueba, las falsas alarmas salen más bajas (1 %) que en validación (5 %). Con
solo 25 hablantes por partición, la tasa de falsas alarmas varía bastante de un
grupo de personas a otro. Hay una alternativa más conservadora, calibrada al 1 %
en validación: un umbral de 0,440, que en prueba detecta el 77,8 % de las voces
sintéticas sin falsas alarmas, pero solo el 44,7 % de las de Diff.

![Puntajes en prueba](resultados/figuras/puntajes_prueba.png)

## 6. Otras decisiones y comprobaciones

- **Promedio o máximo de los tramos.** En validación, el promedio da un EER de
  3,4 % y el máximo 3,7 %, así que se eligió el promedio. En prueba también es
  mejor: 8,0 % frente a 8,6 %.
- **Por tramo o por audio.** Por tramo, el EER de prueba es 12,1 % (IC95
  10,5–14,0). Por audio es 8,0 %: promediar varios tramos reduce el ruido. En
  Diff pasa de 20,7 % por tramo a 14,7 % por audio. Un tramo suelto de 4 s es
  menos confiable que la llamada completa, y así lo muestra el panel.
- **Incertidumbre por hablante.** Al remuestrear **hablantes** en lugar de
  audios, el IC95 del EER se ensancha de 6,4–9,8 % a **3,3–13,2 %**. Prueba tiene
  solo 25 personas, y el resultado depende de quiénes son. El intervalo por
  hablante es el más honesto para decir cómo le iría a Argo con clientes nuevos.

## 7. Cruce de identidades en la partición

En HABLA, un audio de conversión de voz involucra a dos personas: la que habló
y la voz que se imitó. La partición del notebook separa por la persona que
habló. Como consecuencia, casi todos los audios sintéticos de prueba involucran
a alguien que aparece en entrenamiento:

| Prueba | Audios | Con alguna persona presente en entrenamiento | Con voz real de esa persona en entrenamiento |
|---|---|---|---|
| Real | 300 | 61 % (solo como voz imitada) | 0 % |
| CycleGAN | 100 | 100 % | 70 % |
| StarGAN | 100 | 100 % | 61 % |
| TTS | 98 | 77 % | 67 % |
| Diff | 300 | 98 % | 62 % |
| TTS-VC | 295 | 99 % | 90 % |

Para TTS y TTS-VC, el notebook usa el país como "hablante" en lugar de la
persona.

El efecto puede ir en los dos sentidos. Las voces reales de prueba cuya
identidad fue imitada en entrenamiento reciben un puntaje promedio más alto, es
decir, más "sintético": 0,112 frente a 0,082 en las demás. Ese cruce juega en
contra de Argo en las voces reales. En las sintéticas no se puede medir con
esta submuestra. Una partición estricta por identidad dejaría muy pocos audios
sintéticos en prueba, porque cada conversión mezcla dos personas.

## 8. Velocidad

Con el backend completo, desde el audio hasta el resultado:

| Equipo | Cómputo por minuto de audio |
|---|---|
| GPU RTX 4060 Ti (fp16) | 0,17 s |
| CPU de escritorio | 7,5 s |

En GPU, una llamada de 2 minutos se analiza en menos de medio segundo
(`backend/scripts/benchmark.py`).

## 9. Lo que esta evaluación no cubre

- **Solo HABLA.** Las cifras corresponden a una submuestra de HABLA. El dataset
  de la UMNG y un conjunto propio de grabaciones no forman parte de esta
  evaluación, así que no hay cifra con audio de otra fuente ni de un servicio de
  TTS comercial actual.
- **Sin detector en inglés.** No hay comparación con un detector entrenado en
  inglés, como W2V2-AASIST. Las líneas base son las dos de la sección 3.
- **Siempre con canal telefónico.** Todo se midió con el canal telefónico
  simulado; no hay una medición aparte con audio limpio.
- **Grupos de personas.** Con 25 hablantes de prueba no se pueden medir
  diferencias entre acentos, edades o alteraciones del habla. Por eso Argo solo
  recomienda escalar a una verificación adicional y nunca niega un servicio por
  sí solo.

## Cómo reproducir

1. Descargar del Drive del equipo `cache/argo_fix.npz` y dejarlo en
   `evaluacion/datos/`.
2. Para la línea base MFCC, extraer de `habla.rar` los audios listados en el
   `.npz`.
3. Correr:

```bash
pip install -r evaluacion/requirements.txt
python evaluacion/evaluar.py --audio <carpeta con FinalDataset_16khz/> --actualizar-backend
```

Tarda unos 80 s. La semilla está fija en 42.
