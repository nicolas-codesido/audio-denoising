# Reconstrucción de voz con ruido de fondo

¿Cuánto se parece una voz reconstruida a la grabación limpia? Entrené una U-Net para reducir el ruido de fondo y comparé ambas señales con la voz original en 824 frases de prueba.

**Con ruido muy alto, la correlación media con la voz limpia pasó de 0,744 a 0,975.**

## Escuchar el resultado

**[Escuchar los ejemplos en Streamlit](https://audio-denoising.streamlit.app/)**

La [aplicación](app/app.py) incluye 20 frases, cinco por intensidad de ruido. Para empezar, selecciona **Muy alto · Ejemplo 1**. Pulsa reproducir y alterna entre **Con ruido**, **Reconstrucción** y **Voz limpia**. Las tres pistas comparten la misma posición para que puedas comparar una palabra o una pausa.

Para abrir la app desde la raíz del proyecto con Python 3.12, ejecuta estos comandos.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Los audios y sus métricas están en [app/ejemplos.zip](app/ejemplos.zip). La app puede reproducirlos sin conectarse al dataset ni cargar la red.

## Resultados del entrenamiento original

Cada frase tiene el mismo peso. Comparé la entrada y la reconstrucción con la misma referencia limpia.

| Media de las 824 frases | Con ruido | Reconstrucción |
|---|---:|---:|
| Correlación de Pearson | 0,8965 | 0,9884 |
| Fidelidad (SI-SDR) | 8,45 dB | 18,25 dB |
| Inteligibilidad estimada (STOI) | 0,9211 | 0,9389 |

## ¿Qué diferencia hay entre los niveles de ruido?

La relación señal-ruido (SNR) compara la potencia de la voz con la del ruido. Cuanto menor es la SNR, más ruido hay respecto a la voz.

| Ruido | SNR | Frases | Correlación inicial | Correlación final |
|---|---:|---:|---:|---:|
| Muy alto | 2,5 dB | 207 | 0,744 | 0,975 |
| Alto | 7,5 dB | 206 | 0,894 | 0,989 |
| Moderado | 12,5 dB | 207 | 0,962 | 0,994 |
| Bajo | 17,5 dB | 204 | 0,987 | 0,996 |

Para medir la mejora, resté el valor inicial al final **en cada frase**. En el [tercer notebook](03_resultados.ipynb) comparo la media, la desviación estándar, la mediana y los percentiles 25 y 75. La distancia entre esos percentiles es el rango intercuartílico (RIC).

En los diagramas de caja, la línea central marca la mediana y la caja contiene el 50 % central de las frases. El primer gráfico muestra la correlación final y el segundo, el cambio. Los valores por debajo de la línea discontinua indican que la reconstrucción se parece menos a la voz limpia que la entrada.

## Conclusiones

- **¿Cuándo aporta más la red?** La mayor mejora de correlación se dio en las 207 frases con ruido muy alto. Con ruido bajo obtuve la correlación final más alta (0,996), aunque la entrada ya partía de 0,987. Al estar tan cerca de 1, quedaba poco margen de mejora.
- **¿Se conserva mejor la señal?** La fidelidad aumentó en 822 de las 824 frases, con una ganancia media de 9,80 dB de SI-SDR.
- **¿Se entiende mejor la voz?** El STOI medio pasó de 0,9211 a 0,9389, pero bajó en 71 frases (8,6 %). Para saber qué palabras se entienden mejor o peor haría falta una prueba de escucha.

## Limitaciones

- Las 824 frases de prueba proceden de dos personas ajenas al entrenamiento. Varias frases comparten voz y condiciones de ruido. La dispersión describe las diferencias entre frases de esta muestra y no permite estimar por sí sola el rendimiento con nuevas voces.
- El ruido se añadió a grabaciones limpias. Para evaluar llamadas reales tendría que incluir más personas, micrófonos y conversaciones grabadas directamente en distintos entornos.
- Pearson y SI-SDR se calculan sobre las mismas ondas y, con el cálculo utilizado, están relacionados matemáticamente. Los interpreto como dos formas de describir la semejanza de las señales. El STOI estima la inteligibilidad de forma automática.
- Para la app seleccioné 20 ejemplos cercanos a la mejora mediana de sus grupos. Sirven para escuchar casos típicos. Las conclusiones se basan en las 824 frases, incluidos los casos en que la red empeoró el resultado.

## Recorrido por los notebooks

1. [Preparar los datos](01_datos.ipynb). Revisé 12.396 parejas de audio y separé las voces por persona. Utilicé 26 para entrenar, dos para validar y dos para la prueba.
2. [Reconstruir la voz](02_red_neuronal.ipynb). La red aprende cuánto atenuar cada frecuencia a lo largo del tiempo. Elegí la época 13 por su menor error de validación y reconstruí una frase a partir del audio con ruido.
3. [Analizar los resultados](03_resultados.ipynb). Comparé las métricas por frase y agrupé las correlaciones por intensidad del ruido para estudiar cómo varían los resultados.

## Reproducir el análisis en local

Desde la raíz del proyecto, instala las dependencias de los notebooks en el entorno de Python 3.12 que vas a usar en VS Code.

```bash
python -m pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 matplotlib==3.11.2 torch==2.15.0 ipykernel==7.4.0 ipython==9.18.1 "matplotlib-inline>=0.1.7" "requests>=2.31" fsspec==2026.9.0 pystoi==0.4.1
```

Abre la carpeta en VS Code con las extensiones Python y Jupyter. Selecciona ese mismo entorno como kernel y pulsa **Ejecutar todo** en cada notebook, del 01 al 03. Los dos primeros necesitan internet para leer las frases de ejemplo.

Deja `ENTRENAR = False` en el segundo notebook para usar los pesos guardados. [datos/resultados_voz.zip](datos/resultados_voz.zip) incluye los pesos originales, la curva de entrenamiento y las métricas por frase. El análisis utiliza también [datos/frases.csv](datos/frases.csv), con los registros de las mezclas.

### Entrenamiento opcional

Con `ENTRENAR = True`, el segundo notebook ejecuta [modelo.py](modelo.py) en el equipo local. Lee los audios por bloques desde la [copia de VoiceBank + DEMAND en Hugging Face](https://huggingface.co/datasets/mrfakename/noisy-speech-files/tree/02bc68c5ad97ca55b9b7f3a7edd101585b0434e3). Una ejecución completa transfiere unos 5,6 GB. Los audios ocupan unos 2,3 GB de RAM, además de la memoria que utiliza la red.

El entrenamiento guarda el progreso en `datos/progreso_local.pt`. Al reanudarlo, recupera la última época guardada y vuelve a leer los audios necesarios. Cuando termina, los notebooks 02 y 03 dan prioridad a `datos/resultados_locales.zip`. La app conserva los 20 ejemplos del entrenamiento original.

## Fuente de los datos

Cassia Valentini-Botinhao (2017). [Noisy speech database for training speech enhancement algorithms and TTS models, 2016](https://doi.org/10.7488/ds/2117). University of Edinburgh, CSTR. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Convertí los audios a 16 kHz y generé las reconstrucciones con la U-Net.
