# Reconstrucción de voz con ruido de fondo

¿Qué parte de una voz se puede recuperar cuando apenas se oye? Entrené una U-Net y comparé la grabación ruidosa y la reconstruida con la misma referencia limpia. **Con ruido muy alto, la correlación media pasó de 0,744 a 0,975.**

**[Escuchar las grabaciones en Streamlit](https://audio-denoising.streamlit.app/)**

Prueba **Muy alto · Ejemplo 1**. Pulsa reproducir y alterna entre **Con ruido**, **Reconstrucción** y **Voz limpia**. Las tres pistas mantienen la posición para que puedas comparar la misma palabra o pausa.

## Resultados

La fidelidad mejoró en **822 de las 824 frases** de prueba. La inteligibilidad estimada también subió en promedio, aunque bajó en **71 frases (8,6 %)**.

| Media de las 824 frases | Con ruido | Reconstrucción |
|---|---:|---:|
| Correlación de Pearson | 0,8965 | 0,9884 |
| Fidelidad (SI-SDR) | 8,45 dB | 18,25 dB |
| Inteligibilidad estimada (STOI) | 0,9211 | 0,9389 |

### ¿Cuándo mejora más la voz?

La mejora de correlación fue mayor en las grabaciones con más ruido. Con poco ruido, la voz original ya se distinguía bien y quedaba menos margen de mejora.

| Ruido | SNR | Frases | Correlación inicial | Correlación final |
|---|---:|---:|---:|---:|
| Muy alto | 2,5 dB | 207 | 0,744 | 0,975 |
| Alto | 7,5 dB | 206 | 0,894 | 0,989 |
| Moderado | 12,5 dB | 207 | 0,962 | 0,994 |
| Bajo | 17,5 dB | 204 | 0,987 | 0,996 |

La SNR expresa la relación entre la potencia de la voz y la del ruido. Cada frase pesa lo mismo en las medias. El [análisis por frase](notebooks/03_resultados.ipynb) muestra la dispersión de los resultados en cada grupo.

## Limitaciones

- Solo dos personas aportaron las 824 frases de prueba. El ruido se añadió a grabaciones limpias. Para generalizar a llamadas reales habría que evaluar más voces, micrófonos y entornos.
- Pearson y SI-SDR están relacionados matemáticamente en este cálculo. El STOI estima la inteligibilidad. Una prueba de escucha permitiría comprobar qué palabras se entienden mejor o peor.
- Los 20 ejemplos de la app se eligieron cerca de la mejora mediana de cada grupo. El análisis incluye todas las frases, también las que empeoraron.

## Reproducir el proyecto

### Aplicación

Con Python 3.12, ejecuta estos comandos desde la raíz del proyecto.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

[La app](app/app.py) lee los audios y sus métricas de [ejemplos.zip](app/ejemplos.zip). Funciona sin descargar el conjunto de datos ni entrenar la red.

### Notebooks

Instala las dependencias del análisis en un entorno de Python 3.12.

```bash
python -m pip install numpy==2.5.4 pandas==3.1.1 scipy==1.18.1 matplotlib==3.11.2 torch==2.15.0 ipykernel==7.4.0 ipython==9.18.1 "matplotlib-inline>=0.1.7" "requests>=2.31" fsspec==2026.9.0 pystoi==0.4.1
```

Abre la carpeta en VS Code con las extensiones Python y Jupyter, selecciona ese entorno como kernel y ejecuta los archivos de [`notebooks/`](notebooks/) en orden. Los dos primeros necesitan conexión para leer los ejemplos.

1. [Datos](notebooks/01_datos.ipynb). Revisé 12.396 parejas de audio y separé las voces por persona. Usé 26 para entrenar, dos para validar y dos para la prueba.
2. [Red neuronal](notebooks/02_red_neuronal.ipynb). La U-Net aprende cuánto atenuar cada frecuencia a lo largo del tiempo. Elegí la época 13 por su menor error de validación.
3. [Resultados](notebooks/03_resultados.ipynb). Comparé las métricas por frase y agrupé las mejoras por intensidad de ruido.

Con `ENTRENAR = False` se usan los pesos, la curva de entrenamiento y las métricas de [resultados_voz.zip](data/resultados_voz.zip), junto con los registros de [frases.csv](data/frases.csv).

### Entrenamiento opcional

Con `ENTRENAR = True`, el segundo notebook ejecuta [modelo.py](notebooks/modelo.py) y lee los audios de [Hugging Face](https://huggingface.co/datasets/mrfakename/noisy-speech-files/tree/02bc68c5ad97ca55b9b7f3a7edd101585b0434e3). Transfiere unos 5,6 GB y requiere unos 2,3 GB de RAM para los audios, además de la memoria de la red.

Puedes reanudar desde `data/progreso_local.pt`. Si existe `data/resultados_locales.zip`, los notebooks 02 y 03 lo usan con preferencia. La app conserva los ejemplos originales.

## Fuente de los datos

Cassia Valentini-Botinhao (2017). [Noisy speech database for training speech enhancement algorithms and TTS models, 2016](https://doi.org/10.7488/ds/2117). University of Edinburgh, CSTR. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Convertí los audios a 16 kHz y generé las reconstrucciones con la U-Net.
