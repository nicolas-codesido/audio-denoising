"""Escucha de frases de VoiceBank + DEMAND ya procesadas por la U-Net."""
import base64
import csv
import wave
from pathlib import Path
from zipfile import ZipFile

import streamlit as st

APP = Path(__file__).resolve().parent


def pista(datos, clave, nombre):
    """El reproductor recibe muestras mono de 16 bits a 16 kHz."""
    with datos.open(f"{clave}/{nombre}.wav") as archivo, wave.open(archivo) as wav:
        return base64.b64encode(wav.readframes(wav.getnframes())).decode("ascii")


def indicador(fila, titulo, medida):
    antes = float(fila[medida + "_entrada"])
    ahora = float(fila[medida])
    if medida == "SI-SDR":
        valor, detalle = f"{ahora - antes:+.2f} dB", f"{antes:.2f} → {ahora:.2f} dB"
    else:
        valor = f"{ahora:.3f}"
        detalle = f"{antes:.3f} → {valor}"
    color = "#8cd8cb" if ahora >= antes else "#f1a466"
    return f"""<div><small>{titulo}</small>
        <strong style="color:{color}">{valor.replace('.', ',')}</strong>
        <span>{detalle.replace('.', ',')}</span></div>"""


st.set_page_config(page_title="Voz y ruido · U-Net", layout="wide")
st.html(APP / "player.css")
st.html("""
<div class="titulo">
    <small>VOZ Y RUIDO　 /　 U-NET</small>
    <h1>Reconstrucción de voz</h1>
</div>
""")

# El CSV conserva el orden de los niveles y las frases.
with ZipFile(APP / "ejemplos.zip") as datos:
    tabla = list(csv.DictReader(datos.read("ejemplos.csv").decode().splitlines()))
    niveles = list(dict.fromkeys(fila["nivel"] for fila in tabla))
    izquierda, derecha = st.columns(2)
    nivel = izquierda.selectbox("Intensidad del ruido", niveles)
    ejemplos = [fila for fila in tabla if fila["nivel"] == nivel]
    indice = derecha.selectbox("Ejemplo", range(len(ejemplos)), format_func=lambda i: f"Ejemplo {i + 1}")
    fila = ejemplos[indice]
    audios = [pista(datos, fila["id"], tipo) for tipo in ("noisy", "unet", "clean")]

st.caption("Pulsa reproducir y cambia de pista sin perder el punto de escucha.")
reproductor = st.components.v2.component(
    "escucha_unet", isolate_styles=False,
    html="""
    <div id="player">
        <div class="tracks"></div>
        <div class="bar">
            <button class="play" aria-label="Reproducir"></button>
            <input type="range" min="0" max="1" value="0" step="0.001" aria-label="Posición">
            <span class="clock"></span>
        </div>
    </div>""",
    js=(APP / "player.js").read_text(encoding="utf-8"),
)
reproductor(data=audios, key=fila["id"])

st.html(f"""<div class="kpi">
    {indicador(fila, "Fidelidad", "SI-SDR")}
    {indicador(fila, "Correlación", "Pearson")}
    {indicador(fila, "Inteligibilidad", "STOI")}
</div>""")
st.caption("Valores de esta frase · Con ruido → Reconstrucción. Ambas señales se evalúan respecto a la voz limpia.")
st.divider()
st.caption("Nicolás Codesido · [VoiceBank + DEMAND](https://doi.org/10.7488/ds/2117) · "
           "Cassia Valentini-Botinhao, University of Edinburgh · "
           "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · Audio a 16 kHz y reconstrucciones con U-Net.")
