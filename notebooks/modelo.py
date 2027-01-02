"""Reconstrucción de voz con una U-Net y audios de VoiceBank + DEMAND a 16 kHz."""
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import requests
from fsspec.spec import AbstractBufferedFile
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

URL = ("https://huggingface.co/datasets/mrfakename/noisy-speech-files/resolve/"
       "02bc68c5ad97ca55b9b7f3a7edd101585b0434e3/")
TAMANOS = {"clean_trainset_28spk": 2486057279, "noisy_trainset_28spk": 2830205201,
           "clean_testset": 154332064, "noisy_testset": 170578854}
FS = 16000
NIVELES = {2.5: "Muy alto", 7.5: "Alto", 12.5: "Moderado", 17.5: "Bajo"}
RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data"
EJEMPLOS = RAIZ / "app" / "ejemplos.zip"
PROGRESO = DATOS / "progreso_local.pt"
LOCAL = DATOS / "resultados_locales.zip"


# Red neuronal y reconstrucción de una frase
def bajar(entrada, salida):
    conv = nn.Conv2d(entrada, salida, 4, stride=2, padding=1, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(salida), nn.LeakyReLU(0.2))


def subir(entrada, salida):
    conv = nn.ConvTranspose2d(entrada, salida, 4, stride=2, padding=1, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(salida), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1 = bajar(1, 16)
        self.b2 = bajar(16, 32)
        self.b3 = bajar(32, 64)
        self.b4 = bajar(64, 128)
        self.centro = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=2, dilation=2), nn.ReLU(),
        )
        self.s1 = subir(128, 64)
        self.s2 = subir(128, 32)
        self.s3 = subir(64, 16)
        self.s4 = subir(32, 8)
        self.salida = nn.Sequential(
            nn.Conv2d(9, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 1, 1), nn.Sigmoid(),
        )

    def forward(self, magnitud):
        f, t = magnitud.shape[-2:]
        x = torch.log1p(10 * magnitud[:, None])
        x = F.pad(x, (0, -t % 16, 0, -f % 16), mode="replicate")
        a = self.b1(x)
        b = self.b2(a)
        c = self.b3(b)
        d = self.b4(c)
        u = self.s1(d + self.centro(d))
        v = self.s2(torch.cat([u, c], dim=1))
        w = self.s3(torch.cat([v, b], dim=1))
        z = self.s4(torch.cat([w, a], dim=1))
        return self.salida(torch.cat([z, x], dim=1))[:, 0, :f, :t]


def resultados():
    """Prefiero los resultados locales si ya terminó el entrenamiento."""
    return LOCAL if LOCAL.is_file() else DATOS / "resultados_voz.zip"


def leer_tabla(ruta, nombre, **opciones):
    with ZipFile(ruta) as datos, datos.open(nombre) as archivo:
        return pd.read_csv(archivo, **opciones)


def cargar(ruta=DATOS / "resultados_voz.zip"):
    red = UNet()
    with ZipFile(ruta) as datos, datos.open("unet.pt") as archivo:
        red.load_state_dict(torch.load(archivo, map_location="cpu", weights_only=True))
    return red.eval()


def _espectro(x, ventana):
    return torch.stft(x, 512, hop_length=160, window=ventana,
                      return_complex=True, pad_mode="constant")


def _procesar(red, x, ventana):
    """Entrenamiento y predicción comparten la escala y la transformación del audio."""
    escala = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5) * 10
    z = _espectro(x / escala, ventana)
    limpio = z * red(z.abs())
    y = torch.istft(limpio, 512, hop_length=160, window=ventana, length=x.shape[-1])
    return y, limpio, escala


@torch.inference_mode()
def reconstruir(red, senal):
    x = torch.as_tensor(senal, dtype=torch.float32).reshape(1, -1)
    if x.numel() == 0 or not torch.isfinite(x).all():
        raise ValueError("Se necesita un audio finito con al menos una muestra.")
    y, _, escala = _procesar(red, x, torch.hann_window(512))
    return (y * escala)[0].numpy()


# fsspec gestiona la posición y los bloques en memoria. Solo pedimos el tramo necesario.
class ArchivoRemoto(AbstractBufferedFile):
    def __init__(self, nombre, bloque):
        super().__init__(fs=None, path=URL + nombre + "_wav.zip", size=TAMANOS[nombre],
                         block_size=bloque, cache_type="blockcache", cache_options={"maxblocks": 2})

    def _fetch_range(self, inicio, fin):
        # fsspec excluye el último byte del intervalo. HTTP lo incluye.
        fin = min(fin, self.size)
        cabecera = {"Range": f"bytes={inicio}-{fin - 1}", "Accept-Encoding": "identity"}
        esperado = f"bytes {inicio}-{fin - 1}/{self.size}"
        for intento in range(4):
            try:
                with requests.get(self.path, headers=cabecera, stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != esperado:
                        raise IOError("Tramo de audio incorrecto.")
                    if len(r.content) != fin - inicio:
                        raise IOError("Tramo incompleto.")
                    return r.content
            except OSError as error:
                if intento == 3:
                    raise ConnectionError("Comprueba la conexión y repite la celda.") from error
                time.sleep(2 ** intento)


def _audios(nombre, clave):
    bloque = (1 if clave else 32) * 2**20
    audios = {}
    with ArchivoRemoto(nombre, bloque) as archivo, ZipFile(archivo) as z:
        for info in sorted(z.infolist(), key=lambda item: item.header_offset):
            ruta = Path(info.filename)
            if ruta.suffix.lower() != ".wav" or not ruta.stem.startswith("p"):
                continue
            if clave is not None and ruta.stem != clave:
                continue
            fs, x = wavfile.read(BytesIO(z.read(info)))
            if fs != 48000 or x.ndim != 1 or x.dtype != np.int16:
                raise ValueError(f"Formato de audio inesperado en {ruta.stem}")
            y = resample_poly(_normalizar(x), 1, 3)
            audios[ruta.stem] = np.rint(y * 32768).clip(-32768, 32767).astype("int16")
            if len(audios) % 1000 == 0:
                print(nombre, len(audios), "frases", flush=True)
    return audios


def _parejas(grupo, clave=None):
    """Descargo en paralelo las dos versiones de las mismas frases."""
    parte = "trainset_28spk" if grupo == "train" else "testset"
    if clave is not None:
        esperadas = {clave}
    else:
        print("Leyendo desde la nube:", parte, flush=True)
        registro = pd.read_csv(DATOS / "frases.csv")
        esperadas = set(registro.loc[registro["grupo"] == grupo, "id"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        x, voz = pool.map(lambda tipo: _audios(f"{tipo}_{parte}", clave), ["noisy", "clean"])
    if x.keys() != voz.keys() or x.keys() != esperadas:
        raise ValueError("Los audios no coinciden con el registro del proyecto.")
    if any(len(x[k]) != len(voz[k]) for k in x):
        raise ValueError("No coinciden las duraciones de las parejas.")
    return {k: (x[k], voz[k]) for k in sorted(x)}


def _normalizar(x):
    return x.astype("float32") / 32768


def leer_frase(clave):
    """Leo la frase con ruido y su referencia limpia a 16 kHz."""
    x, voz = _parejas("test", clave)[clave]
    return FS, _normalizar(x), _normalizar(voz)


class Frases(Dataset):
    """Recortes de 1,27 s al azar al entrenar y centrados al validar."""
    def __init__(self, parejas, validar):
        self.validar = validar
        self.pares = [par for clave, par in parejas.items()
                      if clave.startswith(("p226_", "p287_")) == validar]

    def __len__(self):
        return len(self.pares)

    def __getitem__(self, i):
        x, voz = self.pares[i]
        largo = 160 * 127
        margen = max(0, len(x) - largo)
        inicio = margen // 2 if self.validar else torch.randint(margen + 1, ()).item()
        par = np.stack([a[inicio:inicio + largo] for a in (x, voz)])
        if par.shape[1] < largo:
            par = np.pad(par, ((0, 0), (0, largo - par.shape[1])))
        return torch.from_numpy(_normalizar(par))


def _perdida(red, par, ventana):
    y, estimado, escala = _procesar(red, par[:, 0], ventana)
    voz = par[:, 1] / escala
    real = _espectro(voz, ventana)
    error = F.l1_loss((estimado.abs() + 1e-6).sqrt(), (real.abs() + 1e-6).sqrt())
    return error + F.l1_loss(y, voz)


def _ajustar(epocas, progreso):
    parejas = _parejas("train")
    torch.manual_seed(42)
    equipo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lote = 32 if equipo.type == "cuda" else 8
    print("Entrenamiento en", equipo)
    train = DataLoader(Frases(parejas, False), batch_size=lote, shuffle=True)
    validacion = DataLoader(Frases(parejas, True), batch_size=lote)
    red = UNet().to(equipo)
    optimizador = torch.optim.AdamW(red.parameters(), lr=0.001)
    ventana = torch.hann_window(512, device=equipo)

    def recorrer(lotes, entrenar):
        red.train(entrenar)
        total = 0
        with torch.set_grad_enabled(entrenar):
            for i, par in enumerate(lotes, 1):
                error = _perdida(red, par.to(equipo), ventana)
                if entrenar:
                    optimizador.zero_grad(set_to_none=True)
                    error.backward()
                    nn.utils.clip_grad_norm_(red.parameters(), 5.0, error_if_nonfinite=True)
                    optimizador.step()
                total += error.item() * len(par)
                if i % 200 == 0:
                    print(f"Lote {i} de {len(lotes)}", flush=True)
        return total / len(lotes.dataset)

    historial = progreso["historial"]
    if historial:
        red.load_state_dict(progreso["red"])
        optimizador.load_state_dict(progreso["optimizador"])
        torch.set_rng_state(progreso["semilla"])
        print("Épocas recuperadas:", len(historial))

    for epoca in range(len(historial) + 1, epocas + 1):
        inicio = time.perf_counter()
        error = recorrer(train, entrenar=True)
        val = recorrer(validacion, entrenar=False)
        if not np.isfinite(val):
            raise ValueError("El error de validación no es finito.")
        historial.append(dict(epoca=epoca, train=error, validacion=val))
        if val < progreso["mejor"]:
            pesos = {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}
            progreso.update(mejor=val, epoca=epoca, pesos=pesos)

        # Conservo la última época para reanudar y los mejores pesos para predecir.
        progreso.update(red=red.state_dict(), optimizador=optimizador.state_dict(),
                        semilla=torch.get_rng_state())
        temporal = PROGRESO.with_suffix(".tmp")
        torch.save(progreso, temporal)
        temporal.replace(PROGRESO)
        print(f"Época {epoca} · entrenamiento {error:.4f} · validación {val:.4f} · "
              f"{time.perf_counter() - inicio:.0f} s", flush=True)
        if epoca - progreso["epoca"] >= 4:
            break


def _evaluar(pesos, parejas):
    from pystoi import stoi

    def medir(y, voz):
        # Para SI-SDR ajusto el volumen de la referencia antes de medir la distorsión.
        a = y.astype("float64") - y.mean(dtype="float64")
        b = voz.astype("float64") - voz.mean(dtype="float64")
        objetivo = b * (np.sum(a * b) / max(np.sum(b * b), 1e-12))
        db = 10 * np.log10((np.sum(objetivo**2) + 1e-12) / (np.sum((a - objetivo)**2) + 1e-12))
        return {"Pearson": np.corrcoef(y, voz)[0, 1], "SI-SDR": db,
                "STOI": stoi(voz, y, FS, extended=False), "RMSE": np.sqrt(np.mean((voz - y)**2))}

    red = UNet()
    red.load_state_dict(pesos)
    red.eval()
    filas = []
    for clave, par in parejas.items():
        x, voz = map(_normalizar, par)
        antes = medir(x, voz)
        despues = medir(reconstruir(red, x), voz)
        fila = dict(id=clave, persona=clave.split("_")[0], segundos=len(x) / FS)
        fila.update({k + "_entrada": v for k, v in antes.items()})
        fila.update(despues)
        fila["mejora_db"] = despues["SI-SDR"] - antes["SI-SDR"]
        filas.append(fila)
        if len(filas) % 100 == 0:
            print("Frases evaluadas:", len(filas), flush=True)
    tabla = pd.DataFrame(filas)
    if not np.isfinite(tabla.select_dtypes("number")).all().all():
        raise ValueError("Hay métricas no válidas.")
    return tabla


def entrenar(epocas=15):
    """Entrena o reanuda el modelo, lo evalúa y guarda los resultados locales."""
    if not isinstance(epocas, int) or epocas < 1:
        raise ValueError("Elige al menos una época.")
    progreso = dict(historial=[], mejor=float("inf"), epoca=0)
    if PROGRESO.exists():
        progreso = torch.load(PROGRESO, map_location="cpu", weights_only=True)
    n = len(progreso["historial"])
    if n < epocas and n - progreso["epoca"] < 4:
        _ajustar(epocas, progreso)

    tabla = _evaluar(progreso["pesos"], _parejas("test"))
    temporal = LOCAL.with_suffix(".tmp")
    buffer = BytesIO()
    torch.save(progreso["pesos"], buffer)
    with ZipFile(temporal, "w", ZIP_DEFLATED) as z:
        z.writestr("unet.pt", buffer.getvalue())
        z.writestr("resultados.csv", tabla.to_csv(index=False))
        z.writestr("entrenamiento.csv", pd.DataFrame(progreso["historial"]).to_csv(index=False))
    temporal.replace(LOCAL)
    print("Resultados guardados en", LOCAL)
    return LOCAL
