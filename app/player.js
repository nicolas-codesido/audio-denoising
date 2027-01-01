export default function ({parentElement, data}) {
  const root = parentElement.querySelector("#player");
  const play = root.querySelector(".play");
  const slider = root.querySelector("input");
  const reloj = root.querySelector(".clock");
  const pistas = root.querySelector(".tracks");
  const nombres = ["Con ruido", "Reconstrucción", "Voz limpia"];
  const frecuencia = 16000;
  const ondas = data.map(texto => {
    const bytes = Uint8Array.from(atob(texto), c => c.charCodeAt(0));
    return Float32Array.from(new Int16Array(bytes.buffer), x => x / 32768);
  });
  const duracion = ondas[0].length / frecuencia;
  let pico = 0.0001;
  for (const onda of ondas) for (const x of onda) pico = Math.max(pico, Math.abs(x));

  // Las tres ondas comparten escala y posición.
  function grafico(onda) {
    const paso = onda.length / 300;
    let barras = "";
    for (let i = 0; i < 300; i++) {
      let alto = 0;
      for (let j = Math.floor(i * paso); j < Math.floor((i + 1) * paso); j++)
        alto = Math.max(alto, Math.abs(onda[j]));
      alto = Math.max(0.7, 48 * alto / pico);
      barras += "M" + (i + 0.5) + " " + (50 - alto) + "v" + (2 * alto);
    }
    return '<svg viewBox="0 0 300 100" preserveAspectRatio="none" aria-hidden="true">' +
           '<path stroke="currentColor" stroke-width=".76" d="' + barras + '"/></svg>';
  }

  // Un único reloj de audio. Cambiar de pista solo modifica el volumen.
  const audio = new AudioContext();
  const canales = ondas.map(() => {
    const gain = audio.createGain();
    gain.connect(audio.destination);
    return gain;
  });
  pistas.replaceChildren();
  const botones = ondas.map((onda, i) => {
    const boton = document.createElement("button");
    boton.className = "row";
    boton.innerHTML = '<span class="name">' + nombres[i] + '</span><span class="wave">' + grafico(onda) + '</span>';
    boton.onclick = () => botones.forEach((b, j) => {
      b.setAttribute("aria-pressed", i === j);
      canales[j].gain.setTargetAtTime(i === j ? 1 : 0, audio.currentTime, 0.005);
    });
    pistas.append(boton);
    return boton;
  });
  botones[0].click();

  const buffers = ondas.map(onda => {
    const buffer = audio.createBuffer(1, onda.length, frecuencia);
    buffer.copyToChannel(onda, 0);
    return buffer;
  });
  let fuentes = [], inicio = 0, posicion = 0, frame;
  const segundos = t => t.toFixed(2).replace(".", ",");

  function pintar() {
    if (fuentes.length) {
      posicion = Math.max(0, audio.currentTime - inicio);
      if (posicion >= duracion) return parar(0);
      frame = requestAnimationFrame(pintar);
    }
    slider.value = posicion / duracion;
    root.style.setProperty("--pos", 100 * posicion / duracion + "%");
    reloj.textContent = segundos(posicion) + " / " + segundos(duracion) + " s";
  }

  function parar(t) {
    cancelAnimationFrame(frame);
    fuentes.forEach(f => f.stop());
    fuentes = [];
    posicion = t;
    play.setAttribute("aria-label", "Reproducir");
    pintar();
  }

  function reproducir() {
    if (posicion >= duracion) posicion = 0;
    audio.resume();
    const cuando = audio.currentTime + 0.015;
    inicio = cuando - posicion;
    fuentes = buffers.map((buffer, i) => {
      const fuente = audio.createBufferSource();
      fuente.buffer = buffer;
      fuente.connect(canales[i]);
      fuente.start(cuando, posicion);
      return fuente;
    });
    play.setAttribute("aria-label", "Pausar");
    pintar();
  }

  play.onclick = () => fuentes.length ? parar(posicion) : reproducir();
  slider.oninput = () => {
    const continuar = fuentes.length > 0;
    parar(slider.value * duracion);
    if (continuar && posicion < duracion) reproducir();
  };
  pintar();
  return () => { cancelAnimationFrame(frame); audio.close(); };
}
