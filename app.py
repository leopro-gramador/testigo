# Testigo: toma una foto del tablero y te dice qué focos (testigos) están prendidos,
# qué tan urgente es cada uno y qué hacer.
#
# Cómo funciona:
#   1. Un modelo YOLO11 entrenado por mí (best.pt) encuentra los focos en la foto.
#   2. La tabla FOCOS (escrita a mano, a partir de manuales) explica cada foco.
#      La IA solo detecta; las explicaciones NO las inventa la IA.
#
# La página está hecha con Streamlit y publicada gratis en Streamlit Community Cloud.

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(page_title="Testigo", page_icon="🚗")


# 1) Cargar el modelo entrenado (solo una vez; Streamlit lo guarda en memoria)
@st.cache_resource
def cargar_modelo():
    return YOLO("best.pt")


modelo = cargar_modelo()

# 2) Tabla de significados. La llave es el nombre exacto de la clase del dataset.
#    urgencia: "rojo" = detente lo antes posible / "amarillo" = revisa pronto
FOCOS = {
    "Engine Overheating Warning Light": {
        "nombre": "Temperatura del motor",
        "urgencia": "rojo",
        "que_es": "El motor se está sobrecalentando.",
        "que_hacer": "Oríllate en un lugar seguro y apaga el motor. No abras el tapón del radiador en caliente. Llama a un mecánico o grúa.",
    },
    "Low Engine Oil Warning Light": {
        "nombre": "Presión de aceite",
        "urgencia": "rojo",
        "que_es": "Falta aceite o el motor no tiene suficiente presión de aceite.",
        "que_hacer": "Detente y apaga el motor lo antes posible; seguir manejando puede dañarlo. Revisa el nivel de aceite con la varilla.",
    },
    "Braking System Issue": {
        "nombre": "Sistema de frenos",
        "urgencia": "rojo",
        "que_es": "El freno de mano está puesto o hay un problema con los frenos (por ejemplo, poco líquido de frenos).",
        "que_hacer": "Primero revisa que hayas quitado el freno de mano. Si sigue prendido, no manejes y lleva el coche al taller.",
    },
    "Charging System Issue": {
        "nombre": "Batería / carga",
        "urgencia": "rojo",
        "que_es": "La batería no se está cargando (alternador o banda).",
        "que_hacer": "El coche puede apagarse pronto. Apaga radio y aire acondicionado y ve directo a un taller cercano.",
    },
    "SRS-Airbag": {
        "nombre": "Bolsas de aire",
        "urgencia": "amarillo",
        "que_es": "Hay una falla en las bolsas de aire.",
        "que_hacer": "Puedes manejar, pero las bolsas de aire podrían no abrirse en un choque. Llévalo a revisar pronto.",
    },
    "Check Engine": {
        "nombre": "Check engine (falla del motor)",
        "urgencia": "amarillo",
        "que_es": "La computadora del coche detectó una falla del motor o de emisiones.",
        "que_hacer": "Revisa pronto con un escáner en el taller. Si el foco parpadea, es grave: baja la velocidad y ve al taller ya.",
    },
    "Anti Lock Braking System": {
        "nombre": "ABS (frenos antibloqueo)",
        "urgencia": "amarillo",
        "que_es": "El sistema ABS tiene una falla. Los frenos normales siguen funcionando.",
        "que_hacer": "Maneja con más cuidado, sobre todo con lluvia, y llévalo a revisar pronto.",
    },
    "Electronic Stability Problem -ESP-": {
        "nombre": "Control de estabilidad (ESP)",
        "urgencia": "amarillo",
        "que_es": "El control de estabilidad está apagado o tiene una falla. Si solo parpadea un momento al derrapar, es normal.",
        "que_hacer": "Si se queda prendido, maneja con cuidado en curvas y lluvia y llévalo a revisar.",
    },
    "Low Tire Pressure Warning Light": {
        "nombre": "Presión de llantas",
        "urgencia": "amarillo",
        "que_es": "Al menos una llanta tiene poca presión.",
        "que_hacer": "Revisa y llena las llantas en la próxima gasolinera. Si una se ve ponchada, no sigas manejando.",
    },
    "Master warning light": {
        "nombre": "Alerta general",
        "urgencia": "amarillo",
        "que_es": "El coche tiene un aviso que mostrar.",
        "que_hacer": "Revisa la pantalla del tablero o el manual para ver qué aviso es.",
    },
}


def buscar_focos(foto):
    """Corre el modelo y regresa la foto marcada y {clase: seguridad en %}."""
    # 3) El modelo busca focos con al menos 40% de seguridad
    resultado = modelo.predict(foto, conf=0.4)[0]

    # 4) Guardar cada foco una sola vez, con su mayor seguridad
    detectados = {}
    for caja in resultado.boxes:
        clase = modelo.names[int(caja.cls)]
        seguridad = round(float(caja.conf) * 100)
        detectados[clase] = max(seguridad, detectados.get(clase, 0))

    # La foto con cuadros viene en BGR; [..., ::-1] la pasa a RGB
    foto_marcada = resultado.plot()[..., ::-1]
    return foto_marcada, detectados


# 5) La página
st.title("🚗 Testigo")
st.write("Toma una foto de tu tablero y te digo qué focos están prendidos, "
         "qué tan urgente es y qué hacer.")

archivo = st.file_uploader("Foto del tablero", type=["jpg", "jpeg", "png", "webp"])

if archivo is not None:
    # exif_transpose endereza las fotos de celular que vienen giradas
    foto = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")

    with st.spinner("Buscando focos..."):
        foto_marcada, detectados = buscar_focos(foto)

    st.image(foto_marcada, caption="Focos encontrados", width="stretch")

    if not detectados:
        st.info("No encontré focos encendidos. Prueba con una foto más cerca, "
                "de frente y sin reflejos.")

    # 6) Explicar cada foco, los rojos primero
    orden = sorted(
        detectados.items(),
        key=lambda par: (FOCOS.get(par[0], {}).get("urgencia") != "rojo", -par[1]),
    )
    for clase, seguridad in orden:
        info = FOCOS.get(clase)
        if info is None:  # clase que no está en la tabla
            st.write(f"⚪ **{clase}** ({seguridad}% seguro)")
            continue
        texto = (f"**{info['nombre']}** · {seguridad}% seguro\n\n"
                 f"**Qué es:** {info['que_es']}\n\n"
                 f"**Qué hacer:** {info['que_hacer']}")
        if info["urgencia"] == "rojo":
            st.error("🔴 DETENTE\n\n" + texto)
        else:
            st.warning("🟡 REVISA PRONTO\n\n" + texto)

    st.caption("Testigo es una ayuda, no sustituye al manual de tu coche ni al mecánico.")
