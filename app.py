"""Aplicación Streamlit para analizar apariciones de objetos en CCTV con YOLO."""

import os
import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Análisis CCTV con IA", page_icon="📹", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent / "best_CCTV_V1.pt"
COLUMNS = ["Objeto", "Tiempo_segundos", "Minuto_segundo", "Confianza"]


def tiempo_texto(segundos):
    total = max(0, int(segundos))
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


@st.cache_resource(show_spinner="Cargando modelo YOLO...")
def cargar_modelo(path):
    return YOLO(path)


def analizar_video(path, modelo, confianza, intervalo, progreso):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("El video no se puede abrir. Verifica que el archivo no esté dañado.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:
        cap.release()
        raise ValueError("No fue posible obtener los FPS del video.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    salto = max(1, round(fps * intervalo))
    registros = []
    numero = 0
    try:
        while True:
            ok, cuadro = cap.read()
            if not ok:
                break
            if numero % salto == 0:
                segundos = numero / fps
                resultado = modelo.predict(cuadro, conf=confianza, imgsz=512, verbose=False)[0]
                if resultado.boxes is not None:
                    for box in resultado.boxes:
                        idx = int(box.cls[0].item())
                        registros.append({
                            "Objeto": str(modelo.names[idx]),
                            "Tiempo_segundos": round(segundos, 3),
                            "Minuto_segundo": tiempo_texto(segundos),
                            "Confianza": round(float(box.conf[0].item()) * 100, 2),
                        })
            numero += 1
            if total_frames > 0 and numero % max(1, round(fps * 5)) == 0:
                progreso.progress(min(numero / total_frames, 1.0))
    finally:
        cap.release()
    progreso.progress(1.0)
    return pd.DataFrame(registros, columns=COLUMNS), numero / fps


def generar_eventos(df, intervalo):
    filas = []
    if df.empty:
        return pd.DataFrame(columns=["Objeto", "Inicio", "Fin", "Duración aproximada (s)", "Confianza máxima (%)"])

    for objeto, grupo in df.groupby("Objeto"):
        # Una detección por tiempo puede contener varios objetos de la misma clase.
        muestras = (grupo.groupby("Tiempo_segundos", as_index=False)
                    .agg(confianza=("Confianza", "max"))
                    .sort_values("Tiempo_segundos"))
        inicio = anterior = float(muestras.iloc[0]["Tiempo_segundos"])
        confianza_max = float(muestras.iloc[0]["confianza"])
        for fila in muestras.iloc[1:].itertuples(index=False):
            actual = float(fila.Tiempo_segundos)
            if actual - anterior > intervalo * 1.5 + 0.15:
                filas.append({
                    "Objeto": objeto,
                    "Inicio": tiempo_texto(inicio),
                    "Fin": tiempo_texto(anterior),
                    "Duración aproximada (s)": round(anterior - inicio, 1),
                    "Confianza máxima (%)": round(confianza_max, 2),
                })
                inicio = actual
                confianza_max = float(fila.confianza)
            else:
                confianza_max = max(confianza_max, float(fila.confianza))
            anterior = actual
        filas.append({
            "Objeto": objeto,
            "Inicio": tiempo_texto(inicio),
            "Fin": tiempo_texto(anterior),
            "Duración aproximada (s)": round(anterior - inicio, 1),
            "Confianza máxima (%)": round(confianza_max, 2),
        })
    return pd.DataFrame(filas).sort_values(["Inicio", "Objeto"]).reset_index(drop=True)


st.title("📹 Sistema de Análisis CCTV con Inteligencia Artificial")
st.write("Carga un video para conocer en qué minutos y segundos aparecen los objetos reconocidos por tu modelo YOLO.")
st.caption("No se crea ni se guarda un video procesado. Los tiempos son aproximados según los cuadros analizados.")

with st.sidebar:
    st.header("Configuración")
    confianza = st.slider("Confianza mínima", 0.10, 0.95, 0.35, 0.05)
    intervalo = st.selectbox("Analizar un cuadro cada", [1, 2, 3, 5], format_func=lambda x: f"{x} segundo(s)")
    st.info("Una detección no confirma pérdida, robo ni cantidad de objetos únicos.")

if not MODEL_PATH.is_file():
    st.error(f"No se encontró el modelo: {MODEL_PATH.name}. Colócalo junto a app.py.")
    st.stop()

archivo = st.file_uploader("Selecciona un video CCTV", type=["mp4", "avi", "mov", "mkv", "wmv"])
if archivo is not None:
    st.write(f"**Archivo:** {archivo.name}  |  **Tamaño:** {archivo.size / 1024**2:.1f} MB")
    if st.button("Analizar video", type="primary"):
        try:
            modelo = cargar_modelo(str(MODEL_PATH))
            sufijo = Path(archivo.name).suffix.lower()
            with tempfile.TemporaryDirectory() as directorio:
                ruta = Path(directorio) / f"entrada{sufijo}"
                with open(ruta, "wb") as destino:
                    while bloque := archivo.read(1024 * 1024):
                        destino.write(bloque)
                barra = st.progress(0)
                with st.spinner("Analizando el video..."):
                    df, duracion = analizar_video(ruta, modelo, confianza, intervalo, barra)
            st.session_state["analisis_cctv"] = {
                "df": df, "duracion": duracion,
                "intervalo": intervalo, "nombre": archivo.name,
            }
        except Exception as exc:
            st.error(f"No se pudo analizar el video: {exc}")

analisis = st.session_state.get("analisis_cctv")
if analisis:
    df = analisis["df"]
    st.header("Resultados del análisis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Duración del video", tiempo_texto(analisis["duracion"]))
    c2.metric("Detecciones por cuadros", len(df))
    c3.metric("Clases detectadas", df["Objeto"].nunique() if not df.empty else 0)

    if df.empty:
        st.warning("No se encontraron objetos con la confianza seleccionada.")
    else:
        resumen = (df.groupby("Objeto", as_index=False)
                   .agg(Detecciones=("Objeto", "size"),
                        Primera=("Tiempo_segundos", "min"),
                        Ultima=("Tiempo_segundos", "max"),
                        Confianza_maxima=("Confianza", "max")))
        resumen["Primera"] = resumen["Primera"].map(tiempo_texto)
        resumen["Ultima"] = resumen["Ultima"].map(tiempo_texto)
        st.subheader("Resumen por objeto")
        st.dataframe(resumen, use_container_width=True, hide_index=True)
        st.bar_chart(df["Objeto"].value_counts())

        st.subheader("Minutos y segundos de aparición")
        eventos = generar_eventos(df, analisis["intervalo"])
        clases = sorted(df["Objeto"].unique())
        filtro = st.multiselect("Filtrar objetos", clases, default=clases)
        eventos_visibles = eventos[eventos["Objeto"].isin(filtro)]
        st.dataframe(eventos_visibles, use_container_width=True, hide_index=True)

        st.subheader("Detalle de detecciones")
        st.dataframe(df[df["Objeto"].isin(filtro)], use_container_width=True, hide_index=True)
        st.download_button("Descargar intervalos (CSV)",
                           eventos_visibles.to_csv(index=False).encode("utf-8-sig"),
                           "intervalos_cctv.csv", "text/csv")
        st.download_button("Descargar detecciones (CSV)",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           "detecciones_cctv.csv", "text/csv")
        st.caption("Los intervalos agrupan detecciones cercanas de una clase; no identifican objetos individuales ni prueban continuidad física.")
