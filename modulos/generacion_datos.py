# ============================================================
# ACTIVIDAD 1. GENERACION DE DATOS
# ============================================================

import numpy as np
import pandas as pd

import config


def generar_datos():
    """Genera los envios simulados, los guarda en CSV y devuelve el DataFrame."""
    print("\nGENERANDO DATOS DE ENVIOS...")

    n = config.TOTAL_ENVIOS

    distancia_km = np.random.uniform(1, 1500, n)
    peso_kg = np.random.uniform(0.1, 40, n)
    trafico = np.random.randint(1, 11, n)
    preparacion_horas = np.random.uniform(0.1, 12, n)
    paquetes = np.random.randint(1, 21, n)

    # Puntuacion de riesgo (intercepto recalibrado, ver config.py).
    puntuacion = (
            config.INTERCEPTO_RIESGO #segunda modificación, se le quito el -3.8 fijo
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )

    # Puntuacion -> probabilidad.
    probabilidad = 1 / (1 + np.exp(-puntuacion))

    # Variable objetivo.
    retraso = (np.random.random(n) < probabilidad).astype(int)

    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso,
    })

    print("\nPRIMEROS REGISTROS:")
    print(datos.head())

    print("\nINFORMACION:")
    print(datos.info())

    print("\nRESUMEN:")
    print(datos.describe())

    print("\nDISTRIBUCION DE RETRASOS:")
    print(datos["retraso"].value_counts())
    print("Porcentaje de retrasos:", round(datos["retraso"].mean() * 100, 2), "%") #tercer modificacion: imrpime porcentaje de retrazos

    datos.to_csv("datos/envios_logistica.csv", index=False)

    print("\nDATOS GENERADOS:", len(datos))

    return datos
