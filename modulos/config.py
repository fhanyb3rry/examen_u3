# ============================================================
# CONFIGURACION GENERAL
# Valores compartidos por todos los modulos.
# ============================================================

import os
import numpy as np
import torch

SEMILLA = 42
TOTAL_ENVIOS = 1_000_000

# False permite trabajar primero con las actividades 1, 2 y 3.
EJECUTAR_CNN = True

VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
]

CARPETAS = ["datos", "modelos", "resultados"]

# modificación uno: intercepto de la puntuacion de riesgo
INTERCEPTO_RIESGO = -13.0 

# MODIFICACION 3: rango de k que se evalua en K-Means.
K_MIN = 2
K_MAX = 8
MUESTRA_SILHOUETTE = 10_000


def configurar():
    """Fija semillas y crea las carpetas de trabajo."""
    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)

    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)

    for carpeta in CARPETAS:
        os.makedirs(carpeta, exist_ok=True)
