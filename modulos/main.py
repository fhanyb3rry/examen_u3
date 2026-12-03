# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# EXAMEN: SISTEMA INTELIGENTE DE DISTRIBUCION
#
# VERSION 2: PROGRAMA MODULAR
#
# Ejecutar desde esta carpeta:   python main.py
# ============================================================

import config
from generacion_datos import generar_datos
from random_forest import entrenar_random_forest
from kmeans import segmentar_kmeans
from verificacion import verificar


def main():
    config.configurar()

    datos = generar_datos()                 # Actividad 1
    entrenar_random_forest(datos)           # Actividad 2
    datos, k = segmentar_kmeans(datos)      # Actividad 3

    if config.EJECUTAR_CNN:                 # Actividad 4
        from cnn import entrenar_cnn
        entrenar_cnn()

    verificar(datos, k)                     # Actividad 5


if __name__ == "__main__":
    main()
