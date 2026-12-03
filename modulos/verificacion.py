# ============================================================
# ACTIVIDAD 5. VERIFICACION GENERAL
# ============================================================

import config


def verificar(datos, k):
    """Valida la integridad de los datos generados y segmentados."""
    print("\n" + "=" * 65)
    print("VERIFICACION GENERAL")
    print("=" * 65)

    print("Total de registros:", len(datos))
    print("Columnas:", list(datos.columns))
    print("Valores nulos:", datos.isnull().sum().sum())
    print("Cantidad de clusters:", datos["cluster"].nunique(), "(k elegido:", k, ")")

    assert len(datos) == config.TOTAL_ENVIOS
    assert datos.isnull().sum().sum() == 0
    assert datos["cluster"].nunique() == k
    assert datos["retraso"].isin([0, 1]).all()

    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")
    print("\nPROYECTO FINALIZADO.")
