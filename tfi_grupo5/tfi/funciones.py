"""Funciones propias del TFI de Probabilidad y Estadística (Grupo 5).

Base: Argentina Car Prices (Kaggle, A. T. Bektas) - publicaciones de vehículos.
Todas las funciones se usan desde notebooks/tfi_legajo_31191.ipynb.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

FUENTE = "Elaboración propia en base a Argentina Car Prices (Kaggle, A. T. Bektas)"

# Códigos que esta base (u otras similares) podrían usar para "sin dato".
CODIGOS_NO_RESPUESTA = ["", "-", "—", "na", "n/a", "nan", "none", "null", "-1", "-9", "99", "999"]

COLUMNAS_CRITICAS = ["kilometres", "money", "year", "door", "gear", "brand", "currency"]
ORDEN_O = ["Antiguo", "Seminuevo", "Moderno"]
ORDEN_W = ["2-3 puertas", "4 puertas", "5 puertas"]


# --------------------------------------------------------------------------
# Parte 1 - Preparación de datos
# --------------------------------------------------------------------------
def limpiar_no_respuesta(df, columnas_texto=None):
    """Quita espacios de las columnas de texto y convierte los códigos de no
    respuesta en NaN. Solo toca columnas de texto (los números no se alteran)."""
    df = df.copy()
    if columnas_texto is None:
        columnas_texto = [c for c in df.columns
                          if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    for c in columnas_texto:
        texto = df[c].astype(str).str.strip()
        es_codigo = texto.str.lower().isin(CODIGOS_NO_RESPUESTA)
        df[c] = texto.where(~es_codigo & df[c].notna(), np.nan)
    return df


def preparar(df):
    """Aplica todos los filtros y devuelve df_pob (la población finita conocida).

    Pasos: (1) códigos de no respuesta -> NaN, (2) se descartan filas con vacíos
    en las variables de los seis roles, (3) tipos, (4) rangos plausibles,
    (5) variables derivadas (B, w_grupo, o_3), (6) validaciones con assert.
    El conteo de filas que cae en cada filtro queda en df_pob.attrs['log'].
    """
    log = {"filas_iniciales": len(df)}
    d = limpiar_no_respuesta(df)

    d = d.dropna(subset=COLUMNAS_CRITICAS)
    log["tras_quitar_vacios_en_roles"] = len(d)

    d["kilometres"] = d["kilometres"].astype(float)
    d["money"] = d["money"].astype(float)
    d["year"] = d["year"].astype(int)
    d["door"] = d["door"].astype(float).astype(int)

    d = d[(d["kilometres"] >= 0) & (d["kilometres"] <= 1_000_000)]
    d = d[(d["year"] >= 1900) & (d["year"] <= 2026)]
    d = d[(d["door"] >= 2) & (d["door"] <= 6)]
    d = d[d["money"] > 0]
    log["tras_rangos_plausibles"] = len(d)

    # B: el precio está publicado en dólares
    assert set(d["currency"].str.lower().unique()) <= {"pesos", "dólares"}, "Moneda inesperada"
    d["es_dolar"] = d["currency"].str.lower().eq("dólares")

    # W agrupada con pd.cut (2 y 3 puertas juntas: son pocos casos)
    d["w_grupo"] = pd.cut(d["door"], bins=[0, 3, 4, 6], labels=ORDEN_W)
    # O: antigüedad en 3 categorías ordenadas (terciles del año del vehículo)
    d["o_3"] = pd.qcut(d["year"], q=3, labels=ORDEN_O)
    d["o_3"] = d["o_3"].astype(pd.CategoricalDtype(categories=ORDEN_O, ordered=True))

    d["gear"] = d["gear"].astype("category")
    d["brand"] = d["brand"].astype("category").cat.remove_unused_categories()
    d = d.reset_index(drop=True)

    # ---- validaciones ----
    assert d["kilometres"].notna().all() and (d["kilometres"] >= 0).all(), "X con vacíos o negativos"
    assert d["w_grupo"].notna().all(), "w_grupo con vacíos (pd.cut dejó puertas afuera)"
    assert d["o_3"].notna().all(), "o_3 con vacíos"
    assert d["es_dolar"].dtype == bool
    assert 0.02 <= d["es_dolar"].mean() <= 0.50, "La proporción de B está fuera de [2 %, 50 %]"
    assert len(d) >= 500, "Menos de 500 filas tras la limpieza"

    log["filas_finales"] = len(d)
    d.attrs["log"] = log
    return d


# --------------------------------------------------------------------------
# Parte 2 - Medidas resumen implementadas a mano (sin pandas ni numpy)
# --------------------------------------------------------------------------
def media(x):
    x = list(x)
    total = 0.0
    for v in x:
        total += v
    return total / len(x)


def varianza_pob(x):
    """Varianza poblacional (ddof=0)."""
    x = list(x)
    mu = media(x)
    acumulado = 0.0
    for v in x:
        acumulado += (v - mu) ** 2
    return acumulado / len(x)


def mediana(x):
    ordenado = sorted(x)
    n = len(ordenado)
    mitad = n // 2
    if n % 2 == 1:
        return float(ordenado[mitad])
    return (ordenado[mitad - 1] + ordenado[mitad]) / 2


# --------------------------------------------------------------------------
# Parte 4 - Teorema de Bayes
# --------------------------------------------------------------------------
def bayes(priori, verosimilitud):
    """Devuelve las probabilidades a posteriori P(E_i | B).

    priori: P(E_i);  verosimilitud: P(B | E_i)  (listas o Series, mismo orden)."""
    priori = np.asarray(priori, dtype=float)
    verosimilitud = np.asarray(verosimilitud, dtype=float)
    conjunta = priori * verosimilitud
    return conjunta / conjunta.sum()


# --------------------------------------------------------------------------
# Parte 5 - PMF "a mano" (para comparar luego con scipy.stats)
# --------------------------------------------------------------------------
def pmf_binomial(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def pmf_hipergeometrica(k, N, K, n):
    """P(Z=k): n extracciones sin reposición de N elementos, K de ellos 'éxito'."""
    if k < max(0, n - (N - K)) or k > min(n, K):
        return 0.0
    return math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n)


def pmf_poisson(k, lam):
    return math.exp(-lam) * lam ** k / math.factorial(k)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def guardar_fig(fig, nombre, carpeta="figuras"):
    """Agrega la fuente al pie y exporta con dpi=150 (no se usan capturas)."""
    Path(carpeta).mkdir(parents=True, exist_ok=True)
    fig.text(0.99, 0.005, FUENTE, ha="right", va="bottom", fontsize=7, color="gray")
    fig.savefig(Path(carpeta) / f"{nombre}.png", dpi=150, bbox_inches="tight")


def a_json(obj):
    """Convierte tipos de numpy/pandas a tipos nativos para guardar en JSON."""
    if isinstance(obj, dict):
        return {str(k): a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [a_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
