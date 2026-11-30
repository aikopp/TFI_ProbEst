# TFI — Probabilidad y Estadística con datos reales (Grupo 5)
Tecnicatura Universitaria en Programación · UTN F.R. Resistencia

## Ficha de la base
| Campo | Detalle |
|---|---|
| Nombre | Argentina Car Prices |
| Fuente | Kaggle, Ahmet Talha Bektas — https://www.kaggle.com/datasets/ahmettalhabektas/argentina-car-prices |
| Licencia | Kaggle: *Other (specified in description)*. La descripción del dataset no detalla términos de uso; los datos provienen de web scraping, por lo que se usan solo con fines académicos en este trabajo |
| Fecha de descarga | 28/09/2026 |
| Unidad de análisis | Una publicación de un vehículo en venta en Argentina |
| Tamaño | 510 filas × 12 columnas originales; 509 filas en la población final (`df_pob`) |

| Rol | Variable | Tipo |
|---|---|---|
| X | `kilometres` | Cuantitativa continua |
| W | `door` | Cuantitativa discreta |
| G | `gear` | Cualitativa nominal (Manual / Automática) |
| O | `o_3` (terciles de `year`) | Cualitativa ordinal (Antiguo < Seminuevo < Moderno) |
| B | `es_dolar` (`currency == "dólares"`) | Evento binario (16,1 %) |
| U | `brand` | Unidad de agrupamiento (27 marcas; 5 tienen una sola publicación, limitación discutida en la Parte 5.4) |

**Pregunta de interés:** ¿cuál es la probabilidad de que una publicación esté expresada en dólares y cómo varía según la transmisión, la antigüedad y la marca?

## Estructura
```
datos/        argentina_cars.csv (original), df_pob.csv (población limpia), parametros.json
notebooks/    tfi_legajo_31191.ipynb  (una sección por parte)
figuras/      gráficos exportados con dpi=150
funciones.py  funciones propias (preparar, media, varianza_pob, mediana, bayes, pmf_*)
requirements.txt
```

## Cómo ejecutar
- **Local:** `pip install -r requirements.txt`, abrir `notebooks/tfi_legajo_31191.ipynb` y elegir *Reiniciar y ejecutar todo*.
- **Colab:** subir la carpeta completa del proyecto (por ejemplo a Drive), abrir el notebook desde `notebooks/` y ejecutar todo. El notebook busca la carpeta que contiene `datos/` y `funciones.py` a partir de su ubicación.

Al ejecutarlo se regeneran `datos/df_pob.csv`, `datos/parametros.json` y las figuras de `figuras/`.

## Semilla y reproducibilidad
Una única constante `SEMILLA = 31191` (legajo de un integrante del grupo), definida en la primera celda del notebook. Cada sección aleatoria (3.4 y 5.5) crea su propio `np.random.default_rng(SEMILLA)`, así que el resultado no depende del orden de ejecución. Los archivos de `datos/parametros.json` y `figuras/` incluidos en el repositorio corresponden a una corrida completa con esa semilla.
