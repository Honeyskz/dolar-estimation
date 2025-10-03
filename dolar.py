import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# ---------------------------
# 1️⃣ Función: procesar tabla HTML segura
# ---------------------------
def procesar_html(html):
    soup = BeautifulSoup(html, "html.parser")
    # Buscamos la tabla con cualquier clase o la primera disponible
    tabla = soup.find("table")
    
    if tabla is None:
        print("❌ No se encontró ninguna tabla en el HTML")
        return pd.DataFrame()
    
    datos = []
    tbody = tabla.find("tbody")
    if tbody is None:
        print("❌ La tabla no tiene <tbody>")
        return pd.DataFrame()
    
    filas = tbody.find_all("tr")
    
    for fila in filas:
        celdas = fila.find_all("td")
        if len(celdas) >= 3:
            fecha = celdas[0].text.strip()
            compra = celdas[1].text.strip().replace(",", ".")
            venta = celdas[2].text.strip().replace(",", ".")
            try:
                datos.append([fecha, float(compra), float(venta)])
            except ValueError:
                continue  # salta filas con datos inválidos
    
    df = pd.DataFrame(datos, columns=["Fecha", "Compra", "Venta"])
    if df.empty:
        print("❌ No se pudo procesar ningún dato de la tabla")
        return df
    
    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["Fecha"])
    df = df.sort_values("Fecha").reset_index(drop=True)
    return df

# ---------------------------
# 2️⃣ Función: mostrar estadísticas básicas
# ---------------------------
def mostrar_estadisticas(df):
    print("📊 Estadísticas básicas:")
    print(df.describe())
    df["Rendimiento"] = df["Venta"].pct_change()
    print("\n📊 Rendimiento promedio diario: {:.4f}".format(df["Rendimiento"].mean()))
    print("📊 Volatilidad diaria: {:.4f}".format(df["Rendimiento"].std()))

# ---------------------------
# 3️⃣ Función: graficar serie histórica
# ---------------------------
def graficar_historico(df):
    plt.figure(figsize=(12,6))
    plt.plot(df["Fecha"], df["Venta"], label="Cotización Histórica", color="blue")
    plt.xlabel("Fecha")
    plt.ylabel("Precio de Venta ($ARS)")
    plt.title("Evolución de la Cotización")
    plt.xticks(rotation=45)
    plt.legend()
    plt.show()

# ---------------------------
# 4️⃣ Función: simulación Random Walk
# ---------------------------
def simulacion_random_walk(df, dias_prediccion=30):
    np.random.seed(42)
    ultimo_precio = df["Venta"].iloc[-1]
    media_rend = df["Venta"].pct_change().dropna().mean()
    std_rend = df["Venta"].pct_change().dropna().std()
    
    precios_sim = [ultimo_precio]
    fechas_pred = pd.date_range(start=df["Fecha"].iloc[-1], periods=dias_prediccion+1, freq="D")
    
    for _ in range(dias_prediccion):
        cambio = np.random.normal(media_rend, std_rend)
        nuevo_precio = precios_sim[-1] * (1 + cambio)
        precios_sim.append(nuevo_precio)
    
    plt.figure(figsize=(12,6))
    plt.plot(df["Fecha"], df["Venta"], label="Histórico", color="blue")
    plt.plot(fechas_pred, precios_sim, label="Random Walk", linestyle="dashed", color="red")
    plt.xlabel("Fecha")
    plt.ylabel("Cotización ($ARS)")
    plt.title("Simulación de Random Walk")
    plt.xticks(rotation=45)
    plt.legend()
    plt.show()
    
    return pd.DataFrame({"Fecha": fechas_pred, "RandomWalk": precios_sim})

# ---------------------------
# 5️⃣ Función: predicción ARIMA
# ---------------------------
def prediccion_arima(df, dias_prediccion=30, orden=(5,1,0)):
    modelo = ARIMA(df["Venta"], order=orden)
    modelo_fit = modelo.fit()
    predicciones = modelo_fit.forecast(steps=dias_prediccion)
    fechas_futuras = pd.date_range(start=df["Fecha"].iloc[-1], periods=dias_prediccion, freq="D")
    
    plt.figure(figsize=(12,6))
    plt.plot(df["Fecha"], df["Venta"], label="Histórico", color="blue")
    plt.plot(fechas_futuras, predicciones, label="Predicción ARIMA", linestyle="dashed", color="green")
    plt.xlabel("Fecha")
    plt.ylabel("Cotización ($ARS)")
    plt.title("Predicción de la Cotización con ARIMA")
    plt.xticks(rotation=45)
    plt.legend()
    plt.show()
    
    return pd.DataFrame({"Fecha": fechas_futuras, "Predicción": predicciones})

# ---------------------------
# 6️⃣ Función: exportar resultados a CSV
# ---------------------------
def exportar_csv(df, nombre_archivo="resultados.csv"):
    if df.empty:
        print("❌ No hay datos para exportar")
        return
    df.to_csv(nombre_archivo, index=False)
    print(f"✅ Resultados exportados a {nombre_archivo}")

# ---------------------------
# 7️⃣ Uso de las funciones
# ---------------------------
html = """<table class="general-historical__table table"><thead><tr><th>Fecha</th><th>Compra</th><th>Venta</th></tr></thead><tbody><tr><td>10/02/2025</td><td>1185,00</td><td>1205,00</td></tr><tr><td>07/02/2025</td><td>1185,00</td><td>1205,00</td></tr><tr><td>06/02/2025</td><td>1195,00</td><td>1215,00</td></tr></tbody></table>"""

df = procesar_html(html)

if df.empty:
    print("❌ No se puede continuar sin datos")
else:
    mostrar_estadisticas(df)
    graficar_historico(df)
    rw_df = simulacion_random_walk(df, dias_prediccion=30)
    arima_df = prediccion_arima(df, dias_prediccion=30)
    exportar_csv(arima_df, "prediccion_arima.csv")

