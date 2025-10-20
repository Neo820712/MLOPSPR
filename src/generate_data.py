


import pandas as pd
import numpy as np

def generate_wine_data(n_samples=1000):
    """
    Genera datos sintéticos de vino para clasificación
    """
    np.random.seed(42)
    
    # Generar features
    alcohol = np.random.uniform(8, 15, n_samples)
    acidity = np.random.uniform(2.5, 4.0, n_samples)
    sugar = np.random.uniform(0.5, 15, n_samples)
    
    # Generar calidad basada en las features (lógica simple)
    quality = []
    for a, ac, s in zip(alcohol, acidity, sugar):
        score = 0
        if a > 11:
            score += 1
        if 3.0 < ac < 3.5:
            score += 1
        if 5 < s < 10:
            score += 1
        
        # Añadir ruido
        score += np.random.choice([-1, 0, 1])
        score = max(0, min(2, score))  # Limitar entre 0-2
        
        if score == 0:
            quality.append('bad')
        elif score == 1:
            quality.append('medium')
        else:
            quality.append('good')
    
    # Crear DataFrame
    df = pd.DataFrame({
        'alcohol': alcohol,
        'acidity': acidity,
        'sugar': sugar,
        'quality': quality
    })
    
    return df

if __name__ == "__main__":
    # Generar datos
    print("🍷 Generando datos de vino...")
    df = generate_wine_data(1000)
    
    # Crear directorio data si no existe
    import os
    os.makedirs('data', exist_ok=True)
    
    # Guardar
    df.to_csv('../data/wine_data.csv', index=False)
   
    
    print(f"✅ Generados {len(df)} registros")
    print(f"📁 Guardado en: data/wine_data.csv")
    print(f"\n📊 Distribución de calidad:")
    print(df['quality'].value_counts())
    print(f"\n🔍 Primeras filas:")
    print(df.head())
