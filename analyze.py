import pandas as pd
import matplotlib.pyplot as plt
import glob
import re
import os

# Configuration
LOG_DIR = "nvprof_logs"
OUTPUT_DIR = "charts"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def parse_filename(filename):
    basename = os.path.basename(filename)
    match = re.search(r"add_(\d+)_g(\d+)_b(\d+)_exp(\d+)", basename)
    if match:
        return {
            "Size": int(match.group(1)),
            "Grid": int(match.group(2)),
            "Block": int(match.group(3)),
            "Exp": int(match.group(4))
        }
    return None

def read_nvprof_csv(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    start_line = 0
    for i, line in enumerate(lines):
        if line.startswith('"Type"'):
            start_line = i
            break
            
    # Lire le CSV
    df = pd.read_csv(filepath, skiprows=start_line)
    
    # Suppression de la ligne d'unités (si elle existe)
    # On regarde si la colonne "Time" contient "us" ou "%" sur la première ligne de données
    if len(df) > 0:
        first_val = str(df.iloc[0]['Time'])
        if 'us' in first_val or '%' in first_val or df.iloc[0]['Type'] not in ['GPU activities', 'API calls']:
            df = df.iloc[1:]

    return df

# --- 1. Chargement des données ---
all_data = []

csv_files = glob.glob(os.path.join(LOG_DIR, "*.csv"))
print(f"Trouvé {len(csv_files)} fichiers CSV. Traitement en cours...")

for f in csv_files:
    meta = parse_filename(f)
    if not meta:
        continue
        
    try:
        df = read_nvprof_csv(f)
        
        # --- CORRECTION CRITIQUE ICI ---
        # On s'assure que les colonnes Avg/Time sont bien numériques
        # 'coerce' va transformer les erreurs (texte) en NaN (vide)
        cols_to_fix = ['Avg', 'Time', 'Min', 'Max']
        for col in cols_to_fix:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        gpu_activities = df[df['Type'] == 'GPU activities'].copy()
        
        # Extraction
        kernel_row = gpu_activities[gpu_activities['Name'].str.contains("add_matrices_cuda", na=False)]
        kernel_time = kernel_row['Avg'].values[0] if not kernel_row.empty else 0
        
        htod_row = gpu_activities[gpu_activities['Name'].str.contains("HtoD", na=False)]
        htod_time = htod_row['Avg'].values[0] if not htod_row.empty else 0
        
        dtoh_row = gpu_activities[gpu_activities['Name'].str.contains("DtoH", na=False)]
        dtoh_time = dtoh_row['Avg'].values[0] if not dtoh_row.empty else 0
        
        entry = {
            **meta,
            "Kernel Time": float(kernel_time), # Force float
            "HtoD Time": float(htod_time),     # Force float
            "DtoH Time": float(dtoh_time),     # Force float
            "Total GPU Time": float(kernel_time + htod_time + dtoh_time)
        }
        all_data.append(entry)
        
    except Exception as e:
        print(f"Erreur ignorée sur {f}: {e}")

# Création du DataFrame global
df_results = pd.DataFrame(all_data)

if df_results.empty:
    print("Aucune donnée valide trouvée. Vérifiez vos CSV.")
    exit()

print("Agrégation des données...")

# --- 2. Agrégation (Moyenne des 3 expériences) ---
# CORRECTION ICI: numeric_only=True empêche de crasher si une colonne texte traîne
df_avg = df_results.groupby(['Size', 'Grid', 'Block']).mean(numeric_only=True).reset_index()

# --- 3. Génération des graphiques ---
unique_sizes = df_avg['Size'].unique()
unique_sizes.sort()

for size in unique_sizes:
    subset = df_avg[df_avg['Size'] == size].copy()
    
    subset['Config'] = "G" + subset['Grid'].astype(str) + "\nB" + subset['Block'].astype(str)
    subset.sort_values(by=['Block', 'Grid'], inplace=True)
    
    fig, ax = plt.subplots(figsize=(12, 6)) # Un peu plus large pour 540 fichiers
    
    p1 = ax.bar(subset['Config'], subset['HtoD Time'], label='Memcpy HtoD')
    p2 = ax.bar(subset['Config'], subset['Kernel Time'], bottom=subset['HtoD Time'], label='Kernel')
    
    # Le 'bottom' de la 3ème barre doit être la somme des deux premières
    bottom_p3 = subset['HtoD Time'] + subset['Kernel Time']
    p3 = ax.bar(subset['Config'], subset['DtoH Time'], bottom=bottom_p3, label='Memcpy DtoH')
    
    ax.set_ylabel('Temps (µs)')
    ax.set_xlabel('Configuration (Grid / Block)')
    ax.set_title(f'Performance GPU - Taille Vecteur : {size}')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Rotation des labels X si beaucoup de barres
    plt.xticks(rotation=45, ha='right')
    
    filename = f"chart_size_{size}.png"
    plt.tight_layout() # Évite que les labels soient coupés
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()
    print(f"Graphique généré : {filename}")

print("Terminé.")