# TP CUDA CUDA

Run de `gpu_info.cu` :

```
jetson@nano:~/tp$ ./bin/gpu_info 
Number of CUDA devices: 1

Device 0:
 Device name: NVIDIA Tegra X1
 Compute capability: 5.3
 Total global memory: 3.87 GB
 Number of multiprocessor: 1
 Maximum threads per block: 1024
 Maximum threads per multiprocessor: 2048
```

Code de `sequence.c` qui initialise des tableaux aléatoires :

```c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>

/**
 * Utility to calculate elapsed time in seconds
 */
double get_elapsed_time(struct timeval start, struct timeval end) {
    return (double)(end.tv_sec - start.tv_sec) + 
           (double)(end.tv_usec - start.tv_usec) / 1000000.0;
}

/**
 * Initializes an array with random integers
 */
void initialize_array(int *arr, int size) {
    for (int i = 0; i < size; i++) {
        arr[i] = rand() % 100 ;
    }
}

/**
 * Performs sequential addition
 */
void add_arrays(int *a, int *b, int *result, int size) {
    for (int i = 0; i < size; i++) {
        result[i] = a[i] + b[i];
    }
}

int main(int argc, char *argv[]) {
    if (argc < 2) {
        printf("Usage: %s <array_size>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    if (n <= 0) {
        printf("Invalid array size.\n");
        return 1;
    }

    struct timeval start, end;
    srand(time(NULL));

    // Allocation
    int *array_a = (int *)malloc(n * sizeof(int));
    int *array_b = (int *)malloc(n * sizeof(int));
    int *array_res = (int *)malloc(n * sizeof(int));

    if (!array_a || !array_b || !array_res) {
        printf("Allocation failed.\n");
        return 1;
    }

    // --- Measure Initialization ---
    gettimeofday(&start, NULL);
    initialize_array(array_a, n);
    initialize_array(array_b, n);
    gettimeofday(&end, NULL);
    printf("Initialization time: %f seconds\n", get_elapsed_time(start, end));

    // --- Measure Addition ---
    gettimeofday(&start, NULL);
    add_arrays(array_a, array_b, array_res, n);
    gettimeofday(&end, NULL);
    printf("Addition time:       %f seconds\n", get_elapsed_time(start, end));

    // Cleanup
    free(array_a);
    free(array_b);
    free(array_res);

    return 0;
}

Le binaire du dessus est benchmarké avec :

```sh
#!/bin/bash

# Compilation
gcc sequence.c -o sequence

# Préparation du CSV
echo "Size,Initialization,Addition" > results.csv

echo "Starting benchmarks..."

# On teste de 2^10 (1024) à 2^20 (1 048 576) pour avoir des données significatives
for i in {10..25}
do
    SIZE=$((2**i))
    echo -n "Testing N = $SIZE... "
    
    # Exécution 5 fois et capture des résultats
    RAW_DATA=$(for run in {1..5}; do ./sequence $SIZE; done)
    # Extraction des chiffres (on cherche le mot clé et on prend le 3ème élément après séparation par ':')
    # On utilise ':' comme séparateur pour éviter les problèmes d'espaces variables
    AVG_INIT=$(echo "$RAW_DATA" | grep "Initialization" | awk -F: '{sum+=$2} END {print sum/5}' | awk '{print $1}')
    AVG_ADD=$(echo "$RAW_DATA" | grep "Addition" | awk -F: '{sum+=$2} END {print sum/5}' | awk '{print $1}')

    echo "Done."
    
    # Sauvegarde dans le CSV
    echo "$SIZE,$AVG_INIT,$AVG_ADD" >> results.csv
done

echo "Finished! Data saved in results.csv"

```

Résultats du benchmark :

```csv
Size,Initialization,Addition
1024,0.00017,1.18e-05
2048,0.0003564,2.68e-05
4096,0.000711,6.02e-05
8192,0.0014196,0.000122
16384,0.0028914,0.0002456
32768,0.005603,0.0005042
65536,0.0111754,0.001017
131072,0.0224312,0.0020304
262144,0.044185,0.0039114
524288,0.0897412,0.0077572
1048576,0.175682,0.014212
2097152,0.347402,0.0271492
4194304,0.70546,0.0527514
8388608,1.40817,0.103863
16777216,2.79872,0.207263
33554432,5.57888,0.411213
```

Voir image jointe.

Code de la somme parallélisée :

```c
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <sys/time.h>

// --- KERNEL CUDA (Exécuté sur le GPU) ---
// Remplace la fonction add_arrays classique
__global__ void add_arrays_cuda(int *a, int *b, int *result, int n) {
    // Calcul de l'index global unique pour chaque thread
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Protection : on ne dépasse pas la taille du tableau
    if (i < n) {
        result[i] = a[i] + b[i];
    }
}

// --- FONCTIONS HOST (Exécutées sur le CPU) ---

void initialize_array(int *arr, int size) {
    for (int i = 0; i < size; i++) {
        arr[i] = rand() % 100;
    }
}

// Fonction utilitaire pour mesurer le temps (optionnel mais utile)
double get_elapsed_time(struct timeval start, struct timeval end) {
    return (double)(end.tv_sec - start.tv_sec) + 
           (double)(end.tv_usec - start.tv_usec) / 1000000.0;
}

int main(int argc, char *argv[]) {
    // 1. Lecture des arguments : Taille, Grille (Blocks), Blocs (Threads)
    if (argc < 4) {
        printf("Usage: %s <array_size> <grid_dim> <block_dim>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int grid_dim = atoi(argv[2]);   // Nombre de blocs
    int block_dim = atoi(argv[3]);  // Threads par bloc

    printf("Configuration : N=%d, Grid=%d, Block=%d\n", n, grid_dim, block_dim);

    size_t size_bytes = n * sizeof(int);

    // 2. Allocation mémoire HOST (CPU)
    int *h_a = (int *)malloc(size_bytes);
    int *h_b = (int *)malloc(size_bytes);
    int *h_c = (int *)malloc(size_bytes);

    // 3. Initialisation des tableaux (sur CPU)
    srand(time(NULL));
    initialize_array(h_a, n);
    initialize_array(h_b, n);

    // 4. Allocation mémoire DEVICE (GPU)
    int *d_a, *d_b, *d_c;
    cudaMalloc((void **)&d_a, size_bytes);
    cudaMalloc((void **)&d_b, size_bytes);
    cudaMalloc((void **)&d_c, size_bytes);

    // 5. Copie Host -> Device
    struct timeval start, end;
       
    cudaMemcpy(d_a, h_a, size_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size_bytes, cudaMemcpyHostToDevice);

    gettimeofday(&start, NULL); // on chronomètre juste le calcul
    // 6. Lancement du Kernel CUDA
    // La syntaxe <<< grid, block >>> lance le calcul parallèle
    add_arrays_cuda<<<grid_dim, block_dim>>>(d_a, d_b, d_c, n);

    // Synchronisation (attendre que le GPU finisse)
    cudaDeviceSynchronize();

    // 7. Copie Résultat Device -> Host
    cudaMemcpy(h_c, d_c, size_bytes, cudaMemcpyDeviceToHost);
    
    gettimeofday(&end, NULL);
    printf("Temps GPU (Calcul) : %f secondes\n", get_elapsed_time(start, end));

    // Vérification rapide sur le premier élément
    printf("Verification : %d + %d = %d\n", h_a[0], h_b[0], h_c[0]);

    // 8. Libération de la mémoire
    free(h_a); free(h_b); free(h_c);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);

    return 0;
}
```

Pour profiler le cuda somme  nous utilisons le script suivant :

```sh
#!/bin/bash

# Configuration des limites de la Jetson Nano
MAX_THREADS=1024
MAX_BLOCKS=65535 # Limite théorique, on testera des valeurs raisonnables

# Paramètres du benchmark
INPUT_SIZES="128 256 512 1024 2048 4096"
GRID_SIZES="1 2 4 8 16"
BLOCK_SIZES="32 64 128 256 512 1024"
EXP_NUMS="1 2 3"

# Création d'un dossier pour les logs
mkdir -p nvprof_logs

echo "Démarrage du profilage avec nvprof..."

for expNum in $EXP_NUMS
do
    for inputSize in $INPUT_SIZES
    do
        for gridSize in $GRID_SIZES
        do
            for blkSize in $BLOCK_SIZES
            do
                # On s'assure que gridSize * blkSize est cohérent avec inputSize
                # (Optionnel : vous pouvez retirer cette condition pour tester l'impact
                # d'une grille mal dimensionnée sur la performance)
                
                LOG_FILE="nvprof_logs/add_${inputSize}_g${gridSize}_b${blkSize}_exp${expNum}.csv"
                
                echo "Running: N=$inputSize, G=$gridSize, B=$blkSize (Exp $expNum)"
                
                # Exécution de nvprof
                # --csv : format exportable
                # --log-file : destination du log
                sudo /usr/local/cuda/bin/nvprof --csv --log-file "$LOG_FILE" \
                    ./parallel_sum "$inputSize" "$gridSize" "$blkSize"
            done
        done
    done
done

echo "Profilage terminé. Les fichiers sont dans le dossier 'nvprof_logs'."
```

Cela nous donne beaucoup beaucoup de csv à analsyer, c'est difficile à faire. Pour cela nous avons utilisé le script python suivant :

```py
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
    # Extrait les paramètres du nom de fichier: add_2048_g1_b32_exp3.csv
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
    # nvprof ajoute des lignes de métadonnées au début (==...)
    # On cherche la ligne qui commence par "Type"
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    start_line = 0
    for i, line in enumerate(lines):
        if line.startswith('"Type"'):
            start_line = i
            break
            
    # Lire le CSV à partir de la bonne ligne
    df = pd.read_csv(filepath, skiprows=start_line)
    
    # La ligne juste après les headers contient souvent les unités (%, us, etc.), on la supprime
    # On vérifie si la première ligne est bizarre (NaN sur le nom ou contient '%')
    if df.iloc[0]['Type'] != 'GPU activities' and df.iloc[0]['Type'] != 'API calls':
         df = df.iloc[1:]

    return df

# --- 1. Chargement des données ---
all_data = []

csv_files = glob.glob(os.path.join(LOG_DIR, "*.csv"))
print(f"Trouvé {len(csv_files)} fichiers CSV.")

for f in csv_files:
    meta = parse_filename(f)
    if not meta:
        continue
        
    try:
        df = read_nvprof_csv(f)
        
        # On s'intéresse aux activités GPU (Kernel et Memcpy)
        # On ignore les "API calls" (cudaMalloc, etc.) pour le graphique de performance pure
        gpu_activities = df[df['Type'] == 'GPU activities'].copy()
        kernel_row = gpu_activities[gpu_activities['Name'].str.contains("add_arrays", na=False)]
        kernel_time = kernel_row['Avg'].values[0] if not kernel_row.empty else 0
        
        # Memcpy Host to Device
        htod_row = gpu_activities[gpu_activities['Name'].str.contains("HtoD", na=False)]
        htod_time = htod_row['Avg'].values[0] if not htod_row.empty else 0
        
        # Memcpy Device to Host
        dtoh_row = gpu_activities[gpu_activities['Name'].str.contains("DtoH", na=False)]
        dtoh_time = dtoh_row['Avg'].values[0] if not dtoh_row.empty else 0
        
        entry = {
            **meta,
            "Kernel Time": kernel_time,
            "HtoD Time": htod_time,
            "DtoH Time": dtoh_time,
            "Total GPU Time": kernel_time + htod_time + dtoh_time
        }
        all_data.append(entry)
        
    except Exception as e:
        print(f"Erreur sur {f}: {e}")

# Création du DataFrame global
df_results = pd.DataFrame(all_data)

# --- 2. Agrégation (Moyenne des 3 expériences) ---
# On groupe par Size, Grid, Block et on fait la moyenne des temps
df_avg = df_results.groupby(['Size', 'Grid', 'Block']).mean().reset_index()

# --- 3. Génération des graphiques ---
unique_sizes = df_avg['Size'].unique()
unique_sizes.sort()

for size in unique_sizes:
    subset = df_avg[df_avg['Size'] == size].copy()
    
    # Création d'une étiquette lisible pour l'axe X (ex: "G1 / B32")
    subset['Config'] = "G" + subset['Grid'].astype(str) + "\nB" + subset['Block'].astype(str)
    
    # Tri par configuration 
    subset.sort_values(by=['Block', 'Grid'], inplace=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Graphique en barres empilées (Stacked Bar Chart)
    # Ordre : HtoD (bas), Kernel (milieu), DtoH (haut)
    p1 = ax.bar(subset['Config'], subset['HtoD Time'], label='Memcpy HtoD')
    p2 = ax.bar(subset['Config'], subset['Kernel Time'], bottom=subset['HtoD Time'], label='Kernel (Calcul)')
    p3 = ax.bar(subset['Config'], subset['DtoH Time'], bottom=subset['HtoD Time'] + subset['Kernel Time'], label='Memcpy DtoH')
    
    ax.set_ylabel('Temps (µs)')
    ax.set_xlabel('Configuration (Grid / Block)')
    ax.set_title(f'Performance GPU - Taille Vecteur : {size}')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    filename = f"chart_size_{size}.png"
    plt.savefig(os.path.join(OUTPUT_DIR, filename))
    plt.close()
    print(f"Graphique généré : {filename}")

print("Terminé. Vérifiez le dossier 'charts'.")
```

# Somme de matrices 

On utilise le code suivant pour la somme de matrices :

```c
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>

/**
 * Utility to calculate elapsed time in seconds
 */
double get_elapsed_time(struct timeval start, struct timeval end) {
    return (double)(end.tv_sec - start.tv_sec) + 
           (double)(end.tv_usec - start.tv_usec) / 1000000.0;
}

/**
 * Initializes a flattened matrix (N x N) with random integers
 */
void initialize_matrix(int *arr, int rows, int cols) {
    long total_size = (long)rows * cols;
    for (long i = 0; i < total_size; i++) {
        arr[i] = rand() % 100;
    }
}

/**
 * Performs sequential matrix addition
 * Note: Since memory is contiguous, we can iterate from 0 to N*N
 */
void add_matrices(int *a, int *b, int *result, int rows, int cols) {
    long total_size = (long)rows * cols;
    for (long i = 0; i < total_size; i++) {
        result[i] = a[i] + b[i];
    }
}

int main(int argc, char *argv[]) {
    // L'argument est maintenant la dimension N de la matrice (N x N)
    if (argc < 2) {
        printf("Usage: %s <matrix_dimension>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]); // N représente les lignes ET les colonnes
    if (n <= 0) {
        printf("Invalid matrix dimension.\n");
        return 1;
    }

    // Calcul de la taille totale pour l'allocation
    long total_elements = (long)n * n; 
    size_t bytes = total_elements * sizeof(int);

    struct timeval start, end;
    srand(time(NULL));

    printf("Benchmarking Matrix Addition for size %dx%d (%ld elements)\n", n, n, total_elements);

    // Allocation (Flattened 1D array representing 2D Matrix)
    int *matrix_a = (int *)malloc(bytes);
    int *matrix_b = (int *)malloc(bytes);
    int *matrix_res = (int *)malloc(bytes);

    if (!matrix_a || !matrix_b || !matrix_res) {
        printf("Allocation failed. Try a smaller size.\n");
        return 1;
    }

    // --- Measure Initialization ---
    gettimeofday(&start, NULL);
    initialize_matrix(matrix_a, n, n);
    initialize_matrix(matrix_b, n, n);
    gettimeofday(&end, NULL);
    // Le format d'affichage reste identique pour ne pas casser vos scripts de parsing
    printf("Initialization time: %f seconds\n", get_elapsed_time(start, end));

    // --- Measure Addition ---
    gettimeofday(&start, NULL);
    add_matrices(matrix_a, matrix_b, matrix_res, n, n);
    gettimeofday(&end, NULL);
    // Le format d'affichage reste identique
    printf("Addition time:       %f seconds\n", get_elapsed_time(start, end));

    // Cleanup
    free(matrix_a);
    free(matrix_b);
    free(matrix_res);

    return 0;
}
```

On a ensuite écrit la version `cuda` de la somme de matrices :

```cu
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <sys/time.h>

/**
 * Kernel CUDA : Addition de matrices (Flattened 1D)
 * Utilise une "Grid-Stride Loop" pour gérer n'importe quelle taille de matrice
 * indépendamment du nombre de blocs/threads lancés.
 */
__global__ void add_matrices_cuda(int *a, int *b, int *res, long total_elements) {
    long index = blockIdx.x * blockDim.x + threadIdx.x;
    long stride = blockDim.x * gridDim.x;

    for (long i = index; i < total_elements; i += stride) {
        res[i] = a[i] + b[i];
    }
}

/**
 * Utility to calculate elapsed time in seconds
 */
double get_elapsed_time(struct timeval start, struct timeval end) {
    return (double)(end.tv_sec - start.tv_sec) + 
           (double)(end.tv_usec - start.tv_usec) / 1000000.0;
}

/**
 * Initializes array with random integers
 */
void initialize_matrix(int *arr, long total_elements) {
    for (long i = 0; i < total_elements; i++) {
        arr[i] = rand() % 100;
    }
}

int main(int argc, char *argv[]) {
    if (argc < 4) {
        printf("Usage: %s <matrix_dimension> <grid_size> <block_size>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]); // Dimension N (pour une matrice NxN)
    int grid_size = atoi(argv[2]);
    int block_size = atoi(argv[3]);

    if (n <= 0 || grid_size <= 0 || block_size <= 0) {
        printf("Invalid arguments.\n");
        return 1;
    }

    long total_elements = (long)n * n;
    size_t bytes = total_elements * sizeof(int);

    printf("CUDA Matrix Addition: %dx%d (%ld elements) | Grid: %d, Block: %d\n", 
           n, n, total_elements, grid_size, block_size);

    // --- Host Memory Allocation ---
    int *h_a = (int *)malloc(bytes);
    int *h_b = (int *)malloc(bytes);
    int *h_res = (int *)malloc(bytes);

    // Initialize host arrays
    srand(time(NULL));
    initialize_matrix(h_a, total_elements);
    initialize_matrix(h_b, total_elements);

    // --- Device Memory Allocation ---
    int *d_a, *d_b, *d_res;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_res, bytes);

    // --- START TIMING (Transfer + Compute + Transfer) ---
    // Note: Pour une mesure précise du GPU seul, on utilise nvprof/nsys,
    // mais ici on garde le gettimeofday pour voir le temps total "wall clock".
    struct timeval start, end;
    gettimeofday(&start, NULL);

    // 1. Copy Host to Device
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // 2. Launch Kernel
    add_matrices_cuda<<<grid_size, block_size>>>(d_a, d_b, d_res, total_elements);
    cudaDeviceSynchronize(); // Attendre la fin du calcul

    // 3. Copy Device to Host
    cudaMemcpy(h_res, d_res, bytes, cudaMemcpyDeviceToHost);

    gettimeofday(&end, NULL);
    printf("Total Execution Time (H2D + Kernel + D2H): %f seconds\n", get_elapsed_time(start, end));

    // --- Verification (Optional - check first element) ---
    printf("Check: %d + %d = %d\n", h_a[0], h_b[0], h_res[0]);

    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_res);
    free(h_a);
    free(h_b);
    free(h_res);

    return 0;
}
```

Les données sont affichées dans `charts_matrix_parallel`