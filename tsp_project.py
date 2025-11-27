
import os
import math
import itertools
import time
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


os.makedirs("visualizaciones", exist_ok=True)
os.makedirs("outputs/animations", exist_ok=True)

# 1) DATOS: ciudades (nombre, lat, lon)

cities = [
    ("Santiago", -33.4489, -70.6693),
    ("Valparaíso", -33.0458, -71.6197),
    ("Concepción", -36.8201, -73.0444),
    ("La Serena", -29.9020, -71.2519),
    ("Temuco", -38.7359, -72.5904),
    ("Antofagasta", -23.6500, -70.4000),
]

city_names = [c[0] for c in cities]
n = len(cities)


# 2) Distancia: Haversine (distancia en km, correcta para lat/lon)

def haversine_by_index(i, j):
    lat1, lon1 = cities[i][1], cities[i][2]
    lat2, lon2 = cities[j][1], cities[j][2]
    R = 6371.0  # km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    lat1r = math.radians(lat1)
    lat2r = math.radians(lat2)
    a = math.sin(dlat/2)**2 + math.cos(lat1r)*math.cos(lat2r)*math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    return R * c

def build_distance_matrix():
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                D[i, j] = 0.0
            else:
                D[i, j] = haversine_by_index(i, j)
    return D

D = build_distance_matrix()

# guardar matriz D como CSV 
with open("outputs/distance_matrix.csv", "w", newline="") as f:
    writer = csv.writer(f)
    header = [""] + city_names
    writer.writerow(header)
    for i, row in enumerate(D):
        writer.writerow([city_names[i]] + [f"{x:.3f}" for x in row])


# 3) UTILIDADES: función para calcular longitud de ruta por índices

def route_length_by_indices(route_indices, Dmatrix):
    
    total = 0.0
    for k in range(len(route_indices) - 1):
        total += Dmatrix[route_indices[k], route_indices[k+1]]
    return total


# 4) BÚSQUEDA EXHAUSTIVA (brute force) 

def brute_force_tsp(Dmatrix, origin_index=0, make_progress_frames=True):
    nodes = list(range(n))
    others = [i for i in nodes if i != origin_index]

    best_len = float("inf")
    best_route = None
    evaluated = 0

    # Para animación/visualización: guardamos una lista de "mejores hasta ahora"
    best_progress = [] 

    # iterar permutaciones de las otras n-1 ciudades
    for perm in itertools.permutations(others):
        route = [origin_index] + list(perm) + [origin_index]
        length = route_length_by_indices(route, Dmatrix)
        evaluated += 1

        if length < best_len:
            best_len = length
            best_route = list(route)
            best_progress.append((list(best_route), best_len, evaluated))

    
    if make_progress_frames:
        # para cada mejora guardada, dibujamos la ruta "mejor hasta ahora"
        for idx, (route_idx, best_l, evals) in enumerate(best_progress):
            fig, ax = plt.subplots(figsize=(6,6))
            xs = [cities[i][2] for i in route_idx]
            ys = [cities[i][1] for i in route_idx]
            ax.plot(xs, ys, marker="o", linewidth=2)
            for i, ci in enumerate(route_idx[:-1]):
                ax.text(cities[ci][2], cities[ci][1], f"{city_names[ci]} ({ci})")
            ax.set_title(f"Brute-force: mejor hasta ahora #{idx+1}\nL={best_l:.2f} km  evaluadas={evals}")
            ax.set_xlabel("Longitud")
            ax.set_ylabel("Latitud")
            plt.tight_layout()
            fname = f"visualizaciones/bruteforce_best_{idx+1}.png"
            plt.savefig(fname)
            plt.close()

    return best_route, best_len, evaluated, best_progress


# 5) HEURÍSTICA: Vecino Más Cercano (probar todos los inicios y quedarse con la mejor)
# ---------------------------------------------------------
def nearest_neighbor_all_starts(Dmatrix, make_progress_frames=True):
    best_len_overall = float("inf")
    best_route_overall = None
    best_progress_overall = None
    timings = []
    per_start_results = []

    for start in range(n):
        t0 = time.perf_counter()
        unvisited = set(range(n))
        unvisited.remove(start)
        route = [start]
        current = start
        progress = []  # guardamos parcialidades (listas de indices)

        while unvisited:
            # elegir el no visitado más cercano
            next_idx = min(unvisited, key=lambda j: Dmatrix[current,j])
            route.append(next_idx)
            unvisited.remove(next_idx)
            progress.append(list(route))  
            current = next_idx

        # volver al origen
        route.append(start)
        total_len = route_length_by_indices(route, Dmatrix)
        t1 = time.perf_counter()

        per_start_results.append((start, route, total_len, progress, t1 - t0))
        timings.append(t1 - t0)

        if total_len < best_len_overall:
            best_len_overall = total_len
            best_route_overall = list(route)
            best_progress_overall = (start, progress)

    # generar imágenes/gif para la mejor ejecución de NN (la que produjo mejor ruta)
    if make_progress_frames and best_progress_overall is not None:
        start_used, progress_list = best_progress_overall
        frames = []
        for step_idx, partial in enumerate(progress_list):
            fig, ax = plt.subplots(figsize=(6,6))
            xs = [cities[i][2] for i in partial] + [cities[partial[0]][2]]
            ys = [cities[i][1] for i in partial] + [cities[partial[0]][1]]
            ax.plot(xs, ys, marker="o", linewidth=2)
            for i, ci in enumerate(partial):
                ax.text(cities[ci][2], cities[ci][1], f"{city_names[ci]} ({i+1})")
            ax.set_title(f"NN (inicio {city_names[start_used]}): paso {step_idx+1} de {len(progress_list)}")
            ax.set_xlabel("Longitud")
            ax.set_ylabel("Latitud")
            plt.tight_layout()
            fname = f"visualizaciones/nn_step_{step_idx+1}.png"
            plt.savefig(fname)
            plt.close()

    return best_route_overall, best_len_overall, per_start_results


# 6) Ejecutar ambos métodos y medir tiempos

def run_all():
    # imprimir
    print("Matriz de distancias (km):")
    for i in range(n):
        row = "  ".join([f"{D[i,j]:7.2f}" for j in range(n)])
        print(f"{city_names[i]:12s} {row}")

    # Brute force
    print("\nEjecutando búsqueda exhaustiva (fijando origen en índice 0)...")
    t0 = time.perf_counter()
    bf_route, bf_len, bf_evaluated, bf_progress = brute_force_tsp(D, origin_index=0, make_progress_frames=True)
    t1 = time.perf_counter()
    t_bf = t1 - t0
    print(f"Brute-force final: ruta indices {bf_route}, longitud = {bf_len:.2f} km, evaluadas = {bf_evaluated}, tiempo = {t_bf:.3f}s")

    # NN (todos los inicios)
    print("\nEjecutando Vecino Más Cercano (probando todos los inicios)...")
    t0 = time.perf_counter()
    nn_route, nn_len, per_start = nearest_neighbor_all_starts(D, make_progress_frames=True)
    t1 = time.perf_counter()
    t_nn_total = t1 - t0
    print(f"NN (mejor inicio): ruta indices {nn_route}, longitud = {nn_len:.2f} km, tiempo total pruebas = {t_nn_total:.3f}s")

    # calcular gap
    gap = (nn_len - bf_len) / bf_len * 100.0

    # guardar resultados en texto
    with open("outputs/results.txt", "w") as f:
        f.write("Resultados TSP - Proyecto\n\n")
        f.write("Ciudades (índice : nombre):\n")
        for i, name in enumerate(city_names):
            f.write(f"{i} : {name}  ({cities[i][1]:.4f}, {cities[i][2]:.4f})\n")
        f.write("\nMatriz de distancias (km):\n")
        for i in range(n):
            f.write(",".join([f"{D[i,j]:.3f}" for j in range(n)]) + "\n")
        f.write("\nBrute-force (fijado origen 0):\n")
        f.write(f"Ruta indices: {bf_route}\n")
        f.write(f"Longitud L*: {bf_len:.3f} km\n")
        f.write(f"Evaluadas: {bf_evaluated}\n")
        f.write(f"Tiempo: {t_bf:.3f} s\n")
        f.write("\nNearest Neighbor (mejor de todos los inicios):\n")
        f.write(f"Ruta indices: {nn_route}\n")
        f.write(f"Longitud L_NN: {nn_len:.3f} km\n")
        f.write(f"Tiempo total (todas pruebas): {t_nn_total:.3f} s\n")
        f.write(f"\nGap (%) = {gap:.2f}\n")

    print("\nGuardados outputs en carpeta 'outputs/'.")

   
    try:
        import imageio
        # Bruteforce frames: buscar archivos bruteforce_best_*.png
        bf_frames = sorted([f for f in os.listdir("visualizaciones") if f.startswith("bruteforce_best_")])
        images = []
        for fname in bf_frames:
            images.append(imageio.v2.imread(os.path.join("visualizaciones", fname)))
        if len(images) > 0:
            imageio.mimsave("outputs/animations/bruteforce_progress.gif", images, duration=0.8)
            print("Generado outputs/animations/bruteforce_progress.gif")
    except Exception as e:
        print("No se pudo generar GIF de brute-force (falta imageio o problema):", e)

    try:
        # NN frames
        nn_frames = sorted([f for f in os.listdir("visualizaciones") if f.startswith("nn_step_")])
        images = []
        for fname in nn_frames:
            images.append(imageio.v2.imread(os.path.join("visualizaciones", fname)))
        if len(images) > 0:
            imageio.mimsave("outputs/animations/nn_construction.gif", images, duration=0.8)
            print("Generado outputs/animations/nn_construction.gif")
    except Exception as e:
        print("No se pudo generar GIF de NN (falta imageio o problema):", e)

    # imprimir
    print("\n--- RESUMEN ---")
    print(f"Óptimo (búsqueda exhaustiva) L* = {bf_len:.3f} km, ruta indices = {bf_route}")
    print(f"Heurística (NN mejor inicio) L_NN = {nn_len:.3f} km, ruta indices = {nn_route}")
    print(f"Gap (%) = {gap:.2f}%")
    print("Archivos guardados en outputs/")


if __name__ == "__main__":
    run_all()
