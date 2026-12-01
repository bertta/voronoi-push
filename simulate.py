"""Simulación: centros de Voronoi que se empujan por diferencia de presión.

Modelo de partículas fluidas de Voronoi (tipo Serrano–Español) con masa unitaria.
Cada centro tiene una celda de Voronoi recortada al cuadrado unitario y una
energía interna u(A) que depende del área de su celda. La presión es P = -du/dA
y la fuerza sobre cada centro es exactamente -dU/dx, con U = sum_i u(A_i).
Las paredes de la caja son rígidas: no generan fuerza de vecino.

Guarda las posiciones (y el diagnóstico de energía y momento) en cada instante
de guardado en un .npz con nombre automático (fecha y hora) dentro de --output-dir,
y registra los parámetros de la corrida en el registry.json de esa carpeta.
Las imágenes y el video se generan aparte con render.py.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import Voronoi

from registry import append_to_registry, make_run_name


# ----------------------------------------------------------------------------
# Geometría
# ----------------------------------------------------------------------------

def initialize_centers(num_centers, rng, distribution="uniform", sigma=0.25):
    """Posiciones al azar en (0,1)x(0,1) y velocidades nulas (reposo).

    - uniform:  distribución uniforme en el dominio
    - gaussian: gaussiana bivariada isótropa centrada en (0.5, 0.5) con desvío
      `sigma`, truncada al dominio (los puntos que caen afuera se vuelven a sortear)
    """
    if distribution == "uniform":
        positions = rng.uniform(0.0, 1.0, size=(num_centers, 2))
    else:
        positions = np.empty((0, 2))
        while len(positions) < num_centers:
            candidates = rng.normal(0.5, sigma, size=(num_centers, 2))
            inside = np.all((candidates > 0.0) & (candidates < 1.0), axis=1)
            positions = np.vstack([positions, candidates[inside]])
        positions = positions[:num_centers]
    velocities = np.zeros_like(positions)
    return positions, velocities


def compute_clipped_voronoi(positions):
    """Voronoi recortado al dominio usando centros espejados en las 4 paredes.

    Al reflejar los centros respecto de cada pared, las aristas entre un centro
    y su imagen caen exactamente sobre el borde: las celdas quedan recortadas.

    Devuelve:
      cell_polygons: lista con los vértices (ordenados) de cada celda
      edge_pairs:    (E, 2) índices (i, j) de centros vecinos interiores
      edge_vertices: (E, 2, 2) los dos extremos de cada arista interior
    """
    num_centers = len(positions)
    x, y = positions[:, 0], positions[:, 1]
    mirrored = [
        positions,
        np.column_stack([-x, y]),        # pared x = 0
        np.column_stack([2.0 - x, y]),   # pared x = 1
        np.column_stack([x, -y]),        # pared y = 0
        np.column_stack([x, 2.0 - y]),   # pared y = 1
    ]
    voronoi = Voronoi(np.vstack(mirrored))

    # Celdas de los centros originales (las primeras num_centers regiones)
    cell_polygons = []
    for center_index in range(num_centers):
        region = voronoi.regions[voronoi.point_region[center_index]]
        polygon = voronoi.vertices[region]
        # ordenar por ángulo alrededor del centro para que el polígono sea simple
        offsets = polygon - positions[center_index]
        order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
        cell_polygons.append(polygon[order])

    # Aristas interiores: ambos lados son centros originales.
    # Las aristas contra un espejo son paredes rígidas -> sin fuerza de vecino, se descartan.
    ridge_points = np.asarray(voronoi.ridge_points)
    ridge_vertices = np.asarray(voronoi.ridge_vertices)
    interior = np.all(ridge_points < num_centers, axis=1)
    edge_pairs = ridge_points[interior]
    edge_vertices = voronoi.vertices[ridge_vertices[interior]]
    return cell_polygons, edge_pairs, edge_vertices


def compute_cell_areas(cell_polygons):
    """Área de cada celda con la fórmula del cordón (shoelace)."""
    areas = np.empty(len(cell_polygons))
    for index, polygon in enumerate(cell_polygons):
        x, y = polygon[:, 0], polygon[:, 1]
        areas[index] = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return areas


def compute_cell_centroids(cell_polygons):
    """Centroide de cada celda (polígonos ordenados en sentido antihorario)."""
    centroids = np.empty((len(cell_polygons), 2))
    for index, polygon in enumerate(cell_polygons):
        x, y = polygon[:, 0], polygon[:, 1]
        x_next, y_next = np.roll(x, -1), np.roll(y, -1)
        cross = x * y_next - x_next * y
        signed_area = 0.5 * cross.sum()
        centroids[index] = [
            np.dot(x + x_next, cross) / (6.0 * signed_area),
            np.dot(y + y_next, cross) / (6.0 * signed_area),
        ]
    return centroids


def compute_edge_lengths(edge_vertices):
    """Longitud de cada arista: distancia entre sus dos extremos."""
    return np.linalg.norm(edge_vertices[:, 1] - edge_vertices[:, 0], axis=1)


def compute_edge_geometry(positions, edge_pairs, edge_vertices):
    """Geometría de cada par de vecinos (i, j):

      l_ij: longitud de la arista compartida
      d_ij: distancia entre centros |x_j - x_i|
      c_ij: punto medio de la arista (no el punto medio entre centros)
    """
    i, j = edge_pairs[:, 0], edge_pairs[:, 1]
    edge_lengths = compute_edge_lengths(edge_vertices)
    center_distances = np.linalg.norm(positions[j] - positions[i], axis=1)
    edge_midpoints = edge_vertices.mean(axis=1)
    return edge_lengths, center_distances, edge_midpoints


# ----------------------------------------------------------------------------
# Ecuación de estado (u, P = -du/dA y velocidad del sonido)
# ----------------------------------------------------------------------------

def compute_internal_energy(cell_areas, params):
    """Energía interna u(A) de cada celda según la ecuación de estado."""
    if params.eos == "gamma2":
        return params.K / cell_areas
    if params.eos == "isotermica":
        return -params.K * np.log(cell_areas)
    if params.eos == "contractiva":
        # u = K (A^2 / (2 A0) - A0 ln A)
        return params.K * (cell_areas**2 / (2.0 * params.A0) - params.A0 * np.log(cell_areas))
    # adiabática: u = K A^(1-g) / (g-1)
    return params.K * cell_areas ** (1.0 - params.gamma) / (params.gamma - 1.0)


def compute_pressures(cell_areas, params):
    """Presión P = -du/dA (celda chica = presión alta).

    En --eos contractiva P = K f(A/A0 - 1) con f(y) = -y (y + 2) / (y + 1), que es
    P = K (A0/A - A/A0): positiva para A < A0, nula en A0 y negativa (contractiva)
    para A > A0. Solo diverge en A -> 0; para celdas grandes crece linealmente en -A.
    """
    if params.eos == "gamma2":
        return params.K / cell_areas**2
    if params.eos == "isotermica":
        return params.K / cell_areas
    if params.eos == "contractiva":
        return params.K * (params.A0 / cell_areas - cell_areas / params.A0)
    return params.K * cell_areas ** (-params.gamma)


def compute_sound_speed(cell_areas, params):
    """Velocidad del sonido local: c^2 = A^2 (-dP/dA) (masa unitaria)."""
    if params.eos == "gamma2":
        squared = 2.0 * params.K / cell_areas
    elif params.eos == "isotermica":
        squared = np.full_like(cell_areas, params.K)
    elif params.eos == "contractiva":
        # -dP/dA = K (A0 / A^2 + 1 / A0)
        squared = params.K * (params.A0 + cell_areas**2 / params.A0)
    else:
        squared = params.gamma * params.K * cell_areas ** (1.0 - params.gamma)
    return np.sqrt(squared)


# ----------------------------------------------------------------------------
# Fuerzas
# ----------------------------------------------------------------------------

def compute_pressure_forces(positions, edge_pairs, edge_lengths, center_distances,
                            edge_midpoints, pressures):
    """Fuerza conservativa F = -dU/dx sumada arista por arista.

    Cada arista (i, j) aporta a sus dos extremos:
      F_j += (l/d) (P_j - P_i) (c_ij - x_j)
      F_i += (l/d) (P_i - P_j) (c_ij - x_i)
    """
    i, j = edge_pairs[:, 0], edge_pairs[:, 1]
    weight = edge_lengths / center_distances
    pressure_jump = (pressures[j] - pressures[i])[:, None]
    forces = np.zeros_like(positions)
    np.add.at(forces, j, weight[:, None] * pressure_jump * (edge_midpoints - positions[j]))
    np.add.at(forces, i, -weight[:, None] * pressure_jump * (edge_midpoints - positions[i]))
    return forces


def compute_viscous_forces(velocities, edge_pairs, edge_lengths, center_distances, viscosity):
    """Viscosidad entre vecinos: eta (l/d) (v_i - v_j). Antisimétrica -> conserva momento."""
    i, j = edge_pairs[:, 0], edge_pairs[:, 1]
    pair_forces = (viscosity * edge_lengths / center_distances)[:, None] * (velocities[i] - velocities[j])
    forces = np.zeros_like(velocities)
    np.add.at(forces, j, pair_forces)
    np.add.at(forces, i, -pair_forces)
    return forces


def compute_regularization_forces(positions, cell_polygons, strength):
    """Fuerza débil que lleva cada centro hacia el centroide de su celda."""
    return strength * (compute_cell_centroids(cell_polygons) - positions)


def compute_central_forces(positions, time, params):
    """Forzante hacia el centro del dominio, igual en módulo para todas las partículas.

    |F(t)| = F (1 - cos(2 pi t / T)), con T = --forcing-period frames pasado a tiempo:
    arranca en 0, llega a 2F a medio período y vuelve a 0. La dirección es radial,
    del centro hacia (0.5, 0.5); un centro justo en (0.5, 0.5) no recibe fuerza.
    """
    period = params.forcing_period * compute_frame_interval(params)
    magnitude = params.forcing * (1.0 - np.cos(2.0 * np.pi * time / period))
    to_center = 0.5 - positions
    distances = np.linalg.norm(to_center, axis=1, keepdims=True)
    directions = np.divide(to_center, distances, out=np.zeros_like(to_center),
                           where=distances > 0.0)
    return magnitude * directions


def compute_accelerations(positions, velocities, params, time=0.0):
    """Aceleración total (masa unitaria) con un único cálculo de Voronoi.

    `time` solo se usa para el forzante, que depende del tiempo.
    Devuelve también las áreas, que se reutilizan para el dt adaptativo.
    """
    cell_polygons, edge_pairs, edge_vertices = compute_clipped_voronoi(positions)
    cell_areas = compute_cell_areas(cell_polygons)
    edge_lengths, center_distances, edge_midpoints = compute_edge_geometry(
        positions, edge_pairs, edge_vertices
    )
    pressures = compute_pressures(cell_areas, params)
    accelerations = compute_pressure_forces(
        positions, edge_pairs, edge_lengths, center_distances, edge_midpoints, pressures
    )
    # términos opcionales: cada uno se activa con un coeficiente distinto de cero
    if params.viscosity != 0.0:
        accelerations += compute_viscous_forces(
            velocities, edge_pairs, edge_lengths, center_distances, params.viscosity
        )
    if params.regularization != 0.0:
        accelerations += compute_regularization_forces(
            positions, cell_polygons, params.regularization
        )
    if params.damping != 0.0:
        accelerations -= params.damping * velocities
    if params.forcing != 0.0:
        accelerations += compute_central_forces(positions, time, params)
    return accelerations, cell_areas


# ----------------------------------------------------------------------------
# Integración temporal
# ----------------------------------------------------------------------------

def reflect_at_walls(positions, velocities):
    """Rebote elástico en las paredes: los centros no pueden salir del dominio."""
    below = positions < 0.0
    above = positions > 1.0
    positions = np.where(below, -positions, positions)
    positions = np.where(above, 2.0 - positions, positions)
    velocities = np.where(below | above, -velocities, velocities)
    return positions, velocities


def velocity_verlet_step(positions, velocities, accelerations, dt, params, time=0.0):
    """Velocity Verlet (leapfrog KDK): kick, drift, nuevo Voronoi, kick.

    `accelerations` son las del final del paso anterior, así el Voronoi se
    calcula una sola vez por paso. Los términos que dependen de la velocidad
    (viscosidad, damping) se evalúan con la velocidad de medio paso, y el
    forzante, en el tiempo final del paso `time + dt`.
    """
    velocities = velocities + 0.5 * dt * accelerations
    positions = positions + dt * velocities
    positions, velocities = reflect_at_walls(positions, velocities)
    accelerations, cell_areas = compute_accelerations(positions, velocities, params, time + dt)
    velocities = velocities + 0.5 * dt * accelerations
    return positions, velocities, accelerations, cell_areas


def euler_step(positions, velocities, dt, params, explicit=False, time=0.0):
    """Euler con la aceleración en la posición actual.

    Semi-implícito (por defecto): primero velocidad, luego posición con la velocidad nueva.
    Explícito: la posición avanza con la velocidad vieja (solo para comparar).
    """
    accelerations, cell_areas = compute_accelerations(positions, velocities, params, time)
    if explicit:
        positions = positions + dt * velocities
        velocities = velocities + dt * accelerations
    else:
        velocities = velocities + dt * accelerations
        positions = positions + dt * velocities
    positions, velocities = reflect_at_walls(positions, velocities)
    return positions, velocities, accelerations, cell_areas


def simulation_step(positions, velocities, accelerations, dt, params, time=0.0):
    """Un paso temporal completo con el integrador elegido, desde el tiempo `time`.

    Devuelve posiciones, velocidades, aceleraciones (para reutilizar en Verlet)
    y las áreas de las celdas (para el dt adaptativo).
    """
    if params.integrator == "verlet":
        return velocity_verlet_step(positions, velocities, accelerations, dt, params, time)
    return euler_step(positions, velocities, dt, params,
                      explicit=params.integrator == "euler-explicito", time=time)


def compute_frame_interval(params):
    """Tiempo simulado entre frames guardados: con dt fijo es un múltiplo entero de dt."""
    if params.adaptive_dt:
        return params.save_interval
    return max(1, round(params.save_interval / params.dt)) * params.dt


def compute_adaptive_dt(cell_areas, velocities, params):
    """Condición CFL: dt = CFL * min( sqrt(A) / (c + |v|) ), con --dt como tope."""
    signal_speed = compute_sound_speed(cell_areas, params) + np.linalg.norm(velocities, axis=1)
    return min(params.dt, params.cfl * np.min(np.sqrt(cell_areas) / signal_speed))


# ----------------------------------------------------------------------------
# Diagnóstico
# ----------------------------------------------------------------------------

def compute_kinetic_energy(velocities):
    """T = sum 1/2 |v|^2 (masa unitaria)."""
    return 0.5 * np.sum(velocities**2)


def compute_potential_energy(positions, params):
    """U = sum u(A_i)."""
    cell_areas = compute_cell_areas(compute_clipped_voronoi(positions)[0])
    return np.sum(compute_internal_energy(cell_areas, params))


def compute_total_momentum(velocities):
    """Momento lineal total (masa unitaria). En la caja no se conserva: las paredes empujan."""
    return velocities.sum(axis=0)


# ----------------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------------

def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-centers", type=int, default=50, help="cantidad de centros")
    parser.add_argument("--initial", choices=["uniform", "gaussian"], default="uniform",
                        help="distribución inicial de los centros (siempre en reposo)")
    parser.add_argument("--sigma", type=float, default=0.25,
                        help="desvío de la gaussiana inicial centrada en el dominio")
    parser.add_argument("--eos", choices=["gamma2", "isotermica", "adiabatica", "contractiva"],
                        default="isotermica",
                        help="ecuación de estado: P = K/A^2, P = K/A, P = K A^-gamma o "
                             "P = K (A0/A - A/A0)")
    parser.add_argument("--K", type=float, default=1.0,
                        help="constante de la ecuación de estado (masa unitaria)")
    parser.add_argument("--gamma", type=float, default=1.4,
                        help="exponente de la ecuación adiabática")
    parser.add_argument("--A0", type=float, default=0.04,
                        help="área de presión nula de --eos contractiva (la caja tiene área 1, "
                             "el área media es 1/N)")
    parser.add_argument("--integrator", choices=["verlet", "euler", "euler-explicito"],
                        default="verlet", help="método de integración temporal")
    parser.add_argument("--dt", type=float, default=1e-3,
                        help="paso temporal (máximo si se usa --adaptive-dt)")
    parser.add_argument("--adaptive-dt", action="store_true",
                        help="paso temporal adaptativo con condición CFL")
    parser.add_argument("--cfl", type=float, default=0.3, help="número de CFL del dt adaptativo")
    parser.add_argument("--viscosity", type=float, default=0.0,
                        help="viscosidad entre vecinos eta (0 = desactivada)")
    parser.add_argument("--regularization", type=float, default=0.0,
                        help="intensidad de la fuerza hacia el centroide (0 = desactivada)")
    parser.add_argument("--damping", type=float, default=0.0,
                        help="fricción viscosa global (0 = sin pérdida de energía)")
    parser.add_argument("--forcing", type=float, default=0.0,
                        help="amplitud F del forzante hacia el centro del dominio, "
                             "|F(t)| = F (1 - cos(2 pi t / T)) (0 = desactivado)")
    parser.add_argument("--forcing-period", type=float, default=250.0,
                        help="período T del forzante, en cantidad de frames guardados")
    parser.add_argument("--save-interval", type=float, default=0.02,
                        help="tiempo de simulación entre estados guardados")
    parser.add_argument("--total-time", type=float, default=10.0, help="tiempo total simulado")
    parser.add_argument("--seed", type=int, default=None, help="semilla aleatoria")
    parser.add_argument("--output-dir", type=Path, default=Path("output/simulations"),
                        help="carpeta donde guardar la simulación (nombre automático "
                             "sim_<fecha>.npz) y su registro registry.json")
    return parser.parse_args(argv)


def main():
    params = parse_arguments()
    rng = np.random.default_rng(params.seed)
    positions, velocities = initialize_centers(
        params.num_centers, rng, params.initial, params.sigma
    )
    accelerations, cell_areas = compute_accelerations(positions, velocities, params)

    # paso de simulación (dt) y paso de guardado (save_interval) son independientes
    steps_per_frame = max(1, round(params.save_interval / params.dt))
    frame_interval = compute_frame_interval(params)
    num_frames = int(round(params.total_time / frame_interval)) + 1

    saved_times = np.empty(num_frames)
    saved_positions = np.empty((num_frames, params.num_centers, 2))
    kinetic_energy = np.empty(num_frames)
    potential_energy = np.empty(num_frames)
    momentum = np.empty((num_frames, 2))
    time = 0.0
    total_steps = 0
    for frame_index in range(num_frames):
        saved_times[frame_index] = time
        saved_positions[frame_index] = positions
        kinetic_energy[frame_index] = compute_kinetic_energy(velocities)
        potential_energy[frame_index] = compute_potential_energy(positions, params)
        momentum[frame_index] = compute_total_momentum(velocities)
        print(f"\rframe {frame_index + 1}/{num_frames}  t = {time:.3f}", end="", flush=True)
        if frame_index == num_frames - 1:
            break  # el último estado ya está guardado, no hace falta simular más

        if params.adaptive_dt:
            # dt variable, recortado para caer justo en el próximo instante de guardado
            next_save_time = (frame_index + 1) * frame_interval
            while next_save_time - time > 1e-12:
                dt = min(compute_adaptive_dt(cell_areas, velocities, params),
                         next_save_time - time)
                positions, velocities, accelerations, cell_areas = simulation_step(
                    positions, velocities, accelerations, dt, params, time
                )
                time += dt
                total_steps += 1
        else:
            for _ in range(steps_per_frame):
                positions, velocities, accelerations, cell_areas = simulation_step(
                    positions, velocities, accelerations, params.dt, params, time
                )
                time += params.dt
                total_steps += 1
    print()

    total_energy = kinetic_energy + potential_energy
    energy_drift = np.max(np.abs(total_energy - total_energy[0])) / abs(total_energy[0])
    print(f"pasos: {total_steps}   deriva relativa máxima de la energía: {energy_drift:.2e}")

    # se guardan también los parámetros para que la corrida quede documentada
    params.output_dir.mkdir(parents=True, exist_ok=True)
    simulation_path = params.output_dir / (make_run_name("sim", params.output_dir) + ".npz")
    np.savez_compressed(
        simulation_path,
        times=saved_times,
        positions=saved_positions,
        kinetic_energy=kinetic_energy,
        potential_energy=potential_energy,
        total_energy=total_energy,
        momentum=momentum,
        initial=params.initial, sigma=params.sigma,
        eos=params.eos, K=params.K, gamma=params.gamma, A0=params.A0,
        integrator=params.integrator, dt=params.dt,
        adaptive_dt=params.adaptive_dt, cfl=params.cfl,
        viscosity=params.viscosity, regularization=params.regularization,
        damping=params.damping,
        forcing=params.forcing, forcing_period=params.forcing_period,
        seed=-1 if params.seed is None else params.seed,
    )
    run_params = {key: value for key, value in vars(params).items() if key != "output_dir"}
    append_to_registry(params.output_dir, simulation_path.name, {
        "params": run_params,
        "results": {"num_frames": num_frames, "total_steps": total_steps,
                    "energy_drift": float(energy_drift)},
    })
    print(f"simulación guardada en {simulation_path}")


if __name__ == "__main__":
    main()
