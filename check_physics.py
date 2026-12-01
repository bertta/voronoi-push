"""Verificaciones de la física de simulate.py.

1. Fuerza de presión contra el gradiente numérico de U (diferencias finitas).
2. Conservación de energía: Verlet vs Euler con dt fijo (10 000 pasos).
3. Presión uniforme (red cuadrada en la caja): fuerzas nulas y reposo.
4. Balance de momento en la caja: fuerza total = -(fuerza sobre las paredes);
   la viscosidad no cambia el momento.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import simulate as sim


def make_params(**overrides):
    """Parámetros por defecto de simulate.py, con reemplazos puntuales."""
    params = vars(sim.parse_arguments([]))
    params.update(overrides)
    return SimpleNamespace(**params)


def pressure_forces(positions, params):
    """Solo la parte conservativa de la fuerza."""
    no_extras = make_params(**{**vars(params), "viscosity": 0.0,
                               "regularization": 0.0, "damping": 0.0})
    return sim.compute_accelerations(positions, np.zeros_like(positions), no_extras)[0]


def check_gradient(num_centers=20, step=1e-6, seed=0):
    """F = -dU/dx contra diferencias finitas centradas, para cada ecuación de estado."""
    print("1. Gradiente numérico de U")
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.05, 0.95, size=(num_centers, 2))
    for eos in ("gamma2", "isotermica", "adiabatica", "contractiva"):
        params = make_params(eos=eos)
        analytic = pressure_forces(positions, params)
        numeric = np.empty_like(positions)
        for index in np.ndindex(positions.shape):
            shifted = positions.copy()
            shifted[index] += step
            energy_plus = sim.compute_potential_energy(shifted, params)
            shifted[index] -= 2 * step
            energy_minus = sim.compute_potential_energy(shifted, params)
            numeric[index] = -(energy_plus - energy_minus) / (2 * step)
        error = np.linalg.norm(analytic - numeric) / np.linalg.norm(numeric)
        print(f"   {eos:11s} error relativo = {error:.2e}")
        assert error < 1e-4, f"gradiente incorrecto para {eos}"


def square_lattice(cells_per_side):
    """Centros de una red cuadrada: todas las celdas son cuadrados iguales."""
    grid = (np.arange(cells_per_side) + 0.5) / cells_per_side
    return np.array([[x, y] for x in grid for y in grid])


def energy_scenarios(seed=1):
    """Dos condiciones iniciales (posiciones, velocidades) para el test de energía.

    - red perturbada: oscilaciones chicas y suaves; ningún centro llega a las
      paredes ni se acerca a otro. Es el régimen donde se mide el orden del integrador.
    - aleatoria: dinámica violenta con eventos duros que dt = 1e-3 no resuelve:
      rebotes en las paredes (U tiene un quiebre, la fuerza normal no se anula
      en la pared) y encuentros cercanos entre centros (d_ij -> 0 hace divergir
      l/d). En esos eventos todo integrador pierde orden.
    """
    rng = np.random.default_rng(seed)
    lattice = square_lattice(7)
    perturbed = lattice + rng.uniform(-0.003, 0.003, size=lattice.shape)
    return {
        "red perturbada (suave)": (perturbed, np.zeros_like(perturbed)),
        "aleatoria (con eventos duros)": sim.initialize_centers(50, rng),
    }


def run_energy_history(integrator, positions, velocities, num_steps, dt, sample_every=10):
    """Energía total cada `sample_every` pasos con dt fijo y sin términos disipativos."""
    params = make_params(integrator=integrator, dt=dt)
    accelerations, _ = sim.compute_accelerations(positions, velocities, params)
    times, energies = [], []
    for step_index in range(num_steps + 1):
        if step_index % sample_every == 0:
            times.append(step_index * dt)
            energies.append(sim.compute_kinetic_energy(velocities)
                            + sim.compute_potential_energy(positions, params))
        if step_index < num_steps:
            positions, velocities, accelerations, _ = sim.simulation_step(
                positions, velocities, accelerations, dt, params
            )
    return np.array(times), np.array(energies)


def check_energy(num_steps, dt, plot_path):
    """Compara la deriva de energía de los tres integradores en ambos escenarios."""
    print(f"2. Conservación de energía ({num_steps} pasos, dt = {dt})")
    scenarios = energy_scenarios()
    fig, axes = plt.subplots(1, len(scenarios), figsize=(13, 5), sharey=True)
    for ax, (name, (positions, velocities)) in zip(axes, scenarios.items()):
        print(f"   {name}")
        drifts = {}
        for integrator in ("verlet", "euler", "euler-explicito"):
            times, energies = run_energy_history(integrator, positions, velocities, num_steps, dt)
            relative = (energies - energies[0]) / abs(energies[0])
            drifts[integrator] = np.max(np.abs(relative))
            print(f"     {integrator:15s} deriva relativa máxima = {drifts[integrator]:.2e}"
                  f"   final = {relative[-1]:+.2e}")
            ax.plot(times, np.abs(relative) + 1e-17, label=integrator)
        ax.set_title(name)
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1)
        ax.set_xlabel("t")
        ax.grid(alpha=0.3)
        # el criterio fuerte se exige en el régimen suave; con eventos duros solo se reporta
        if "suave" in name:
            assert drifts["verlet"] < 0.01 * drifts["euler"], name
            assert drifts["verlet"] < 0.01 * drifts["euler-explicito"], name
        else:
            assert drifts["verlet"] < drifts["euler-explicito"], name
    axes[0].set_ylabel("|E(t) - E(0)| / |E(0)|")
    axes[0].legend()
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=100)
    plt.close(fig)
    print(f"   gráfico guardado en {plot_path}")


def check_uniform_pressure(cells_per_side=7, num_steps=1000):
    """Red cuadrada: todas las celdas iguales -> fuerzas nulas -> reposo."""
    print("3. Presión uniforme (red cuadrada en la caja)")
    positions = square_lattice(cells_per_side)
    velocities = np.zeros_like(positions)
    params = make_params()
    accelerations, _ = sim.compute_accelerations(positions, velocities, params)
    max_force = np.abs(accelerations).max()
    initial_positions = positions.copy()
    for _ in range(num_steps):
        positions, velocities, accelerations, _ = sim.simulation_step(
            positions, velocities, accelerations, params.dt, params
        )
    max_speed = np.abs(velocities).max()
    max_displacement = np.abs(positions - initial_positions).max()
    print(f"   |F| máx = {max_force:.1e}   tras {num_steps} pasos: |v| máx = {max_speed:.1e}"
          f"   desplazamiento máx = {max_displacement:.1e}")
    assert max_force < 1e-10 and max_speed < 1e-8


def compute_wall_forces(positions, params):
    """Fuerza que las celdas ejercen sobre las paredes: sum P_i l n_afuera."""
    cell_polygons, _, _ = sim.compute_clipped_voronoi(positions)
    pressures = sim.compute_pressures(sim.compute_cell_areas(cell_polygons), params)
    total = np.zeros(2)
    tolerance = 1e-9
    for pressure, polygon in zip(pressures, cell_polygons):
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            for axis in (0, 1):
                for wall, outward in ((0.0, -1.0), (1.0, 1.0)):
                    if abs(start[axis] - wall) < tolerance and abs(end[axis] - wall) < tolerance:
                        normal = np.zeros(2)
                        normal[axis] = outward
                        total += pressure * np.linalg.norm(end - start) * normal
    return total


def check_momentum_balance(num_centers=40, seed=2):
    """En la caja el momento cambia solo por las paredes; la viscosidad no lo altera."""
    print("4. Balance de momento en la caja")
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, 1.0, size=(num_centers, 2))
    velocities = rng.normal(size=(num_centers, 2))
    params = make_params()
    total_force = pressure_forces(positions, params).sum(axis=0)
    wall_reaction = -compute_wall_forces(positions, params)
    balance_error = np.linalg.norm(total_force - wall_reaction) / np.linalg.norm(wall_reaction)
    print(f"   sum F = {total_force}   reacción de las paredes = {wall_reaction}"
          f"   error relativo = {balance_error:.1e}")
    _, edge_pairs, edge_vertices = sim.compute_clipped_voronoi(positions)
    edge_lengths, center_distances, _ = sim.compute_edge_geometry(positions, edge_pairs, edge_vertices)
    viscous_total = sim.compute_viscous_forces(
        velocities, edge_pairs, edge_lengths, center_distances, viscosity=1.0
    ).sum(axis=0)
    print(f"   sum F_viscosa = {viscous_total}")
    assert balance_error < 1e-8 and np.abs(viscous_total).max() < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=10_000, help="pasos del test de energía")
    parser.add_argument("--dt", type=float, default=1e-3, help="dt del test de energía")
    parser.add_argument("--plot", type=Path, default=Path("output/energy_comparison.png"))
    args = parser.parse_args()
    check_gradient()
    check_energy(args.steps, args.dt, args.plot)
    check_uniform_pressure()
    check_momentum_balance()
    print("todas las verificaciones pasaron")


if __name__ == "__main__":
    main()
