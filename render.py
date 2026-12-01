"""Render: genera imágenes y video a partir de una simulación guardada (.npz).

Permite volver a dibujar la misma simulación con otro colormap o --view
sin tener que simularla de nuevo. El video se guarda con nombre automático
(fecha y hora) dentro de --output-dir, y sus parámetros en el registry.json
de esa carpeta.
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # render sin ventana, solo a archivo
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial import cKDTree

from registry import append_to_registry, find_latest, make_run_name
from simulate import compute_clipped_voronoi, compute_cell_areas


def compute_relative_areas(positions):
    """Área de cada celda relativa al promedio (1/N): vale 1 para una celda de tamaño medio."""
    cell_polygons, _, _ = compute_clipped_voronoi(positions)
    return compute_cell_areas(cell_polygons) * len(positions)


def compute_color_range(all_positions, low_percentile=1.0, high_percentile=99.0):
    """Rango de color común a todo el video (percentiles del área relativa).

    Se usan percentiles en lugar de mínimo y máximo para que unas pocas celdas
    extremas no compriman el resto de la escala; esas celdas saturan el colormap.
    """
    relative_areas = np.concatenate([compute_relative_areas(p) for p in all_positions])
    return tuple(np.percentile(relative_areas, [low_percentile, high_percentile]))


def compute_soft_field(positions, relative_area, softness, resolution=400, num_neighbors=8):
    """Voronoi suave: cada píxel mezcla el área relativa de los centros cercanos.

    Pesos w_i = exp(-(d_i^2 - d_min^2) / tau^2) normalizados (softmax de -d^2).
    Sobre la arista entre i y j: d_j^2 - d_i^2 = 2 d_ij s, con s la distancia a la
    arista, así que la transición tiene ancho ~ tau^2 / d_ij: fina entre centros
    cercanos y ancha entre centros lejanos. Con tau -> 0 es el Voronoi.
    `softness` se mide en unidades de la separación típica 1/sqrt(N):
    tau = softness / sqrt(N), así el aspecto no depende de la cantidad de centros.
    Solo se consideran los `num_neighbors` centros más cercanos (el resto pesa ~0).
    El campo es suave: se calcula a 400x400 y imshow lo interpola a la imagen final.
    """
    pixel_centers = (np.arange(resolution) + 0.5) / resolution
    grid_x, grid_y = np.meshgrid(pixel_centers, pixel_centers[::-1])  # fila 0 = arriba
    pixels = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    distances, neighbors = cKDTree(positions).query(pixels, k=min(num_neighbors, len(positions)))
    tau = softness / np.sqrt(len(positions))
    weights = np.exp(-(distances**2 - distances[:, :1] ** 2) / tau**2)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * relative_area[neighbors]).sum(axis=1).reshape(resolution, resolution)


def compute_logistic_image(positions, relative_area, color_range, colormap, m, k,
                           background_color, resolution=400):
    """Sombreado logístico: cada celda tiene su color adentro y se funde con el fondo en el borde.

    Con d1 y d2 las distancias del píxel al centro más cercano y al segundo,
    r = d1 / d2 va de 0 en el centro a 1 sobre la arista. La logística
    L(t) = 1 / (1 + exp(k (t - m))) se normaliza como a = (L(r) - L(1)) / (L(0) - L(1)),
    que vale exactamente 1 en el centro y 0 en el borde, y el color es
    a * color_celda + (1 - a) * background_color.
    `m` es dónde se centra la transición: bajarlo hace que el fondo avance hacia el centro.
    `k` (> 0) es qué tan abrupta es la transición: valores bajos difuminan más.
    La mezcla se hace en RGB, después del colormap (el fondo no forma parte del
    colormap); el canal alfa queda como está. Devuelve una imagen RGBA.
    """
    pixel_centers = (np.arange(resolution) + 0.5) / resolution
    grid_x, grid_y = np.meshgrid(pixel_centers, pixel_centers[::-1])  # fila 0 = arriba
    pixels = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    if len(positions) < 2:
        # un solo centro: no hay borde, color pleno en todo el dominio
        nearest = np.zeros(len(pixels), dtype=int)
        weight = np.ones(len(pixels))
    else:
        distances, neighbors = cKDTree(positions).query(pixels, k=2)
        nearest = neighbors[:, 0]
        d1, d2 = distances[:, 0], distances[:, 1]
        r = np.clip(np.divide(d1, d2, out=np.zeros_like(d1), where=d2 > 0), 0, 1)

        def logistic(t):
            return 1 / (1 + np.exp(k * (t - m)))

        weight = np.clip((logistic(r) - logistic(1)) / (logistic(0) - logistic(1)), 0, 1)

    # color de cada celda ya pasado por el colormap, con la misma escala que el resto de las vistas
    vmin, vmax = color_range
    normalized_area = matplotlib.colors.Normalize(vmin, vmax)(relative_area)
    cell_colors = matplotlib.colormaps[colormap](normalized_area)
    image = cell_colors[nearest]
    weight = weight[:, None]
    image[:, :3] = weight * image[:, :3] + (1 - weight) * np.asarray(background_color)
    return image.reshape(resolution, resolution, 4)


def draw_frame(positions, time, frame_index, frames_dir, view, colormap, color_range,
               softness, show_time=True, logistic_m=0.7, logistic_k=6.0,
               background_color=(0.0, 0.0, 0.0)):
    """Dibuja el frame según `view`: 'both' (celdas + centros), 'cells', 'points',
    'soft' (Voronoi suave, bordes con degradé) o 'logistic' (celdas que se funden
    con `background_color` cerca del borde).

    En todos los modos el color codifica el área relativa de cada celda, con la
    misma escala `color_range` = (vmin, vmax) en todos los frames, y se agrega
    el contador de tiempo.
    """
    cell_polygons, _, _ = compute_clipped_voronoi(positions)
    cell_areas = compute_cell_areas(cell_polygons)

    fig, ax = plt.subplots(figsize=(8, 8), dpi=100, facecolor="black")
    fig.subplots_adjust(0, 0, 1, 1)
    # área relativa al promedio (1/N): vale 1 para una celda de tamaño medio
    relative_area = cell_areas * len(positions)
    vmin, vmax = color_range

    if view in ("both", "cells"):
        cells = PolyCollection(
            cell_polygons, array=relative_area, cmap=colormap,
            edgecolors="white", linewidths=0.6,
        )
        cells.set_clim(vmin, vmax)  # escala fija: mismo color = misma área en todo el video
        ax.add_collection(cells)
    elif view == "soft":
        soft_field = compute_soft_field(positions, relative_area, softness)
        ax.imshow(soft_field, extent=(0, 1, 0, 1), cmap=colormap, vmin=vmin, vmax=vmax,
                  interpolation="bilinear")
    elif view == "logistic":
        ax.imshow(compute_logistic_image(positions, relative_area, color_range, colormap,
                                         logistic_m, logistic_k, background_color),
                  extent=(0, 1, 0, 1), interpolation="bilinear")

    if view == "both":
        # centros blancos encima de las celdas
        ax.scatter(positions[:, 0], positions[:, 1], s=6, c="white", zorder=3)
    elif view == "points":
        # solo centros, coloreados por el área de su celda, sobre fondo negro
        ax.scatter(
            positions[:, 0], positions[:, 1], s=40,
            c=relative_area, cmap=colormap, vmin=vmin, vmax=vmax, zorder=3,
        )
    if show_time:
        ax.text(
            0.02, 0.97, f"t = {time:7.3f}", transform=ax.transAxes,
            color="white", fontsize=14, family="monospace", va="top",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none"),
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(frames_dir / f"frame_{frame_index:05d}.png")
    plt.close(fig)


def make_video(frames_dir, fps, video_path):
    """Une los PNG en un mp4 con ffmpeg (el contador ya está en cada imagen)."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%05d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(video_path),
        ],
        check=True,
    )


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("simulation", type=Path, nargs="?", default=None,
                        help="archivo .npz generado por simulate.py "
                             "(por defecto: el más reciente de output/simulations/)")
    parser.add_argument("--view", choices=["both", "cells", "points", "soft", "logistic"],
                        default="both",
                        help="qué dibujar: celdas y centros, solo celdas, solo centros, "
                             "Voronoi suave (bordes con degradé) o sombreado logístico "
                             "(celdas que se funden con el fondo cerca del borde)")
    parser.add_argument("--softness", type=float, default=0.4,
                        help="suavidad de --view soft, relativa a la separación típica "
                             "entre centros (0.1 casi nítido, 0.2 sutil, 0.4 difuso)")
    parser.add_argument("--logistic-m", type=float, default=0.7,
                        help="centro de la transición de --view logistic, en r = d1/d2 "
                             "(0 centro, 1 borde); bajarlo hace que el fondo avance hacia el centro")
    parser.add_argument("--logistic-k", type=float, default=6.0,
                        help="pendiente de la transición de --view logistic (debe ser > 0); "
                             "valores bajos difuminan más")
    parser.add_argument("--background-color", type=float, nargs=3, metavar=("R", "G", "B"),
                        default=(0.0, 0.0, 0.0),
                        help="color de fondo de --view logistic, RGB en [0, 1]")
    parser.add_argument("--colormap", default="plasma",
                        help="colormap de matplotlib (plasma, viridis, magma, twilight...)")
    parser.add_argument("--color-range", type=float, nargs=2, metavar=("VMIN", "VMAX"),
                        default=None,
                        help="rango fijo del área relativa para el colormap "
                             "(por defecto: percentiles 1 y 99 de toda la simulación)")
    parser.add_argument("--no-time", action="store_true",
                        help="no dibujar la etiqueta de tiempo")
    parser.add_argument("--fps", type=int, default=30, help="cuadros por segundo del video")
    parser.add_argument("--output-dir", type=Path, default=Path("output/renders"),
                        help="carpeta donde guardar el video (nombre automático render_<fecha>.mp4,"
                             " frames en render_<fecha>_frames/) y su registro registry.json")
    return parser.parse_args()


def main():
    params = parse_arguments()
    simulation_path = params.simulation or find_latest(Path("output/simulations"), ".npz")
    simulation = np.load(simulation_path)
    times, positions = simulation["times"], simulation["positions"]
    print(f"simulación: {simulation_path}")

    # cada render tiene su propio nombre, así nunca se pisan videos ni frames
    params.output_dir.mkdir(parents=True, exist_ok=True)
    video_path = params.output_dir / (make_run_name("render", params.output_dir) + ".mp4")
    frames_dir = video_path.with_name(f"{video_path.stem}_frames")
    frames_dir.mkdir()

    # una sola escala de color para todo el video
    color_range = params.color_range or compute_color_range(positions)
    print(f"escala de color (área relativa): {color_range[0]:.3f} .. {color_range[1]:.3f}")

    num_frames = len(times)
    for frame_index in range(num_frames):
        draw_frame(positions[frame_index], times[frame_index], frame_index,
                   frames_dir, params.view, params.colormap, color_range, params.softness,
                   show_time=not params.no_time, logistic_m=params.logistic_m,
                   logistic_k=params.logistic_k, background_color=params.background_color)
        print(f"\rframe {frame_index + 1}/{num_frames}", end="", flush=True)
    print()

    make_video(frames_dir, params.fps, video_path)
    run_params = {key: value for key, value in vars(params).items()
                  if key not in ("simulation", "output_dir")}
    # se registra la escala usada, aunque haya sido automática
    run_params["color_range"] = [float(value) for value in color_range]
    append_to_registry(params.output_dir, video_path.name, {
        "simulation": str(simulation_path),
        "params": run_params,
    })
    print(f"video guardado en {video_path}")


if __name__ == "__main__":
    main()
