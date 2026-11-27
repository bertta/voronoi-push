"""Render: genera imágenes y video a partir de una simulación guardada (.npz).

Permite volver a dibujar la misma simulación con otro colormap o --view
sin tener que simularla de nuevo.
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


def draw_frame(positions, time, frame_index, frames_dir, view, colormap, color_range,
               softness, show_time=True):
    """Dibuja el frame según `view`: 'both' (celdas + centros), 'cells', 'points'
    o 'soft' (Voronoi suave, bordes con degradé).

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
    parser.add_argument("simulation", type=Path, nargs="?",
                        default=Path("output/simulation.npz"),
                        help="archivo .npz generado por simulate.py")
    parser.add_argument("--view", choices=["both", "cells", "points", "soft"], default="both",
                        help="qué dibujar: celdas y centros, solo celdas, solo centros "
                             "o Voronoi suave (bordes con degradé)")
    parser.add_argument("--softness", type=float, default=0.4,
                        help="suavidad de --view soft, relativa a la separación típica "
                             "entre centros (0.1 casi nítido, 0.2 sutil, 0.4 difuso)")
    parser.add_argument("--colormap", default="plasma",
                        help="colormap de matplotlib (plasma, viridis, magma, twilight...)")
    parser.add_argument("--color-range", type=float, nargs=2, metavar=("VMIN", "VMAX"),
                        default=None,
                        help="rango fijo del área relativa para el colormap "
                             "(por defecto: percentiles 1 y 99 de toda la simulación)")
    parser.add_argument("--no-time", action="store_true",
                        help="no dibujar la etiqueta de tiempo")
    parser.add_argument("--fps", type=int, default=30, help="cuadros por segundo del video")
    parser.add_argument("--output", type=Path, default=None,
                        help="video de salida .mp4 (por defecto: <simulación>_<view>_<colormap>.mp4);"
                             " los frames se guardan en <nombre>_frames/ al lado del video")
    return parser.parse_args()


def main():
    params = parse_arguments()
    simulation = np.load(params.simulation)
    times, positions = simulation["times"], simulation["positions"]

    # por defecto cada combinación simulación/view/colormap tiene su propio video
    video_path = params.output or params.simulation.with_name(
        f"{params.simulation.stem}_{params.view}_{params.colormap}.mp4"
    )
    frames_dir = video_path.with_name(f"{video_path.stem}_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in frames_dir.glob("frame_*.png"):
        old_frame.unlink()  # evitar mezclar frames de renders anteriores

    # una sola escala de color para todo el video
    color_range = params.color_range or compute_color_range(positions)
    print(f"escala de color (área relativa): {color_range[0]:.3f} .. {color_range[1]:.3f}")

    num_frames = len(times)
    for frame_index in range(num_frames):
        draw_frame(positions[frame_index], times[frame_index], frame_index,
                   frames_dir, params.view, params.colormap, color_range, params.softness,
                   show_time=not params.no_time)
        print(f"\rframe {frame_index + 1}/{num_frames}", end="", flush=True)
    print()

    make_video(frames_dir, params.fps, video_path)
    print(f"video guardado en {video_path}")


if __name__ == "__main__":
    main()
