# voronoi-push

Arte generativo: centros de Voronoi que se empujan por diferencia de presión entre celdas.
Ver la física en [requerimientos.md](requerimientos.md).

## Uso

Requiere [pixi](https://pixi.sh).

El trabajo está separado en dos etapas: `simulate.py` corre la física y guarda
las posiciones en un `.npz`; `render.py` lee ese archivo y genera imágenes y video.
Así se puede volver a renderizar una simulación con otro colormap o vista sin
simularla de nuevo (la simulación es la parte costosa).

```bash
pixi install          # crea el entorno (python, numpy, scipy, matplotlib, ffmpeg)
pixi run demo         # corrida corta: 30 centros, 2 unidades de tiempo (simula + renderiza)

pixi run simulate --K 4 --num-centers 80 --total-time 20     # -> output/simulation.npz
pixi run render                                              # -> output/simulation_both_plasma.mp4
pixi run render --view points --colormap viridis             # -> output/simulation_points_viridis.mp4
pixi run render output/otra.npz --view cells --output final.mp4   # otra simulación, video elegido

pixi run clean        # borra output/
```

Cada render produce el video `<nombre>.mp4` y, al lado, la carpeta `<nombre>_frames/`
con un PNG por frame (`frame_XXXXX.png`).

## Física

Partículas fluidas de Voronoi (tipo Serrano–Español) con masa unitaria, en la caja
unitaria con celdas recortadas y paredes rígidas (rebote elástico de los centros).
Cada celda tiene energía interna u(A); la presión es P = -du/dA y la fuerza sobre
cada centro es exactamente -dU/dx con U = sum u(A_i):

    F_j = sum_i (l_ij / d_ij) (P_j - P_i) (c_ij - x_j)

con l_ij la longitud de la arista compartida, d_ij la distancia entre centros y c_ij
el punto medio de la arista. Ecuaciones de estado:

| `--eos`      | u(A)                    | P(A)        | c² (velocidad del sonido) |
|--------------|-------------------------|-------------|---------------------------|
| `gamma2`     | K / A                   | K / A²      | 2K / A                    |
| `isotermica` | -K ln A                 | K / A       | K                         |
| `adiabatica` | K A^(1-g) / (g-1)       | K A^-g      | g K A^(1-g)               |

La integración por defecto es velocity Verlet (un Voronoi por paso). `pixi run check`
corre las verificaciones de `check_physics.py` (gradiente numérico, energía, reposo con
presión uniforme y balance de momento) y guarda `output/energy_comparison.png`.

Limitaciones conocidas: los rebotes en las paredes y los encuentros muy cercanos entre
centros (d_ij → 0) son eventos duros que un dt fijo no resuelve; ahí la energía deja de
conservarse con precisión. `gamma2` es especialmente rígida con condiciones iniciales
aleatorias.

## Parámetros de `simulate.py`

| Parámetro          | Default                 | Descripción                                          |
|--------------------|-------------------------|------------------------------------------------------|
| `--num-centers`    | 50                      | cantidad de centros                                  |
| `--initial`        | uniform                 | posiciones iniciales: `uniform` o `gaussian` (siempre en reposo) |
| `--sigma`          | 0.25                    | desvío de la gaussiana centrada en (0.5, 0.5), truncada al dominio |
| `--eos`            | isotermica              | ecuación de estado: `gamma2`, `isotermica`, `adiabatica` |
| `--K`              | 1.0                     | constante de la ecuación de estado                   |
| `--gamma`          | 1.4                     | exponente g de la adiabática                         |
| `--integrator`     | verlet                  | `verlet`, `euler` (semi-implícito) o `euler-explicito` |
| `--dt`             | 1e-3                    | paso temporal (tope si se usa `--adaptive-dt`)       |
| `--adaptive-dt`    | apagado                 | dt = CFL · min(√A / (c + \|v\|))                     |
| `--cfl`            | 0.3                     | número de CFL                                        |
| `--viscosity`      | 0.0                     | viscosidad entre vecinos η (0 = desactivada)         |
| `--regularization` | 0.0                     | fuerza hacia el centroide de la celda (0 = desactivada) |
| `--damping`        | 0.0                     | fricción global -damping·v (0 = desactivada)         |
| `--save-interval`  | 0.02                    | tiempo simulado entre estados guardados              |
| `--total-time`     | 10                      | tiempo total simulado                                |
| `--seed`           | —                       | semilla aleatoria (reproducibilidad)                 |
| `--output`         | output/simulation.npz   | archivo donde se guarda la simulación                |

El `.npz` contiene `times`, `positions` (frames × centros × 2), el diagnóstico por frame
(`kinetic_energy`, `potential_energy`, `total_energy`, `momentum`) y todos los parámetros
de la corrida (`seed` = -1 si no se fijó). En la caja el momento no se conserva: las
paredes empujan.

## Parámetros de `render.py`

| Parámetro      | Default                          | Descripción                                   |
|----------------|----------------------------------|-----------------------------------------------|
| `simulation`   | output/simulation.npz            | archivo `.npz` a renderizar (posicional)      |
| `--view`       | both                             | `both`, `cells` (sin puntos), `points` (solo puntos coloreados, fondo negro) o `soft` (Voronoi suave, bordes con degradé) |
| `--softness`   | 0.4                              | suavidad de `--view soft`, relativa a la separación típica 1/√N (0.1 casi nítido, 0.2 sutil, 0.4 difuso). Pesos exp(-d²/τ²) con τ = softness/√N |
| `--colormap`   | plasma                           | cualquier colormap de matplotlib              |
| `--color-range` | percentiles 1 y 99                | rango fijo del área relativa `VMIN VMAX`; la escala es la misma en todo el video |
| `--no-time`    | —                                | no dibujar la etiqueta de tiempo |
| `--fps`        | 30                               | cuadros por segundo del video                 |
| `--output`     | `<simulación>_<view>_<colormap>.mp4` | video de salida (frames en `<nombre>_frames/`) |
