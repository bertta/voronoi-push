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

pixi run simulate --K 4 --num-centers 80 --total-time 20     # -> output/simulations/sim_<fecha>.npz
pixi run render                                              # renderiza la simulación más reciente
pixi run render --view logistic --colormap viridis           # -> output/renders/render_<fecha>.mp4
pixi run render output/simulations/sim_20261201-153000.npz --view cells   # una simulación en particular

pixi run clean        # borra output/
```

Los nombres de archivo son automáticos, con la fecha y hora de la corrida: las
simulaciones van a `output/simulations/sim_<AAAAMMDD-HHMMSS>.npz` y los renders a
`output/renders/render_<AAAAMMDD-HHMMSS>.mp4`, con la carpeta `render_<...>_frames/`
al lado (un PNG por frame, `frame_XXXXX.png`). Las carpetas se cambian con `--output-dir`.

Cada carpeta tiene un `registry.json` con una entrada por archivo: fecha, versión del
repositorio (`git describe`, con `-dirty` si había cambios sin commitear) y todos los
parámetros. Las simulaciones registran además frames, pasos y deriva de energía; los
renders, la simulación de entrada y la escala de color usada.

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
| `contractiva` | K (A²/(2 A0) - A0 ln A) | K (A0/A - A/A0) | K (A0 + A²/A0)       |

En `contractiva` la presión es P = K f(A/A0 - 1) con f(y) = -y (y + 2) / (y + 1), que se
simplifica a K (A0/A - A/A0). A0 = `--A0` es el área de presión nula (la caja tiene área 1,
así que el área media de una celda es 1/N): las celdas con A < A0 tienen presión positiva
y las que tienen A > A0, negativa (contractiva). Solo diverge en A -> 0; para celdas
grandes la presión crece linealmente hacia valores negativos. Como las celdas llenan toda
la caja, solo importan las diferencias de presión entre vecinas: sumarle una constante a
P no cambia las fuerzas.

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
| `--eos`            | isotermica              | ecuación de estado: `gamma2`, `isotermica`, `adiabatica`, `contractiva` |
| `--K`              | 1.0                     | constante de la ecuación de estado                   |
| `--gamma`          | 1.4                     | exponente g de la adiabática                         |
| `--A0`             | 0.04                    | área de presión nula de `contractiva` (caja de área 1) |
| `--integrator`     | verlet                  | `verlet`, `euler` (semi-implícito) o `euler-explicito` |
| `--dt`             | 1e-3                    | paso temporal (tope si se usa `--adaptive-dt`)       |
| `--adaptive-dt`    | apagado                 | dt = CFL · min(√A / (c + \|v\|))                     |
| `--cfl`            | 0.3                     | número de CFL                                        |
| `--viscosity`      | 0.0                     | viscosidad entre vecinos η (0 = desactivada)         |
| `--regularization` | 0.0                     | fuerza hacia el centroide de la celda (0 = desactivada) |
| `--damping`        | 0.0                     | fricción global -damping·v (0 = desactivada)         |
| `--forcing`        | 0.0                     | amplitud F del forzante radial hacia (0.5, 0.5): \|F(t)\| = F (1 - cos(2π t / T)) (0 = desactivado) |
| `--forcing-period` | 250                     | período T del forzante, en frames guardados (T · save-interval en tiempo) |
| `--save-interval`  | 0.02                    | tiempo simulado entre estados guardados              |
| `--total-time`     | 10                      | tiempo total simulado                                |
| `--seed`           | —                       | semilla aleatoria (reproducibilidad)                 |
| `--output-dir`     | output/simulations      | carpeta de la simulación (`sim_<fecha>.npz`) y su `registry.json` |

El `.npz` contiene `times`, `positions` (frames × centros × 2), el diagnóstico por frame
(`kinetic_energy`, `potential_energy`, `total_energy`, `momentum`) y todos los parámetros
de la corrida (`seed` = -1 si no se fijó). En la caja el momento no se conserva: las
paredes empujan.

## Parámetros de `render.py`

| Parámetro      | Default                          | Descripción                                   |
|----------------|----------------------------------|-----------------------------------------------|
| `simulation`   | la más reciente de output/simulations | archivo `.npz` a renderizar (posicional)  |
| `--view`       | both                             | `both`, `cells` (sin puntos), `points` (solo puntos coloreados, fondo negro), `soft` (Voronoi suave, bordes con degradé) o `logistic` (celdas que se funden con el fondo cerca del borde) |
| `--softness`   | 0.4                              | suavidad de `--view soft`, relativa a la separación típica 1/√N (0.1 casi nítido, 0.2 sutil, 0.4 difuso). Pesos exp(-d²/τ²) con τ = softness/√N |
| `--colormap`   | plasma                           | cualquier colormap de matplotlib              |
| `--color-range` | percentiles 1 y 99                | rango fijo del área relativa `VMIN VMAX`; la escala es la misma en todo el video |
| `--no-time`    | —                                | no dibujar la etiqueta de tiempo |
| `--fps`        | 30                               | cuadros por segundo del video                 |
| `--logistic-m` | 0.7                              | centro de la transición de `--view logistic` en r = d1/d2; bajarlo hace que el fondo avance hacia el centro |
| `--logistic-k` | 6                                | pendiente de la transición (> 0); valores bajos difuminan más |
| `--background-color` | 0 0 0                      | color de fondo de `--view logistic`, RGB en [0, 1] |
| `--output-dir` | output/renders                   | carpeta del video (`render_<fecha>.mp4`, frames en `render_<fecha>_frames/`) y su `registry.json` |
