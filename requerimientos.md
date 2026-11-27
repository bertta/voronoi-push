# Objetivo
Hacer un programa en python de arte generativo que genere una animación de centros que se empujan usando la teselacion de voronoi.

# Fisica
## condicion inicial
se parte de un conjunto de puntos repartidos al azar en el dominio (0,1)x(0,1)

## evolucion temporal
+ trazar el diagrama de voronoi de esos puntos recortado al dominio.
+ calcular el area de cada celda de voronoi (A)
+ calcular la longitud de cada arista (L)
+ calcular la presion de cada celda como P= K/A
+ calcular la fuerza en cada arista a partir de la diferencia de presion entre vecinas Fij= L*(Pi - Pj) (F12 en direccion perpendicular a la arista y en direccion 1-> 2 )
+ en los bordes del dominio vamos a decir que Fij = 0 es decir no hay desbalance de presion.
+ calcular la fuerza total sobre cada centro como Fi = sum_j Fij
+ usar la fisica usual para actualizar la posicion y la velocidad de cada centro suponiendo que todos los centros tienen masa unitaria (la dinamica solo depende de K/m, asi que m=1). Se puede usar metodo de euler.

# output
- guardar las imagenes para cada frame
- generar un video de la evolucion de los puntos y las celdas

# Requerimientos
- K debe ser un parametro que pueda seleccionar el usuario
- cada paso de la evolucion temporal debe estar encapsulado en una funcion distinta. 
- hacer un codigo sencillo y legible. con comentarios sinteticos pero ilustrativos.
- los nombres de variables deben ser claros.
- usar numpy para todos los calculos vectoriales.
- distinguir el paso temporal de la simulacion y el paso de guardado de las imagenes.
- las imagenes y el video deben tener un contador que indique el tiempo de cada frame
