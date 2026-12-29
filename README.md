# Cerebro de la gobernanza

Una red de 672 autores, del siglo VI antes de Cristo a hoy, alrededor de diez preguntas sobre cómo decidimos juntos.

**Primera versión, sin cotejar.** Las fichas, fechas, posturas y relaciones las redactó un modelo de lenguaje a partir de lo que sabe, no de los libros. Las posturas son resúmenes, no citas textuales. Antes de citar algo, búscalo en la obra.

## Qué hay

- **Mapa:** cada autor en el tiempo, con quién retoma y con quién discute (882 relaciones).
- **Secuencias:** 63 conceptos seguidos en orden de obra y agrupados en las siete artes liberales.
- **Cruces:** 120 parejas que la red no conecta y que vale la pena leer juntas.
- **Lente cuántica:** cuatro sentidos de «gobernanza cuántica», cinco ideas y el límite de cada una.
- **Método:** cómo se construyó, qué sesgos tiene y qué falta para entrenar la red neuronal.

## Datos

`datos/` tiene los autores, relaciones, conceptos y cruces en CSV, y la red completa en JSON. El campo `cotejado` empieza en falso para todos.

## Editar

1. Cambia las fichas en `fuente/a1.txt` a `a7.txt`. El orden de los campos es: id, nombre, nacimiento, muerte, región, disciplina, obra, año, pregunta, conceptos, postura, relaciones (`+` retoma, `-` discute).
2. Instala `networkx`, `numpy` y `scikit-learn`.
3. Ejecuta `cd fuente`, `python3 check.py` y `bash build.sh`.
