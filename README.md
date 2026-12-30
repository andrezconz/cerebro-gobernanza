# Cerebro de la gobernanza

Una red de 802 autores, del siglo VI antes de Cristo a hoy, ordenados por áreas del conocimiento y por familias de ideas, para encontrar cruces que ayuden a decidir juntos.

**Primera versión, sin cotejar.** Las fichas, fechas, posturas y relaciones las redactó un modelo de lenguaje a partir de lo que sabe, no de los libros. Las posturas son resúmenes, no citas textuales. Antes de citar algo, búscalo en la obra.

## Qué hay

- **Mapa:** cada autor en el tiempo, ordenado por áreas del conocimiento, por grupos de ideas o por preguntas. También se puede ver por cercanía.
- **Grupos:** diez familias de ideas formadas con K-means, y los autores que hacen de puente entre dos.
- **Cruces:** elige dos áreas y mira qué relaciones hay entre ellas y qué puentes faltan.
- **Leer:** cuestionario de 40 parejas, unas del modelo y otras al azar, para que los lectores digan cuáles son cruces fértiles.
- **Conceptos:** 79 conceptos en orden de obra, agrupados en las siete artes liberales, con artículos recientes.
- **Academia:** cuánto aparece cada concepto en los títulos de 17 revistas, hoy y hace una década (Crossref).
- **Modelo:** XGBoost entrenado para anticipar relaciones, comparado con modelos simples, y lo que propone.
- **Lente cuántica:** cuatro sentidos de «gobernanza cuántica», cinco ideas y el límite de cada una.
- **Método:** cómo se construyó, por qué este orden, qué sesgos tiene y qué falta para la red neuronal.

## Datos

`datos/` tiene los autores, relaciones, conceptos y cruces en CSV, y la red completa en JSON. El campo `cotejado` empieza en falso para todos.

## Editar

1. Cambia las fichas en `fuente/a1.txt` a `a7.txt`. El orden de los campos es: id, nombre, nacimiento, muerte, región, disciplina, obra, año, pregunta, conceptos, postura, relaciones (`+` retoma, `-` discute).
2. Instala `networkx`, `numpy` y `scikit-learn`.
3. Ejecuta `cd fuente`, `python3 check.py` y `bash build.sh`.

`grupos.py` compara los órdenes posibles. Los nombres de los grupos están en `grupos.txt`, cada uno anclado a un autor.

`modelo.py` entrena y prueba el modelo (necesita `xgboost`) y escribe `modelo.json`. `uso.json` guarda el conteo de títulos y `terminos.txt`, las palabras que se buscaron. `extras.txt` añade conceptos a autores que ya estaban.

`ronda.py` elige las parejas del cuestionario y `ronda1.json` guarda de dónde salió cada una: no lo abras antes de responder. `respuestas.py` lee los archivos de los lectores en `respuestas/` y compara el modelo con el azar.

`puentes.py` busca parejas sin unir que comparten un tercero (método de Swanson), pone a prueba la idea con las relaciones con fuente y escribe `puentes.json`.

`verificadas.csv` guarda 176 relaciones documentadas, casi todas en la Stanford Encyclopedia of Philosophy, con enlace y sección. `examen.py` se las esconde al modelo y mide si las encuentra; el resultado queda en `examen.json`.
