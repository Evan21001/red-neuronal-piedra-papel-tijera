# Red Neuronal: Piedra, Papel o Tijera

Proyecto en Python que entrena una red neuronal (MLP con scikit-learn) para jugar **Piedra, Papel o Tijera**. El modelo aprende a predecir la jugada del rival y elegir la que lo vence.

## Cómo funciona

- **Jugador 1**: elige al azar (piedra, tijeras o papel).
- **Modelo (Jugador 2)**: predice la jugada del rival y elige la opción ganadora.
- Cuando el modelo **gana**, se usa esa partida para entrenar con `partial_fit`.
- El entrenamiento sigue hasta que el modelo gana el 100% de las partidas en 9 iteraciones seguidas (frente a jugadas aleatorias).

## Requisitos

- Python 3.8+
- Dependencias en `requirements.txt`

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

Abrir y ejecutar el notebook:

```bash
jupyter notebook red_neuronal_piedra_papel_tijera.ipynb
```

O desde VS Code/Cursor: abrir el archivo `.ipynb` y ejecutar las celdas en orden.

## Estructura del código

| Parte | Descripción |
|-------|-------------|
| `options` | Lista de jugadas: piedra, tijeras, papel |
| `search_winner(p1, p2)` | Devuelve 0=empate, 1=gana p1, 2=gana p2 |
| `str_to_list(option)` | Codificación one-hot para la red |
| `play_and_learn(iters, debug)` | Simula partidas y devuelve score y datos para entrenar |
| `MLPClassifier` | Red neuronal con `warm_start=True` para aprendizaje incremental |

La gráfica final muestra el porcentaje de victorias del modelo en cada iteración del entrenamiento.
