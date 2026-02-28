# Script para ejecutar la red neuronal Piedra-Papel-Tijera (mismo código que el notebook)
import warnings
warnings.filterwarnings("ignore", message="Maximum iterations reached")

options = ["piedra", "tijeras", "papel"]

def search_winner(p1, p2):
    if p1 == p2:
        return 0
    elif p1 == "piedra" and p2 == "tijeras":
        return 1
    elif p1 == "piedra" and p2 == "papel":
        return 2
    elif p1 == "tijeras" and p2 == "piedra":
        return 2
    elif p1 == "tijeras" and p2 == "papel":
        return 1
    elif p1 == "papel" and p2 == "piedra":
        return 1
    elif p1 == "papel" and p2 == "tijeras":
        return 2
    return 0

from random import choice
def get_choice():
    return choice(options)

def str_to_list(option):
    if option == "piedra":
        return [1, 0, 0]
    elif option == "tijeras":
        return [0, 1, 0]
    return [0, 0, 1]

from sklearn.neural_network import MLPClassifier

data_X = list(map(str_to_list, ["piedra", "tijeras", "papel"]))
data_y = list(map(str_to_list, ["papel", "piedra", "tijeras"]))

print("Datos iniciales X (jugada rival):", data_X)
print("Datos iniciales y (jugada ganadora):", data_y)

clf = MLPClassifier(verbose=False, warm_start=True)
model = clf.fit([data_X[0]], [data_y[0]])
print("Modelo MLPClassifier creado.\n")

def play_and_learn(iters=10, debug=False):
    score = {"win": 0, "loose": 0}
    data_X_batch = []
    data_y_batch = []
    for i in range(iters):
        player1 = get_choice()
        predict = model.predict_proba([str_to_list(player1)])[0]
        if predict[0] >= 0.95:
            player2 = options[0]
        elif predict[1] >= 0.95:
            player2 = options[1]
        elif predict[2] >= 0.95:
            player2 = options[2]
        else:
            player2 = get_choice()
        winner = search_winner(player1, player2)
        if winner == 2:
            data_X_batch.append(str_to_list(player1))
            data_y_batch.append(str_to_list(player2))
            score["win"] += 1
        else:
            score["loose"] += 1
    return score, data_X_batch, data_y_batch

print("Entrenamiento (1000 partidas por iteración, hasta 100% en 9 iteraciones seguidas)...")
i = 0
historic_pct = []
while True:
    i += 1
    score, data_X_batch, data_y_batch = play_and_learn(1000, debug=False)
    pct = (score["win"] * 100 / (score["win"] + score["loose"]))
    historic_pct.append(pct)
    print("Iter: %s - score: %s - %.1f %%" % (i, score, pct))
    if len(data_X_batch):
        model = model.partial_fit(data_X_batch, data_y_batch)
    if sum(historic_pct[-9:]) == 900:
        break

print("\nEntrenamiento completado. Total iteraciones:", i)
print("predict_proba para 'piedra' (debe preferir papel):", model.predict_proba([str_to_list("piedra")]))

# Gráfica del porcentaje de aprendizaje por iteración
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(range(1, len(historic_pct) + 1), historic_pct, color="#1f77b4", linewidth=1)
plt.title("Porcentaje de aprendizaje en cada iteración")
plt.xlabel("Iteración")
plt.ylabel("% victorias")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
