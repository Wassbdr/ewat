# EWAT : Early Warning and Anomaly Typing

**Alerte précoce pour microservices Kubernetes : EWAT sépare une dérive sans gravité (montée de charge, déploiement progressif, changement de configuration) d'une vraie dégradation, puis nomme le type de panne avant l'incident, à partir des métriques et du graphe d'appels.**

![Démo terminal : un épisode synthétique traité en direct, puis la chronologie](showcase/demo.gif)

Contrairement à l'analyse de cause racine post-panne (assurée par le dépôt compagnon [`matrix_simple`](https://github.com/Wassbdr/matrix_simple)), EWAT agit **en amont** (*quoi* et *avant la panne*) pour éviter la fatigue d'alerte lors des déploiements et variations de trafic.

## Démarrage rapide

```bash
git clone https://github.com/Wassbdr/ewat && cd ewat
pip install ".[serve]" --extra-index-url https://download.pytorch.org/whl/cpu   # Python >= 3.11, CPU
ewat demo --plot poster.png   # premier appel : entraîne sur données synthétiques (~5 min), puis traite un épisode
```

## Résultats mesurés sur partitions held-out

Régénérables via `ewat data rcaeval && ewat compare --suite all --seeds 0 1 2` (~1 h sur 8 threads CPU, sans GPU). Chaque détecteur est ajusté sur l'entraînement, son seuil est calibré sur `dev`, et la partition `held-out` est évaluée une seule fois (intervalles bootstrap à 95 % sur 3 graines ; protocole complet dans [`docs/benchmark.md`](docs/benchmark.md)).

### 1. Données publiques RCAEval `RE1 + RE2` (Online Boutique, Sock Shop, Train Ticket)

240 pannes injectées mesurées et 720 épisodes de dérive bénigne construits à partir des périodes normales (charge diurne, déploiement progressif, changement de configuration) :

| Méthode | Fausses alertes (dérive bénigne) | Pannes détectées | Délai médian | Délai p90 |
|---|---:|---:|---:|---:|
| **ewat** | **1,4 % [0,7 ; 2,2]** | **87,2 % [83,1 ; 91,0]** | **50 s [50 ; 50]** | **100 s [80 ; 110]** |
| CUSUM | 5,1 % [3,6 ; 6,7] | 84,2 % [79,6 ; 88,8] | 290 s [270 ; 320] | 560 s [520 ; 610] |
| N-Sigma (RCAEval) | 13,5 % [11,0 ; 16,0] | 47,9 % [41,2 ; 54,2] | 40 s [40 ; 50] | 110 s [90 ; 160] |
| BARO (RCAEval) | 15,7 % [13,1 ; 18,5] | 47,1 % [40,8 ; 53,3] | 40 s [40 ; 50] | 130 s [90 ; 170] |
| AutoEncoder (Merlion) | 21,5 % [18,6 ; 24,3] | 40,4 % [34,4 ; 46,4] | 50 s [50 ; 60] | 90 s [80 ; 110] |
| ADWIN (river) | 27,1 % [23,9 ; 30,4] | 93,8 % [90,4 ; 96,7] | 220 s [205 ; 230] | 350 s [330 ; 380] |
| MMD seul | 44,8 % [41,6 ; 48,2] | 73,9 % [69,3 ; 78,6] | 100 s [100 ; 110] | 270 s [240 ; 320] |

*(Table complète incluant KS, IForest, ECOD, COPOD et les 500 épisodes synthétiques `ewat.synthetic` où `ewat` atteint 2,0 % de fausses alertes et 98,0 % de détection : [`docs/benchmark.md`](docs/benchmark.md) et [`showcase/results/`](showcase/results/).)*

**Lecture nuancée :** aucune référence n'égale `ewat` sur les trois axes simultanément, mais `ewat` n'est pas premier sur chaque métrique isolée (ADWIN détecte 93,8 % des pannes au prix de 27,1 % de fausses alertes ; N-Sigma et BARO alertent 10 s plus tôt mais manquent plus de la moitié des pannes). Sur le modèle synthétique livré (`ewat benchmark --episodes 50`), les fuites mémoire lentes sont détectées à 96 % (délai médian 315 s) et la latence d'inférence par pas est de **0,37 ms p50 / 2,6 ms p95**.

## Fonctionnement

```mermaid
flowchart LR
    S["Métriques S(t)<br/>services x métriques"] --> Z["Z-score médiane/MAD<br/>vs fenêtre de référence"]
    A["Graphe d'appels A(t)<br/>(facultatif)"] --> E
    Z --> M{"Porte MMD² (RFF)<br/>ou écart lent >= seuil ?"}
    M -- non --> N["Régime normal"]
    M -- oui --> E["STGCN + projection siamoise<br/>+ classifieur de Mahalanobis"]
    E -- "dérive bénigne (6 pas)" --> R["Mise à jour W_ref<br/>(look-through, 0 alerte)"]
    E -- "panne confirmée" --> AL["Alerte typée"]
```

1. **Double porte de dérive (`src/ewat/drift/`)** : test deux-échantillons $\text{MMD}^2$ par Random Fourier Features ($\mathcal{O}(n)$, seuil au quantile 99,5 % normal) complété par une porte d'écart moyen lent pour capter les fuites mémoire graduelles.
2. **Typage spatio-temporel (`src/ewat/encoder/`, `typing/`)** : encodeur STGCN + tête siamoise sur les valeurs normalisées et leur tendance sur 4 pas, classées par distance de Mahalanobis.
3. **Absorption *look-through* (`src/ewat/early_warning/`)** : une dérive classée bénigne sur 6 pas met à jour la fenêtre de référence sans alerter ; une panne confirmée déclenche une alerte typée.

## CLI, API FastAPI et intégration Prometheus

```bash
ewat demo --scenario cpu_starvation --seed 3      # rejouer un scénario synthétique
ewat example-window | ewat predict -               # fenêtre JSON [T][6][17] -> drift, type, latence
ewat serve                                         # API FastAPI sur :8000 (/predict)
ewat export-prometheus --print-example > queries.json
```

Guides détaillés : [tutoriel Prometheus](docs/tutorial_prometheus.md), [architecture](docs/ARCHITECTURE.md), [collecte Kubernetes 3 phases (Chaos Mesh + Prometheus + Jaeger + Loki sur cluster RKE2 9 nœuds)](docs/COLLECTE.md), [campagne Train Ticket 41 services (`v5`)](v5/LAUNCH.md) et [guide de reprise](HANDOVER.md). Développement local : `make dev`, `make test`, `make lint`.

## Limites connues

- Sur RCAEval, les épisodes de dérive bénigne sont synthétisés à partir des périodes calmes ; le taux de fausses alertes (1,4 %) mesure la résistance à ces transformations, pas à de vrais déploiements de production ([`docs/limitations.md`](docs/limitations.md)).
- Le typage fin reste perfectible sur RCAEval (`71,5 %` sur les pannes détectées, `45 %` sur `re2ss`/`re2tt`), et le modèle synthétique confond partiellement `cpu_starvation` et `disk_pressure`.
- L'approche est supervisée : elle requiert des exemples de dérives et de pannes représentatifs par architecture cible.
