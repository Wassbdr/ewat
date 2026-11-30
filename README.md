# EWAT : Early Warning and Anomaly Typing

**Alerte précoce pour microservices, pour les équipes SRE et plateforme : EWAT distingue une dérive sans gravité (montée de charge, déploiement, changement de configuration) d'une vraie panne, puis nomme le type de panne, à partir de métriques et d'un graphe d'appels.**

![Démo terminal : un épisode synthétique traité en direct, puis la chronologie](showcase/demo.gif)

```bash
git clone https://github.com/Wassbdr/ewat && cd ewat
pip install ".[serve]" --extra-index-url https://download.pytorch.org/whl/cpu   # Python ≥ 3.11, CPU
ewat demo --plot poster.png   # premier appel : entraîne sur données synthétiques (environ 5 min), puis traite un épisode
```

## Résultats clés

**Mesurés dans ce dépôt, sur partition held-out** : `ewat data rcaeval && ewat compare --suite all --seeds 0 1 2` (environ 1 h sur 8 threads CPU, sans GPU). Chaque méthode est ajustée sur les épisodes d'entraînement, son seuil est choisi sur les épisodes dev, puis les épisodes held-out sont évalués une seule fois. Intervalles : bootstrap à 95 % sur les épisodes, 3 graines. Protocole, références et limites : [`docs/benchmark.md`](docs/benchmark.md).

**Données publiques, RCAEval RE1 + RE2** (Online Boutique, Sock Shop, Train Ticket ; 240 pannes injectées mesurées, 720 épisodes de dérive sans gravité **construits** à partir des périodes normales du jeu : charge diurne, déploiement progressif, changement de configuration) :

| Méthode | Fausses alertes sur dérive sans gravité | Pannes détectées | Délai médian | Délai p90 |
|---|---|---|---|---|
| **ewat** | 1,4 % [0,7 ; 2,2] | 87,2 % [83,1 ; 91,0] | 50 s [50 ; 50] | 100 s [80 ; 110] |
| MMD seul | 44,8 % [41,6 ; 48,2] | 73,9 % [69,3 ; 78,6] | 100 s [100 ; 110] | 270 s [240 ; 320] |
| KS | 22,2 % [19,2 ; 25,4] | 17,1 % [12,5 ; 22,1] | 100 s [70 ; 110] | 230 s [130 ; 320] |
| ADWIN (river) | 27,1 % [23,9 ; 30,4] | 93,8 % [90,4 ; 96,7] | 220 s [205 ; 230] | 350 s [330 ; 380] |
| IForest (PyOD) | 42,4 % [39,4 ; 45,5] | 46,7 % [40,8 ; 52,1] | 80 s [70 ; 90] | 310 s [250 ; 360] |
| ECOD (PyOD) | 47,5 % [43,9 ; 51,1] | 50,0 % [43,7 ; 56,2] | 90 s [80 ; 110] | 331 s [292 ; 430] |
| COPOD (PyOD) | 56,8 % [53,5 ; 60,3] | 62,5 % [55,8 ; 68,8] | 80 s [70 ; 100] | 382 s [270 ; 450] |
| CUSUM | 5,1 % [3,6 ; 6,7] | 84,2 % [79,6 ; 88,8] | 290 s [270 ; 320] | 560 s [520 ; 610] |
| N-Sigma (RCAEval) | 13,5 % [11,0 ; 16,0] | 47,9 % [41,2 ; 54,2] | 40 s [40 ; 50] | 110 s [90 ; 160] |
| BARO (RCAEval) | 15,7 % [13,1 ; 18,5] | 47,1 % [40,8 ; 53,3] | 40 s [40 ; 50] | 130 s [90 ; 170] |
| AutoEncoder (Merlion) | 21,5 % [18,6 ; 24,3] | 40,4 % [34,4 ; 46,4] | 50 s [50 ; 60] | 90 s [80 ; 110] |

**Données synthétiques** (générateur `ewat.synthetic`, 4 dérives sans gravité et 6 pannes, 300 + 200 épisodes, graines 0-49) :

| Méthode | Fausses alertes sur dérive sans gravité | Pannes détectées | Délai médian | Délai p90 |
|---|---|---|---|---|
| **ewat** | 2,0 % [0,8 ; 3,3] | 98,0 % [96,4 ; 99,2] | 90 s [90 ; 90] | 300 s [240 ; 330] |
| MMD seul | 10,0 % [7,8 ; 12,2] | 10,6 % [8,8 ; 12,2] | 210 s [180 ; 300] | 588 s [483 ; 765] |
| KS | 7,0 % [3,5 ; 11,0] | 12,7 % [9,0 ; 16,3] | 255 s [210 ; 405] | 570 s [480 ; 630] |
| ADWIN (river) | 27,0 % [21,0 ; 33,5] | 82,7 % [78,3 ; 87,0] | 660 s [630 ; 690] | 840 s [810 ; 840] |
| IForest (PyOD) | 3,5 % [1,8 ; 5,3] | 9,9 % [7,8 ; 12,1] | 270 s [210 ; 420] | 666 s [537 ; 744] |
| ECOD (PyOD) | 6,5 % [3,5 ; 10,0] | 17,7 % [13,3 ; 22,0] | 180 s [150 ; 240] | 390 s [330 ; 480] |
| COPOD (PyOD) | 8,0 % [4,5 ; 12,0] | 25,3 % [20,3 ; 30,3] | 150 s [150 ; 180] | 510 s [330 ; 630] |
| CUSUM | 53,5 % [46,5 ; 60,0] | 84,0 % [79,3 ; 88,0] | 510 s [480 ; 540] | 810 s [780 ; 840] |
| N-Sigma (RCAEval) | 3,5 % [1,5 ; 6,0] | 80,7 % [76,3 ; 85,0] | 90 s [60 ; 90] | 180 s [150 ; 360] |
| BARO (RCAEval) | 12,5 % [8,0 ; 17,0] | 73,7 % [68,7 ; 78,3] | 90 s [60 ; 90] | 180 s [150 ; 480] |
| AutoEncoder (Merlion) | 0,8 % [0,0 ; 2,2] | 24,6 % [19,8 ; 29,2] | 120 s [120 ; 150] | 180 s [150 ; 540] |

Lecture : ewat a le taux de fausses alertes le plus bas sur RCAEval. Aucune référence ne fait au moins aussi bien sur les trois mesures à la fois, mais ewat n'est pas premier partout : ADWIN détecte plus de pannes sur RCAEval (93,8 % contre 87,2 %, avec 27,1 % de fausses alertes), N-Sigma et BARO alertent 10 s plus tôt (en détectant 48 % des pannes), et sur le jeu synthétique l'auto-encodeur de Merlion a moins de fausses alertes (0,8 % contre 2,0 %, intervalles qui se recouvrent) en détectant 24,6 % des pannes.

Modèle synthétique livré (`ewat benchmark --episodes 50`, 500 épisodes) :

| Panne injectée | Détectée | Type correct | Délai médian |
|---|---|---|---|
| `fail_slow_latency` (latence ×2,5-5 sur un service) | 92 % | 100 % | 90 s |
| `intermittent_error` (rafales d'erreurs) | 98 % | 100 % | 90 s |
| `cpu_starvation` (CPU saturé) | 94 % | 28 % | 90 s |
| `resource_leak` (fuite mémoire lente) | 96 % | 100 % | 315 s |
| `disk_pressure` (disque saturé) | 100 % | 50 % | 90 s |
| `packet_loss` (perte de paquets) | 94 % | 100 % | 90 s |

Fuite mémoire lente : 96 % détectées, délai médian 315 s (tour précédent : 76 %, 630 s). Type correct sur l'ensemble : 79,4 % ; `cpu_starvation` et `disk_pressure` sont confondus par ce modèle (le typage dépend de la graine : 93,4 % en moyenne sur 3 graines). Latence par pas, p50 / p95 : 0,37 ms / 2,6 ms. Détail : [`showcase/results/`](showcase/results/).

## Comment ça marche

```mermaid
flowchart LR
    S["métriques S(t)<br/>services × métriques"] --> Z["z-score médiane/MAD<br/>vs fenêtre de référence"]
    A["graphe d'appels A(t)<br/>(facultatif)"] --> E
    Z --> M{"MMD² (RFF)<br/>W_ref vs W_cur ≥ ε ?"}
    M -- non --> N["normal"]
    M -- oui --> E["STGCN + projection siamoise<br/>+ Mahalanobis"]
    E -- "drift inoffensif" --> R["W_ref ← fenêtre récente<br/>(look-through)"]
    E -- "panne, 2 pas de suite" --> AL["ALERTE typée"]
```

1. **Porte de drift** : MMD² entre la fenêtre de référence et les 5 derniers pas, estimé avec des features de Fourier aléatoires (O(n) au lieu de O(n²)) ; ε est le quantile 99,5 % du MMD² en régime normal.
2. **Typage** : un encodeur spatio-temporel (STGCN) et une tête siamoise projettent la fenêtre ; un classifieur de Mahalanobis donne la classe parmi `normal`, les dérives sans gravité et les pannes. L'entrée contient les valeurs normalisées et leur tendance sur 4 pas, ce qui réduit les fausses alertes sur dérive sans gravité.
3. **Seconde porte** : un écart moyen entre les 3 derniers pas et la référence ouvre aussi le typage, pour les changements trop lents pour le MMD (fuite mémoire). Un plancher d'échelle appris sur les phases normales évite qu'une métrique plate (compteur d'erreurs à zéro) produise un écart énorme.
4. **Look-through** : une dérive typée sans gravité pendant 6 pas remplace la référence et ne lève pas d'alerte ; une panne confirmée 2 ou 3 pas de suite (réglé sur dev) lève une alerte typée.

Chaque composant vient de `src/ewat/` (`drift/`, `encoder/`, `typing/`, `openset/`) ; `src/ewat/early_warning/` les assemble.

## Utilisation

```bash
ewat demo --scenario cpu_starvation --seed 3      # un autre épisode synthétique
ewat benchmark --episodes 50 --out bench.json      # benchmark synthétique
ewat example-window | ewat predict -               # fenêtre JSON [T][6][17] → drift, type, latence
ewat serve                                         # API FastAPI sur :8000
curl -s localhost:8000/predict -H 'content-type: application/json' \
     -d "$(ewat example-window)"
```

Réponse de `/predict` (et de `ewat predict`) : `drift_score`, `threshold`, `drift`, `regime`, `alert`, `fault_type`, `probability`, `latency_ms`. Le modèle est entraîné au premier appel sur données synthétiques et mis en cache (`~/.cache/ewat/synthetic.pt`, variable `EWAT_MODEL`). Les fenêtres doivent suivre le schéma des 6 services et 17 features de [`src/telemetry/feature_names.py`](src/telemetry/feature_names.py).

Comparaison publique et vos propres métriques :

```bash
pip install ".[bench]" --extra-index-url https://download.pytorch.org/whl/cpu
ewat data rcaeval                                  # télécharge RCAEval RE1/RE2 (4,5 Go), vérifie MD5 et SHA-256
ewat compare --suite all --seeds 0 1 2 --out compare.json
ewat export-prometheus --print-example > queries.json   # puis voir le tutoriel
ewat --model my_model.pt fit --normal normal.npz
ewat --model my_model.pt replay recent.npz
```

Tutoriel Prometheus : [`docs/tutorial_prometheus.md`](docs/tutorial_prometheus.md). Extras : `serve` (API), `bench` (références), `merlion` (référence Merlion, numpy < 2, environnement séparé), `research` (code du stage), `dev`. L'installation de base ne demande que numpy, torch et matplotlib.

`bash showcase/make_showcase.sh` reconstruit les résultats, [`showcase/poster.png`](showcase/poster.png) et la démo (vhs, ttyd, ffmpeg).

## Détails du projet de recherche

Stage de recherche Devoteam, Wassim Badraoui

Détection précoce et typage automatique des anomalies dans les architectures
microservices Kubernetes. Projet de recherche : séparer explicitement drift
bénin et anomalie réelle avant d'apprendre une ontologie empirique des types
de pannes.

EWAT n'est pas du RCA : le RCA est post-mortem (Où, Pourquoi), EWAT est de
l'early warning (Quoi, Dans combien de temps, avant la panne).

> **Vous reprenez le projet ?** Commencez par [`HANDOVER.md`](HANDOVER.md)
> installation, trois parcours possibles, ce dont vous n'héritez pas, et les
> pièges à connaître. Index de la documentation : [`docs/README.md`](docs/README.md).

## Installation

Python **≥ 3.11**. `pyproject.toml` est l'unique source des dépendances.

```bash
python3 -m venv .venv && source .venv/bin/activate
make dev              # pip install -e ".[dev]"
make test             # 668 tests passent, 132 ignorés sans données internes
make lint
```

Après `pip install -e .`, les paquets `ewat`, `telemetry`, `graph` et `utils`
sont importables : **`PYTHONPATH=src` n'est pas nécessaire** et les commandes de
ce README s'exécutent depuis la racine. Seul le code de `v5/` fait exception
il s'exécute depuis `v5/` avec `PYTHONPATH=../src`, parce qu'il importe `src/`
en dehors du paquet installé.

`make help` liste les autres cibles (`pipeline`, `figures`, `validate`, `clean`).
Architecture du code : [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
Conventions et invariants : [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Cluster

- Kubernetes (RKE2), 9 nœuds
- Observabilité : Prometheus + Grafana + OTel Collector + Jaeger + Loki
- Accès : namespace-admin sur `ewat`

## Hypothèses

- **H1** Structurabilité : silhouette > 0.3 en held-out
- **H2** Séparabilité : réduction FPR significative (p < 0.05) grâce à la séparation drift/anomalie
- **H3** Prédictibilité : AUROC typé > baseline générique

## Services canoniques (|V| = 6)

Scope réduit aux services effectivement observables sur les 3 modalités
(Prometheus + Jaeger + Loki) du cluster :
`frontend`, `recommendation`, `cart`, `ad`, `product-catalog`, `load-generator`.

## Pipeline dataset: Record → Build → Assemble

> **Pour collecter un dataset, commencer par [`docs/COLLECTE.md`](docs/COLLECTE.md)**
> point d'entrée unique : prérequis, trois phases, provenance des 18 features,
> catalogue des scénarios, pièges connus, et marche à suivre pour une nouvelle
> campagne. Le présent README décrit le pipeline tel qu'il était en v4 (6 services,
> 17 features) ; la collecte courante est v5 / Train Ticket, 41 services.

Le pipeline de construction du dataset est découplé en trois phases
indépendantes et rejouables. Une phase ne dépend jamais de la suivante, et
seule la phase 1 touche au cluster.

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Phase 1     │     │  Phase 2         │     │  Phase 3         │
│  record      │ --> │  build_features  │ --> │  assemble_dataset│
│  (online)    │     │  (offline)       │     │  (offline)       │
└──────────────┘     └──────────────────┘     └──────────────────┘
 data/raw/<ep>      data/features/<set>       data/datasets/<name>
```

### Phase 1: record

Orchestre Chaos Mesh (baseline → pre → injection → recovery → cool-down) puis
dumpe les réponses brutes de Prometheus, Jaeger et Loki pour chaque épisode.
Pas de feature engineering à cette étape, uniquement un échantillonnage
fidèle de la télémétrie.

Trois modes d'accès aux backends (`--endpoint-mode`) :

- **`nodeport`**: recommandé pour toute campagne > 1 h. Accès direct via
  NodePort sur un worker Ready. Évite la dégradation SPDY des port-forwards
  longs (ConnectionReset côté Jaeger observé empiriquement). Voir
  `collection.nodeport.*` dans `configs/collection.yaml`.
- **`local-portforward`**: les forwards sont ouverts manuellement, le script
  les consomme sur `127.0.0.1:<port>`. Pratique pour debug.
- **`in-cluster`**: exécution depuis un pod du namespace `ewat`.

Option `--manage-port-forwards` : ouvre et **renouvelle** un port-forward
dédié avant chaque dump d'épisode, puis le ferme. Solide aux tunnels SPDY
qui se dégradent après 1-2 h.

Solidité :
- **Checkpoint** append-only (`checkpoint.jsonl`) : reprise idempotente après
  crash ou SIGINT, les épisodes déjà validés sont skip.
- **Graceful shutdown** : SIGINT/SIGTERM laisse l'épisode en cours finir
  (delete Chaos Mesh + dump) avant exit.
- **Quality gate post-dump** : chaque épisode est validé (Prometheus
  queries_ok non vide, Jaeger n_traces > 0, Loki n_lines > 0). Les échecs
  sont marqués `.quality_failed` et non checkpointés, donc rejoués.
- **Timeouts chaos** : 60 s apply / 30 s delete, fallback `--ignore-not-found`
  pour éviter qu'un delete bloqué ne fige la campagne.

```bash
python -m scripts.record_episode \
    --config configs/collection.yaml \
    --base-config configs/default.yaml \
    --endpoint-mode nodeport       # ou local-portforward / in-cluster
```

Sortie : `data/raw/episode_<scenario>_<rep>_<ts>/` contenant
`episode.json`, `manifest.json`, `prometheus_range.json.gz`,
`jaeger_spans.json.gz`, `loki_logs.json.gz`.

Contrôle rapide de la complétude (lit uniquement les manifests, pas de
gunzip) :

```bash
python -m scripts.validate_raw --raw-root data/raw
python -m scripts.validate_raw --episode data/raw/episode_crash_000_... --strict
```

### Phase 2: build_features

Rejouable à volonté, hors cluster. Construit `S(t) ∈ ℝ^{N×17}`,
`A(t) ∈ ℝ^{N×N×3}` et `labels.parquet` à partir des dumps bruts via les
extracteurs fichier (`src/telemetry/extractors/`) qui réutilisent la logique
des collecteurs online.

```bash
python -m scripts.build_features \
    --raw-root data/raw \
    --base-config configs/default.yaml \
    --config configs/collection.yaml \
    --feature-set v1 \
    --grid-step-s 30 \
    --trace-window-s 120
```

Sortie : `data/features/v1/<episode_id>/{signal.npz,signal_mask.npz,adjacency.npz,labels.parquet,services.json,graph_stats.csv,metadata.json,feature_provenance.json}`

### Phase 3: assemble_dataset

Applique les filtres qualité, vérifie la stabilité de l'ensemble V des
services, puis produit un split **strictement temporel** (train/val/test) des
épisodes.

```bash
python -m scripts.assemble_dataset \
    --features-root data/features/v1 \
    --output data/datasets/ewat_v1 \
    --train-ratio 0.70 \
    --val-ratio   0.15
```

Sortie : `data/datasets/ewat_v1/{episodes/,index.parquet,split.json,services.json,summary.csv,dataset.json}`

### Validation / quality gates

```bash
# Un épisode feature-isé
python -m scripts.validate_dataset --episode data/features/v1/<episode_id>

# Tous les épisodes d'un feature-set
python -m scripts.validate_dataset --features-root data/features/v1

# Un dataset assemblé
python -m scripts.validate_dataset --dataset data/datasets/ewat_v1 --strict
```

## Scénarios

Définis dans `k8s/chaos-mesh/registry.yaml` et `configs/collection.yaml` :

- **θ_drift (benign)** : `drift_scale_up`, `drift_rolling_deploy`,
  `drift_config_change`, `drift_traffic_ramp`
- **θ_anomaly, hard** : `crash`, `oom`, `network_loss`
- **θ_anomaly, gray** : `intermittent_error`, `fail_slow_latency`, `fail_slow_cpu`
- **θ_anomaly, contention** : `cpu_starvation`, `memory_pressure`,
  `noisy_neighbor`, `resource_leak`
- **θ_{drift ∩ anomaly}** : `faulty_deploy_overlap`

Les scénarios `drift_*` ne sont **pas** des pannes : ils injectent un
décalage de distribution bénin (scaling, rolling deploy, rampe de trafic) et
servent à calibrer ε_drift (étape 0 MMD-RFF) et à falsifier H2.

## État actuel

- Pipeline 3-phase opérationnel, extracteurs offline séparés des collecteurs online.
- Campagne de validation (2 rep × 14 scénarios = 28 épisodes) collectée
  dans `data/raw_new/` ; les dumps Jaeger y montrent la dégradation SPDY
  qui a motivé la bascule NodePort + port-forwards renouvelés.
- Tests unitaires pour collecteurs, signal builder, validation dataset.
- Scripts chaos complets (contention, gray, drift, systemic, drift∩anomaly).

Détail des évolutions et des décisions de conception : [`docs/evolution.md`](docs/evolution.md).

## EWAT v5: collecte Train Ticket (prête au lancement)

À partir de v5, la collecte bascule sur **Train Ticket** (FudanSELab, 41 microservices
Spring Cloud) au lieu d'Online Boutique, système plus riche, base publique, bugs réels
documentés (F1-F22). Tout est dans `v5/` (loadgen, chaos, collect, deploy). Schéma
**S(t) ∈ ℝ^{T×41×18}** (dataset publié en v5.1 ; le builder produit v5.2, seul M[9]
diffère, cf. [`docs/COLLECTE.md`](docs/COLLECTE.md) §2). Runbook complet :
[`v5/LAUNCH.md`](v5/LAUNCH.md).

Trois namespaces (`tt`, `tt-b`, `tt-c`) = 3 runners parallèles (~720 ép, **~7-9 j**). Contrainte
= RAM (workers ~80-87 %, garde-fou `--ram-ceiling`). Contexte kubectl **épinglé**
(`V5_KUBE_CONTEXT`, défaut `k8s-research-cluster`) avec préflight bloquant. Collecte **via NodePort,
zéro port-forward** (Prometheus :32700, Loki :32701, Jaeger :32688/90/92). Runbook : `v5/LAUNCH.md`.

```bash
# 0. Pré-vol
kubectl config current-context                          # k8s-research-cluster (sinon export V5_KUBE_CONTEXT=...)
kubectl apply -f v5/deploy/monitoring_nodeports.yaml    # NodePort Prometheus+Loki (une fois)
for ns in tt tt-b tt-c; do kubectl get pods -n $ns --no-headers | grep -c 1/1; done  # 64 chacun
kubectl top nodes | awk '/workers/{print $1,$5}'        # RAM workers < ~85% au repos

# 1. COLLECTE: 3 runners en parallèle (3 terminaux/tmux), Phase 1 (dumps bruts)
cd v5
PYTHONPATH=../src python -m collect.run_campaign \
  --namespace tt   --address http://<CLUSTER_NODE_IP>:32677 \
  --rep-start 0  --rep-end 10 --reps 30 --pf-offset 0  \
  --out-root ../data/raw_v5 --users 12 --reset-every 10 --held-out-cap 28 --ram-ceiling 90
PYTHONPATH=../src python -m collect.run_campaign \
  --namespace tt-b --address http://<CLUSTER_NODE_IP>:32679 \
  --rep-start 10 --rep-end 20 --reps 30 --pf-offset 10 \
  --out-root ../data/raw_v5 --users 12 --reset-every 10 --held-out-cap 28 --ram-ceiling 90
PYTHONPATH=../src python -m collect.run_campaign \
  --namespace tt-c --address http://<CLUSTER_NODE_IP>:32681 \
  --rep-start 20 --rep-end 30 --reps 30 --pf-offset 20 \
  --out-root ../data/raw_v5 --users 12 --reset-every 10 --held-out-cap 28 --ram-ceiling 90
# reprise = relancer la même commande (idempotent via episode_meta.json)

# 2. BUILD offline (Phase 2): rejouable, en parallèle de la collecte
PYTHONPATH=../src python -m collect.build_features_v5 --raw-root ../data/raw_v5 --workers 4

# 3. ASSEMBLAGE + VALIDATION (Phase 3): collecte finie
cd ..
python scripts/validate_v5.py --features-root data/raw_v5
python -m scripts.assemble_dataset --features-root data/raw_v5 \
  --output data/datasets/ewat_v5 --stratified --train-ratio 0.7 --val-ratio 0.15
python scripts/enforce_heldout_v5.py --dataset data/datasets/ewat_v5
python scripts/validate_v5.py --dataset data/datasets/ewat_v5
```

## Reproduction soutenance (ewat_v3)

Prérequis : dataset `data/datasets/ewat_v3`, features `data/features/v3`.

### Pipeline complet (une commande)

```bash
python scripts/run_pipeline.py \
  --dataset data/datasets/ewat_v3 \
  --features-root data/features/v3 \
  --output experiments/thesis_run \
  --seed 42
```

Enchaîne encodeur → typage siamois → précurseurs → évaluation alertes (MLflow : `ewat_improvements`).

### Figures et tables pour le rapport

```bash
python -m scripts.export_thesis_figures
```

Produit ROC/PR, matrice de confusion clusters, heatmap scénario×cluster, et `docs/cluster_semantics.md`.
Figures LaTeX : `docs/rapport/figures/`.

### Évaluations complémentaires (après entraînement)

```bash
python -m experiments.h2_lookthrough.eval \
  --features-root data/features/v3 --typing-dir experiments/typing \
  --output experiments/h2_lookthrough

python -m experiments.verification.verify_h1_h3 \
  --typing-dir experiments/typing --encoder-dir experiments/encoder \
  --precursor-dir experiments/precursor --features-root data/features/v3 \
  --output experiments/verification
```

Protocole détaillé : [`docs/evaluation_protocol.md`](docs/evaluation_protocol.md).

### ewat_v4 (optionnel)

Runbook : [`docs/runbook_v4.md`](docs/runbook_v4.md).  
Retest H2 post-collecte : `bash scripts/dev/run_v4_retest.sh` (nécessite `data/datasets/ewat_v4`).

## Roadmap et limites connues

Limites détaillées, causes et pistes : [`docs/limitations.md`](docs/limitations.md).

- Sur RCAEval, les dérives sans gravité sont construites à partir des périodes normales ; le taux de fausses alertes vaut pour ces transformations, pas pour des déploiements réels.
- ewat n'est pas premier sur chaque mesure : ADWIN détecte plus de pannes sur RCAEval, N-Sigma et BARO alertent 10 s plus tôt, l'auto-encodeur de Merlion a moins de fausses alertes sur le jeu synthétique.
- Le typage est faible sur RCAEval (71,5 % des pannes détectées, 45 % sur `re2ss` et `re2tt`) et le modèle synthétique livré confond `cpu_starvation` et `disk_pressure`.
- Les fuites lentes restent les pannes synthétiques les plus tardives (médiane 315 s).
- ewat est supervisé : il lui faut des exemples de chaque panne et de chaque dérive, et un modèle par système. L'API de démonstration attend 6 services et 17 features.
- Hors périmètre de cette version : transfert entre systèmes, second jeu public (Nezha écarté, voir [`docs/benchmark.md`](docs/benchmark.md)), publication sur PyPI.
