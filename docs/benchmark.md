# Benchmark public : protocole, références, limites

Résultats : [`showcase/results/compare.md`](../showcase/results/compare.md)
(tables) et [`showcase/results/compare.json`](../showcase/results/compare.json)
(réglages retenus, détail par scénario).

## Reproduire

```bash
pip install ".[bench]" --extra-index-url https://download.pytorch.org/whl/cpu
ewat data rcaeval
ewat compare --suite all --seeds 0 1 2 --out compare_main.json
# ligne Merlion : environnement séparé, car salesforce-merlion impose numpy < 2
python -m venv .venv-merlion && .venv-merlion/bin/pip install ".[merlion]" \
  --extra-index-url https://download.pytorch.org/whl/cpu
.venv-merlion/bin/ewat compare --suite all --seeds 0 1 2 --methods merlion_ae --out compare_merlion.json
ewat compare --merge compare_main.json compare_merlion.json --drop-rows --out showcase/results/compare.json
python showcase/build_showcase_json.py
```

`--groups re1ob` limite à un groupe ; les sorties par groupe se fusionnent avec
`--merge`. Machine des résultats publiés : x86_64, 8 CPU threads, no GPU.

## Données

**RCAEval RE1 et RE2** (licence MIT, doi:10.6084/m9.figshare.31048672.v2).
L'archive est téléchargée depuis Figshare ; sa taille, son MD5 (celui publié
par Figshare) et son SHA-256 sont fixés dans `src/ewat/datasets/rcaeval.py` et
vérifiés avant toute lecture. Rien n'est versionné dans le dépôt. Les
métriques sont ramenées à un pas de 10 s et à 8 colonnes par service (`cpu,
mem, load, latency, latency50, error, diskio, socket`) ; une métrique absente
reste à NaN.

Ce qui est mesuré : les pannes. Chaque cas RCAEval (cpu, mem, disk, delay,
loss, et socket pour RE2) est utilisé tel quel, coupé à 72 pas avant et après
l'injection.

Ce qui est **construit** : les dérives sans gravité. RCAEval n'en contient
pas. Chaque épisode part de la période normale d'un cas (avant injection),
prolongée par son miroir, puis modifiée par une transformation documentée
dans `src/ewat/datasets/harmless.py` :

- `drift_diurnal_load` : oscillation lente de la charge de tous les services
  (amplitude 30 à 60 %), cpu, disque, sockets et erreurs suivent ;
- `drift_rolling_deploy` : les services redémarrent l'un après l'autre
  (mémoire à 55-70 % puis remontée en 4 pas, pic de cpu sur 2 pas, pic de
  latence sur 1 pas), puis se stabilisent à ±10 % de l'ancien niveau ;
- `drift_config_change` : palier sans transitoire sur 1 à 3 services
  (mémoire ±10-25 %, cpu ±10-20 %, sockets ±20-40 %).

Ces épisodes portent `params["constructed"] = True`. Le taux de fausses
alertes publié vaut donc pour ces transformations, pas pour des déploiements
réels.

**Synthétique** : générateur `ewat.synthetic`, 6 services × 17 métriques, pas
de 30 s, 4 dérives sans gravité et 6 pannes (`disk_pressure` et `packet_loss`
ajoutées à ce tour).

## Partition

RE1 : répétitions 1-2 entraînement, 3 dev, 4-5 held-out. RE2 : répétition 1
entraînement, 2 dev, 3 held-out. Synthétique : graines 10000+ entraînement,
20000+ dev, 0-49 held-out. Une méthode est ajustée par groupe (les services
diffèrent d'un groupe à l'autre).

| Suite | Entraînement | Dev | Held-out |
|---|---|---|---|
| `synthetic` | 600 | 200 | 500 |
| `re1ob` | 200 | 100 | 200 |
| `re1ss` | 200 | 100 | 200 |
| `re1tt` | 200 | 100 | 200 |
| `re2ob` | 120 | 120 | 120 |
| `re2ss` | 120 | 120 | 120 |
| `re2tt` | 120 | 120 | 120 |

## Règles communes

- Fenêtre de référence 10 pas, fenêtre courante 5 pas, même normalisation pour
  toutes les méthodes sauf N-Sigma et BARO, qui gardent leur propre règle.
- Un point de fonctionnement par méthode, choisi sur dev : seuil qui maximise
  (taux de détection - taux de fausses alertes). Pour ewat : `min_type_prob`
  dans (0,5 ; 0,7 ; 0,9) et `confirm_steps` dans (2 ; 3).
- Chaque référence est essayée avec et sans le plancher d'échelle d'ewat ; la
  variante la meilleure sur dev est gardée.
- Alerte avant le début de la panne : comptée comme fausse alerte, pas comme
  détection.
- Intervalles : bootstrap à 95 % sur les épisodes held-out ; les graines d'un
  même épisode sont rééchantillonnées ensemble. ewat, MMD seul, IForest et
  Merlion sont relancés pour chaque graine ; les autres références sont
  déterministes.

## Références

| Nom | Source | Score |
|---|---|---|
| MMD seul | ce dépôt | MMD² (RFF) entre référence et fenêtre courante, sans typage |
| KS | ce dépôt | statistique de Kolmogorov-Smirnov par série, moyenne sur les séries |
| ADWIN | river | ADWIN sur chaque série, à plusieurs `delta` |
| IForest, ECOD, COPOD | PyOD | score moyen sur la fenêtre courante, modèle ajusté sur les pas normaux |
| CUSUM | ce dépôt | somme cumulée bilatérale, maximum sur les séries |
| N-Sigma, BARO | réécrits d'après RCAEval | écart maximal à la fenêtre normale (moyenne/écart-type pour N-Sigma, médiane/IQR pour BARO) |
| AutoEncoder | Merlion 2.0.4 | score de reconstruction moyen sur la fenêtre courante |

N-Sigma et BARO sont réimplémentés à partir de la règle de score de RCAEval
(N-Sigma, et le RobustScorer de BARO) ; le paquet RCAEval n'est pas importé,
la partie BOCPD de BARO n'est pas reprise, et l'équivalence exacte avec le
code des auteurs n'a pas été vérifiée. CUSUM tient
lieu de détecteur de rupture.

## Changements de méthode et effet mesuré

Mesures avant gel, sur les épisodes dev, à 1 ou 3 graines.

| Changement | Mesure | Avant | Après | Décision |
|---|---|---|---|---|
| Seconde porte (écart moyen sur 3 pas) | synthétique, détection (3 graines avant, 1 après) | 90,6 % | 97,3 % | gardé |
| idem | synthétique, délai p90 | 540 s | 300 s | gardé |
| idem | synthétique, fuite lente : détection, délai médian | 68 %, 630 s | 96 %, 330 s | gardé |
| idem | synthétique, fausses alertes | 2,7 % | 4,5 % | coût, repris par la ligne suivante |
| Tendance sur 4 pas | synthétique, fausses alertes (graine 0) | 4,5 % | 1,5 % | gardé |
| idem | synthétique, type correct (graine 0) | 99,7 % | 81,0 % | coût accepté, signalé |
| Plancher d'échelle | `re2ss` dev, détection | 3,3 % | 83,3 % | gardé |
| idem | `re1ob` dev, détection | 40,0 % | 84,0 % | gardé |
| 2000 itérations au lieu de 800 | synthétique dev, détection - fausses alertes | 0,917 | 0,963 | gardé (synthétique) |
| idem | `re1ob` dev, détection - fausses alertes | 0,787 | 0,720 | annulé (RCAEval reste à 800) |
| Tendance sur 2 pas au lieu de 4 | synthétique, fausses alertes | 1,5 % | 2,0 % | annulé |
| Fenêtre de typage visible à 3 pas | synthétique, fausses alertes | 1,5 % | 3,0 % | annulé |

La tendance ne raccourcit pas le délai des fuites lentes (330 s avec ou
sans) ; ce gain vient de la seconde porte.

Fuite mémoire lente, modèle livré : 76 % détectées et 630 s de délai médian
au tour précédent ; valeurs actuelles dans le README.

## Sources écartées

- **Nezha** (MIT, Online Boutique et Train Ticket) : métriques à 60 s et une
  injection toutes les 8 minutes environ. Entre deux pannes il y a moins de
  pas que la fenêtre de référence (10 pas) ; le protocole ne s'applique pas
  sans le changer pour ce seul jeu. Aucun second jeu public n'est donc inclus.
- Les données du cluster interne du stage ne sont pas publiques et
  n'entrent dans aucun résultat de cette page.

## Limites

- Les dérives sans gravité de RCAEval sont construites.
- Le typage sur RCAEval est faible : 71,5 % des pannes détectées reçoivent le bon type (45 % sur `re2ss` et `re2tt`, entraînés sur une seule répétition par panne).
- `loss` (perte de paquets) est la panne RCAEval la moins détectée : 65 %.
- ewat est supervisé : il lui faut des exemples de chaque panne et de chaque
  dérive ; les références non supervisées n'en ont pas besoin.
- Un modèle par système : rien n'est transféré d'un groupe à l'autre.
