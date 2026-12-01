# Tutoriel : ewat sur vos métriques (export Prometheus)

Durée : environ 10 minutes, sur CPU. Prérequis : un Prometheus joignable et
`pip install ewat` (aucun extra).

ewat lit un signal `(pas de temps, services, 8 métriques)` :
`cpu, mem, load, latency, latency50, error, diskio, socket`. Une métrique que
vous ne collectez pas peut manquer : sa colonne vaut NaN et elle est ignorée.

## 1. Écrire les requêtes

```bash
ewat export-prometheus --print-example > queries.json
```

Le fichier contient une requête PromQL par métrique. Chaque requête doit
renvoyer une série par service, distinguée par un label (`service` par
défaut, clé `label` du fichier). Adaptez les noms de métriques et de labels
à votre installation ; supprimez les lignes que vous n'avez pas.

## 2. Exporter une période normale

Choisissez une période sans incident, d'au moins 48 pas (24 minutes à 30 s) ;
quelques heures donnent plus d'épisodes d'entraînement.

```bash
ewat export-prometheus --url http://localhost:9090 --queries queries.json \
  --start 1764547200 --end 1764561600 --step 30 --out normal.npz
```

La commande affiche les services trouvés et les métriques sans données.

## 3. Entraîner

```bash
ewat --model my_model.pt fit --normal normal.npz
```

`fit` découpe la période normale en tranches et construit, pour chaque
tranche :

- trois dérives sans gravité (charge diurne, déploiement progressif,
  changement de configuration), avec les mêmes transformations que dans le
  benchmark public (`src/ewat/datasets/harmless.py`) ;
- quatre pannes types (`latency`, `error`, `cpu`, `mem_leak`), décrites dans
  `src/ewat/datasets/own.py`.

Ces épisodes sont construits : ils servent de point de départ. Un quart des
épisodes est mis de côté pour régler le seuil d'alerte ; la commande affiche
ce réglage.

Si vous avez des incidents enregistrés, exportez-les de la même façon et
passez-les à la place des pannes types :

```json
[{"file": "incident_2026_03_02.npz", "fault_step": 40, "type": "db_saturation"}]
```

```bash
ewat --model my_model.pt fit --normal normal.npz --incidents incidents.json
```

`fault_step` est le pas où l'incident commence dans le fichier ; `type` est
le nom que l'alerte affichera. Avec peu d'incidents par type, attendez-vous à
un typage peu fiable.

## 4. Rejouer une fenêtre récente

```bash
ewat export-prometheus --url http://localhost:9090 --queries queries.json \
  --start 1764633600 --end 1764637200 --step 30 --out recent.npz
ewat --model my_model.pt replay recent.npz --out steps.json
```

Sortie : les changements de régime (`normal`, `benign_drift`, `absorbed`, `suspect`,
`alert`), puis la première alerte avec son type, ou `no alert`. Les dix
premiers pas servent de référence et ne produisent pas de décision.
`steps.json` contient chaque pas (score MMD, seuil, type, probabilité).

En continu, relancez les deux commandes à intervalle fixe (cron) sur la
dernière heure.

## Limites

- Les pannes types sont construites ; la qualité sur vos incidents réels n'est
  mesurée que si vous en fournissez.
- Le modèle est lié à la liste de services de `normal.npz`. Si un service
  apparaît ou disparaît, refaites l'export et `fit`.
- `ewat serve` reste l'API de la démonstration synthétique (6 services,
  17 métriques) ; pour vos métriques, utilisez `replay` ou
  `EarlyWarningPipeline.load(...).run(signal)` en Python.

Ce parcours est testé de bout en bout contre un faux Prometheus dans
`tests/unit/datasets/test_own_cli.py`.
