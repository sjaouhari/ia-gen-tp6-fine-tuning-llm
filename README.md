# Activité Pratique N° 6 — Fine-tuning LoRA d'un LLM

Adapter **`Qwen/Qwen2.5-1.5B-Instruct`** à une tâche de classification par fine-tuning supervisé (SFT)
avec **LoRA**. À partir d'une tâche décrite en texte libre, le modèle doit répondre uniquement par un
objet JSON :

```json
{"categorie": "bug", "priorite": "haute", "bloquant": true}
```

## Contenu

| Fichier | Rôle |
|---|---|
| [ap6_fine_tuning_lora.ipynb](ap6_fine_tuning_lora.ipynb) | le notebook complet, exécuté sur GPU T4 |
| [donnees/](donnees/) | `train.jsonl` (entraînement) et `val.jsonl` (évaluation avant et après), fournis avec l'énoncé |
| [resultats/](resultats/) | `metriques.json` (scores, réponses de chaque modèle, configuration) et `courbes_loss.png` |
| [verifier_notebook.py](verifier_notebook.py) | test de fumée : exécute tout le notebook sur CPU avec un modèle minuscule |

## Démarche

1. **Étape 1 — modèle de base.** Évaluation de `Qwen2.5-1.5B-Instruct` sur `val.jsonl`, avec la consigne
   système des données : c'est la référence.
2. **Étape 2 — fine-tuning SFT avec LoRA** sur `train.jsonl` (`trl.SFTTrainer`, format prompt /
   complétion : la perte ne porte que sur la réponse JSON).
3. Sauvegarde de l'adaptateur, rechargement **du modèle de base puis de l'adaptateur**
   (`PeftModel.from_pretrained`), évaluation avec les mêmes critères, comparaison.
4. **Fusion** de l'adaptateur (`merge_and_unload`), sauvegarde du modèle fusionné, rechargement sans PEFT
   et nouvelle évaluation (les scores doivent être identiques).

### Critères d'évaluation

| Critère | Définition |
|---|---|
| JSON valide | `json.loads` réussit sur la réponse brute (un bloc Markdown autour du JSON compte comme une erreur) |
| Exactitude par champ | catégorie, priorité, bloquant |
| Correspondance exacte | les trois champs justes en même temps |
| Champs en trop | clés en plus des trois attendues |
| Exacte (lecture tolérante) | même calcul après retrait d'un bloc Markdown : sépare les erreurs de format des erreurs de contenu |

Décodage glouton (`do_sample=False`) : résultats reproductibles, comparaison équitable.

### Choix

| Choix | Raison |
|---|---|
| LoRA `r=16`, `alpha=32`, dropout 0,05, `all-linear` | assez de capacité pour apprendre un format et des règles de classement |
| 5 époques, lr 2e-4, batch effectif 8, cosinus + 10 % d'échauffement | peu d'exemples : quelques passages suffisent |
| Pas de sélection du meilleur checkpoint | `val.jsonl` sert à l'évaluation finale ; s'en servir aussi pour choisir le checkpoint rendrait le score optimiste. La perte de validation est seulement suivie |
| Poids en float32, précision mixte float16 | la T4 ne gère pas le bfloat16 |
| Révision du modèle figée (`989aa79…`) | l'adaptateur ne vaut que sur exactement ce modèle de base |

## Exécution

Sur **Google Colab** (Exécution → Modifier le type d'exécution → GPU T4) ou **Kaggle** (GPU T4) :
ouvrir le notebook et tout exécuter. La cellule de la section 3 récupère `train.jsonl` et `val.jsonl`
dans `donnees/`, sinon depuis ce dépôt GitHub, sinon propose un import manuel. Durée : quelques minutes
(téléchargement du modèle compris).

Vérification locale sans GPU (environ 1 minute, modèle de quelques Mo, scores sans signification) :

```bash
uv sync
uv run python verifier_notebook.py
```

## Résultats

Exécution du 17/12/2026 sur Google Colab, GPU **Tesla T4** (torch 2.14.1+cu130, transformers 5.27.1,
peft 0.22.0, trl 1.20.0). Les chiffres ci-dessous sont recopiés des sorties du notebook et de
[resultats/metriques.json](resultats/metriques.json).

### Scores sur `val.jsonl` (7 exemples)

| Critère | Base | Fine-tuné (LoRA) | Fusionné |
|---|---:|---:|---:|
| JSON valide | 2/7 (29 %) | **7/7 (100 %)** | 7/7 (100 %) |
| Catégorie | 1/7 (14 %) | **6/7 (86 %)** | 6/7 (86 %) |
| Priorité | 2/7 (29 %) | **5/7 (71 %)** | 5/7 (71 %) |
| Bloquant | 1/7 (14 %) | **6/7 (86 %)** | 6/7 (86 %) |
| Correspondance exacte | 0/7 (0 %) | **4/7 (57 %)** | 4/7 (57 %) |
| Champs en trop | 1/7 (14 %) | **0/7 (0 %)** | 0/7 (0 %) |
| Exacte (lecture tolérante) | 1/7 (14 %) | **4/7 (57 %)** | 4/7 (57 %) |
| Temps de génération | 5,22 s / exemple | 1,80 s / exemple | 1,11 s / exemple |

Le modèle fusionné donne **exactement les mêmes réponses que le modèle LoRA (7/7)** : la fusion ne
change pas le comportement. Il est aussi plus rapide, puisqu'il n'y a plus de couches LoRA à traverser.
Le modèle de base est le plus lent parce qu'il écrit des réponses plus longues (bloc Markdown, champ
en plus).

### Entraînement

| | |
|---|---|
| Paramètres entraînés | 18 464 768 sur 1 562 179 072 (**1,18 %**) |
| Durée | 34 s, 15 pas d'optimisation (5 époques × 24 exemples, batch effectif 8) |
| Adaptateur sauvegardé | 73,9 Mo (`adapter_model.safetensors`) |
| Modèle fusionné | 6,19 Go (float32, fichiers de 1 Go) |

| Époque | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Perte de validation | 0,1416 | 0,0675 | **0,0457** | 0,0511 | 0,0496 |
| Perplexité | 1,15 | 1,07 | 1,05 | 1,05 | 1,05 |

![Courbes de perte](resultats/courbes_loss.png)

La perte de validation est au plus bas à l'époque 3, puis reste stable vers 0,05 pendant que la perte
d'entraînement continue de baisser : le modèle a fini d'apprendre, sans surapprentissage marqué. Comme
prévu, on garde la dernière époque sans choisir de checkpoint sur `val.jsonl`.

### Analyse

**Le format est entièrement corrigé.** La sortie du modèle de base n'est pas exploitable par un
programme : 5 réponses sur 7 sont entourées d'un bloc ` ```json `, et 4 sur 7 ajoutent un champ
`description`. Sur la question météo de la section 12, il invente même un objet `informations`. Après
fine-tuning, les 7 réponses sont des objets JSON nus avec exactement les trois clés attendues.

**Le contenu progresse nettement, sans être parfait.** Même en ignorant le format (lecture tolérante),
le modèle de base n'a qu'une réponse sur 7 entièrement juste. Il répond souvent `administratif` avec la
priorité `basse`, y compris pour un plantage d'application ou un serveur en panne. Le modèle adapté
trouve la bonne catégorie 6 fois sur 7. Les 3 erreurs restantes portent sur le contenu, pas sur le
format :

| Tâche | Réponse | Attendu |
|---|---|---|
| L'application plante au démarrage sur Android 14 | bug, **basse**, true | bug, haute, true |
| Un client demande un remboursement pour une commande arrivée endommagée | support_client, **moyenne**, **true** | support_client, haute, false |
| Quel est le meilleur restaurant près de la gare ? | **reunion**, basse, false | autre, basse, false |

Deux erreurs sur trois sous-estiment la priorité `haute`. Sur une tâche hors jeu de données (« Le
serveur de production ne répond plus depuis ce matin »), le modèle répond aussi `bug`, `basse` (section
12 du notebook). Ces erreurs suivent la composition du jeu d'entraînement : 7 exemples sur 24 en
priorité `haute`, 4 sur 24 bloquants et 2 sur 24 en catégorie `autre`.

**Limites.** Avec 7 exemples de validation, un exemple vaut 14 points : les pourcentages donnent une
tendance, pas une mesure précise. Pour aller plus loin, il faudrait surtout plus d'exemples urgents,
bloquants et hors sujet, et un jeu de test séparé de la validation. Entraîner plus longtemps
n'aiderait pas, puisque la perte de validation ne baisse plus après l'époque 3.
