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

Les résultats seront ajoutés après l'exécution réelle sur GPU.
