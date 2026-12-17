"""Test de fumée du notebook sur CPU, sans GPU.

Exécute toutes les cellules de code de ap6_fine_tuning_lora.ipynb avec un modèle Qwen2 minuscule
(quelques Mo, poids aléatoires) et des données synthétiques au même format que train.jsonl.
Les scores obtenus n'ont aucun sens : le but est de vérifier que chaque étape s'exécute
(évaluation, entraînement LoRA, sauvegarde, rechargement, fusion, rechargement du modèle fusionné).

    uv run python verifier_notebook.py
"""

import json
import os
import sys
import tempfile
from pathlib import Path

ICI = Path(__file__).resolve().parent
NOTEBOOK = ICI / "ap6_fine_tuning_lora.ipynb"
PETIT_MODELE = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
PETITE_REVISION = "edca82771e1fad8f0b7ce110ffe770c682043fec"

SYSTEME = (
    "Tu es un assistant de gestion de tâches. Classe la tâche et réponds uniquement avec un objet "
    "JSON. Champs : categorie (bug, reunion, autre), priorite (haute, basse), bloquant (true ou false)."
)
EXEMPLES = [
    ("Le site renvoie une erreur 500", "bug", "haute", True),
    ("Le bouton est mal aligné", "bug", "basse", False),
    ("Préparer la réunion de lundi", "reunion", "basse", False),
    ("Organiser le point d'équipe urgent", "reunion", "haute", True),
    ("Arroser les plantes", "autre", "basse", False),
    ("Commander des cartouches d'encre", "autre", "basse", False),
    ("La connexion échoue pour tous les clients", "bug", "haute", True),
    ("Planifier la rétrospective", "reunion", "basse", False),
    ("Le formulaire plante sur mobile", "bug", "haute", False),
    ("Réserver une salle", "reunion", "basse", False),
    ("Quel temps fait-il ?", "autre", "basse", False),
]


def ligne(tache, categorie, priorite, bloquant):
    attendu = {"categorie": categorie, "priorite": priorite, "bloquant": bloquant}
    return {
        "messages": [
            {"role": "system", "content": SYSTEME},
            {"role": "user", "content": tache},
            {"role": "assistant", "content": json.dumps(attendu, ensure_ascii=False)},
        ]
    }


def ecrire(chemin, exemples):
    with open(chemin, "w", encoding="utf-8") as f:
        for exemple in exemples:
            f.write(json.dumps(ligne(*exemple), ensure_ascii=False) + "\n")


def code_du_notebook():
    cellules = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    morceaux = []
    for cellule in cellules:
        if cellule["cell_type"] != "code":
            continue
        source = "".join(cellule["source"])
        lignes = [l for l in source.splitlines() if not l.lstrip().startswith(("%", "!"))]
        morceaux.append("\n".join(lignes))
    code = "\n\n".join(morceaux)
    remplacements = {
        'BASE = "Qwen/Qwen2.5-1.5B-Instruct"': f'BASE = "{PETIT_MODELE}"',
        'REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"': f'REVISION = "{PETITE_REVISION}"',
        "EPOCHS = 5": "EPOCHS = 2",
    }
    for avant, apres in remplacements.items():
        if avant not in code:
            sys.exit(f"ligne introuvable dans le notebook : {avant}")
        code = code.replace(avant, apres)
    return code


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows : caractères ✗, é…
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force le CPU
    code = code_du_notebook()
    # Sous Windows, les poids sauvegardés peuvent rester verrouillés : on ignore le nettoyage raté.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as dossier:
        os.chdir(dossier)
        os.makedirs("donnees")
        ecrire("donnees/train.jsonl", EXEMPLES[:8])
        ecrire("donnees/val.jsonl", EXEMPLES[8:])
        espace = {"__name__": "__main__"}
        exec(compile(code, str(NOTEBOOK), "exec"), espace)

        resultats = json.loads(Path("resultats/metriques.json").read_text(encoding="utf-8"))
        assert set(resultats["scores"]) == {"base", "lora", "fusionne"}
        assert Path("resultats/courbes_loss.png").exists()
        assert Path("sorties/adaptateur/adapter_model.safetensors").exists()
        assert Path("sorties/modele_fusionne/config.json").exists()
        assert len(resultats["entrainement"]["perte_validation_par_epoque"]) == 2
        print("\nOK : toutes les cellules se sont exécutées.")
        os.chdir(ICI)


if __name__ == "__main__":
    main()
