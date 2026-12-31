# FinEntity : le sentiment de chaque entité dans une actualité financière

Le projet prend un paragraphe d'actualité financière en anglais. Il doit renvoyer chaque entité citée (entreprise, organisation, classe d'actifs) avec sa position dans le texte et son sentiment : positif, négatif ou neutre.

Le projet est construit étape par étape. Étapes faites : les données, trouver les entités (NER), puis donner un sentiment à chaque entité (F1 de la tâche complète : 0,817).

## Installation

Il faut [uv](https://docs.astral.sh/uv/). Dans le dossier du projet :

```bash
uv sync
```

## Lancer le notebook

```bash
uv run jupyter lab notebooks/finentity.ipynb
```

Le dataset est téléchargé depuis Hugging Face au premier lancement (version fixée).

## Évaluation des LLM

La section 6 du notebook utilise les résultats enregistrés dans
`data/processed/llm_results/`. Les appels API sont désactivés par défaut ;
les expériences déjà enregistrées sont reproductibles sans clé API.
Les modèles d'embedding BGE sont téléchargés au premier usage si nécessaire
avec les révisions fixées dans le notebook.

Pour lancer de nouvelles requêtes uniquement, définir `OPENAI_API_KEY` dans
le fichier local `.env` et activer `RUN_LLM_REQUESTS`. Les réponses déjà
enregistrées ne sont pas facturées de nouveau. Les réponses API brutes
sont conservées dans `data/processed/llm_runs/` (non versionné).
Pour mettre à jour les résultats partageables après une nouvelle expérience :

```bash
uv run python scripts/export_llm_results.py
```

L'export conserve les paramètres, les démonstrations, les prédictions, les
statistiques de tokens et les durées, sans les identifiants de requête,
les en-têtes HTTP ni les réponses API brutes.

## Vérifier la mise en forme du code

Le code suit les conventions Python (PEP 8, lignes de 88 caractères au plus), vérifiées par ruff :

```bash
uv run ruff format src notebooks
uv run ruff check src notebooks
```

## Organisation

| Emplacement | Contenu |
|---|---|
| `RAPPORT.md` | Le rapport, complété à chaque étape |
| `src/finentity/` | Le code |
| `notebooks/` | Le notebook des expériences |
| `data/raw/` | Le dataset d'origine, téléchargé (non versionné) |
| `data/processed/` | Le dataset nettoyé, le découpage (test, 5 folds), le dataset NER, le dataset de sentiment et les prédictions des modèles |
