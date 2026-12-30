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
