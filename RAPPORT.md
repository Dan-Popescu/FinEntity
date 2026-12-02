# FinEntity : le sentiment de chaque entité dans une actualité financière

Ce rapport suit le projet dans l'ordre des étapes. Pour chaque étape, il dit ce qui a été fait, pourquoi, et ce qui a été décidé. Chaque chiffre vient d'un calcul du notebook `notebooks/finentity.ipynb` ; la section du notebook est indiquée entre parenthèses.

## 1. Le sujet

**Entrée :** un paragraphe d'actualité financière en anglais.

**Sortie :** chaque entité citée (entreprise, organisation, indice boursier, matière première…), avec sa position dans le texte et son sentiment : positif, négatif ou neutre.

Le sentiment est donné pour chaque entité, pas pour le paragraphe entier : dans « Apple monte, Intel baisse », Apple est positif et Intel négatif.

## 2. Les données

### 2.1 Le fichier publié (notebook 1.1)

Nous utilisons le dataset FinEntity (Tang et al., EMNLP 2023), publié sur Hugging Face. Nous téléchargeons une version précise du fichier, qui ne change plus, pour que les résultats ne changent pas si le dataset est mis à jour.

Le fichier contient 979 paragraphes et 2 131 entités annotées : 1 130 neutres, 503 positives et 498 négatives. Pour chaque entité, il donne son nom, sa position dans le texte (son début et sa fin, comptés en caractères depuis le début du texte) et son sentiment.

### 2.2 Les problèmes du fichier et leurs corrections (notebook 1.2 à 1.5)

Avant de travailler, nous avons vérifié les annotations. Trois problèmes sont apparus.

| Problème | Ce qu'on a trouvé | Correction |
|---|---|---|
| Des positions fausses, dues à des caractères abîmés | Pour 70 entités sur 2 131, le texte à la position indiquée n'est pas le nom de l'entité : à la place de « Chevron », on lit « e Chevr ». La cause : dans 50 paragraphes, un problème d'encodage a transformé un caractère en deux caractères illisibles. L'apostrophe ’ et les guillemets “ ” sont devenus `��` (103 fois), le tiret – est devenu `�C` (12 fois). Le texte a donc un caractère de trop à ces endroits, ce qui décale les positions qui suivent. | On remplace `��` par une apostrophe et `�C` par un tiret. Les guillemets deviennent donc aussi des apostrophes ; aucun nom d'entité ne contient ces caractères. Après cette correction, toutes les positions sont justes. |
| Des paragraphes en double | 11 paragraphes apparaissent deux fois, avec les mêmes annotations. | On garde un seul exemplaire. |
| Des entités annotées deux fois | 2 entités sont annotées deux fois avec le même sentiment. « S&P 500 », dans un paragraphe, est annoté à la fois neutre et positif. | On garde une seule annotation. Pour « S&P 500 », les deux annotations se contredisent : nous gardons neutre, le sentiment qui n'affirme ni hausse ni baisse, plutôt que de trancher nous-mêmes. |

Le code de nettoyage s'arrête avec une erreur si une position reste fausse : aucune ne l'est.

### 2.3 Le dataset nettoyé (notebook 1.6)

Après nettoyage, il reste **968 paragraphes et 2 101 entités** : 1 118 neutres, 492 négatives et 491 positives.

Dans 127 paragraphes (13,1 %), les entités n'ont pas toutes le même sentiment. Ce sont les cas où un seul sentiment pour tout le paragraphe ne suffit pas.

Nous avons aussi vérifié trois cas qui poseraient problème plus tard : un paragraphe sans entité ; deux entités qui se chevauchent (un même mot ferait partie de deux entités) ; une entité qui commence ou finit au milieu d'un mot (le modèle découpe le texte en mots et ne pourrait pas la retrouver exactement). Aucun de ces cas n'apparaît.

**Choix : on garde les codes boursiers dans le texte.** Des paragraphes contiennent des codes comme `<AAPL.O>` après le nom d'une entreprise. Les textes à analyser, des dépêches d'agence financière, en contiendront aussi : le modèle doit donc savoir les lire.

### 2.4 Les copies d'un même texte (notebook 1.7)

**Le problème.** Si un même texte se trouve à la fois dans les données d'entraînement et dans le test, le modèle a déjà vu la réponse : son score sur le test serait trop haut.

**Ce que nous avons fait.** Pour chaque paire de paragraphes, nous calculons une note de ressemblance : parmi toutes les suites de 5 mots qui se suivent dans les deux paragraphes, la part présente dans les deux (0 : rien en commun, 1 : identiques). Une suite de 5 mots identiques apparaît rarement par hasard dans deux textes sans rapport. Les codes boursiers sont retirés pour ce calcul, sinon deux paragraphes sans rapport qui citent les mêmes entreprises se ressembleraient à cause des codes. Nous avons lu les 70 paires de note 0,05 ou plus : un nombre de paires qu'on peut lire à la main.

**Résultat.** 6 paires sont le même texte, par exemple deux versions d'une phrase sur Goldman Sachs dont l'une ajoute seulement « 2.33% ».

**Pourquoi la lecture, et pas un seuil sur la note.** Deux de ces copies ont une note basse (0,089 et 0,082), plus basse que celle de deux paragraphes différents qui citent trois mêmes entreprises (0,158). Aucun seuil ne sépare donc les copies des textes différents.

**Décision.** Au découpage, les deux paragraphes de chaque copie vont toujours dans la même partie.

**Limite.** Un même texte réécrit avec d'autres mots peut nous échapper. Les copies trouvées touchent 12 paragraphes sur 968 : leur effet sur le score reste faible.

### 2.5 Le découpage (notebook 1.8)

**Le principe.** Nous mettons de côté un **test**, qui ne sert qu'une fois, à la fin, pour mesurer le modèle choisi. Le reste sert aux expériences, avec une **validation croisée en 5 plis** : le reste est coupé en 5 parts ; on entraîne 5 fois, à chaque fois sur 4 parts, et on mesure sur la 5e. Chaque paragraphe hors test est ainsi mesuré une fois. Une seule petite part de validation donnerait un score qui dépend beaucoup du hasard des paragraphes qui y tombent.

**Garder les mêmes proportions.** Chaque paragraphe reçoit une étiquette : la liste des sentiments qu'il contient (« Positive », « Negative + Positive »…). Il y a 7 étiquettes possibles. Le tirage garde à peu près la même proportion de chaque étiquette dans chaque partie. Les deux paragraphes d'une copie restent ensemble.

**Le tirage.** Il est fait au hasard, avec une graine fixée à l'avance (42), pour pouvoir le refaire à l'identique.

**Résultat.**

| Partie | Paragraphes |
|---|---|
| Test | 194 (20 %) |
| Chaque pli de validation croisée | 154 ou 155 |

D'une partie à l'autre, la part de chaque étiquette varie de moins d'un point : par exemple, la part des paragraphes « Negative » va de 18,1 % à 18,7 %. Les 6 copies sont chacune restées dans une seule partie.

Le découpage est enregistré dans `data/processed/split.json`. Le test n'est plus regardé jusqu'à la fin du projet.

## 3. La mesure du score et une référence simple

### 3.1 La mesure : le F1 strict (notebook 2.1)

Une entité trouvée par un modèle est **juste** si son début, sa fin et son sentiment sont exactement ceux d'une entité annotée du même paragraphe. Un caractère de trop ou un mauvais sentiment, et elle est comptée fausse.

- **Précision** : parmi les entités trouvées, la part de justes.
- **Rappel** : parmi les entités annotées, la part retrouvée juste.
- **F1** = 2 × précision × rappel ÷ (précision + rappel). Il n'est élevé que si la précision et le rappel le sont tous les deux.

**Pourquoi cette mesure.** La tâche demande à la fois de trouver l'entité au bon endroit et de lui donner le bon sentiment : une entité n'est utile que si les deux sont justes.

Nous avons vérifié la mesure : elle donne 1 avec les réponses annotées elles-mêmes, et 0 si l'on ne trouve rien.

### 3.2 Une référence simple : le dictionnaire (notebook 2.2)

**Le principe.**

1. On relève dans les paragraphes d'entraînement chaque nom d'entité annoté, avec son sentiment le plus fréquent.
2. Dans un nouveau paragraphe, on cherche ces noms, mot entier, et on leur donne ce sentiment.

**Pourquoi.** C'est le point de comparaison de tous les modèles : un modèle qui ne fait pas mieux que ce dictionnaire n'apporte rien.

**Comment on le mesure.** Avec la validation croisée : pour chaque pli, le dictionnaire est construit sur les 4 autres plis, puis mesuré sur ce pli. Le test n'est pas utilisé.

**Résultat.**

| | Précision | Rappel | F1 |
|---|---|---|---|
| Les 5 plis ensemble (1 700 entités annotées) | 0,456 | 0,296 | **0,359** |

- Le calcul prend moins d'une seconde et ne coûte rien.
- D'un pli à l'autre, le F1 va de 0,300 à 0,453 : le score dépend beaucoup des paragraphes mesurés. C'est pourquoi nous regardons les 5 plis ensemble.

**Ses deux faiblesses.**

- Il ne trouve au bon endroit que 894 des 1 700 entités annotées : un nom absent des paragraphes d'entraînement lui échappe forcément.
- Parmi ces 894, seules 503 ont le bon sentiment : un même nom n'a pas toujours le même sentiment, il dépend de ce que dit le paragraphe.

**Conclusion.** Un bon modèle doit lire le paragraphe, et pas seulement reconnaître des noms.

## 4. Première tâche : trouver les entités (NER)

**Le choix.** Nous coupons le problème en deux tâches, faites l'une après l'autre :

1. **trouver les entités** dans le texte, sans leur sentiment (reconnaissance d'entités nommées, ou NER) ;
2. **donner un sentiment** à chaque entité trouvée (étape suivante du projet).

**Pourquoi.** Le dictionnaire montre que les deux tâches échouent pour des raisons différentes : il rate la moitié des entités (un nom jamais vu lui échappe) et, quand il les trouve, il se trompe souvent de sentiment. Séparer les deux permet de mesurer et d'améliorer chaque tâche à part, et de savoir d'où vient chaque erreur.

### 4.1 Le dataset NER (notebook 3.1)

**Le principe.** Chaque paragraphe est coupé en mots : une suite de lettres et de chiffres, ou un signe de ponctuation seul (« S&P 500 » donne « S », « & », « P », « 500 »). Chaque mot reçoit une étiquette :

| Étiquette | Sens |
|---|---|
| `B-ENT` | premier mot d'une entité |
| `I-ENT` | mot suivant d'une même entité |
| `O` | mot hors entité |

Par exemple, « Johnson & Johnson <JNJ.N> shares gained » devient `B-ENT I-ENT I-ENT O O O O O O O`.

C'est le format habituel des datasets de NER (celui de MultiNERD vu en cours). La position de chaque mot dans le texte est gardée : on peut ainsi revenir des étiquettes aux positions en caractères, et mesurer avec la même règle stricte qu'avant.

**Vérification.** Aucune entité ne commence ou ne finit au milieu d'un mot. En repartant des étiquettes, on retrouve exactement les 2 101 entités annotées (F1 = 1).

**Résultat.** 968 paragraphes, 47 391 mots : 2 101 `B-ENT`, 1 881 `I-ENT`, 43 409 `O`. Le dataset est enregistré dans `data/processed/ner.jsonl`, avec le même découpage (test et 5 plis).

### 4.2 La mesure : le F1 strict sur la position (notebook 3.2)

Une entité trouvée est **juste** si son début et sa fin sont exactement ceux d'une entité annotée. Le sentiment n'est pas regardé. C'est la règle du 3.1, sans le sentiment.

**La référence.** Mesuré ainsi, en validation croisée, le dictionnaire du 3.2 obtient :

| | Précision | Rappel | F1 |
|---|---|---|---|
| Dictionnaire (5 plis ensemble) | 0,811 | 0,526 | **0,638** |

Quand il trouve un nom, il a souvent raison (précision 0,81), mais il rate presque la moitié des entités : celles absentes de l'entraînement.
