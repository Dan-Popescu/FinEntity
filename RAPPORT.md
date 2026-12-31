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

**Le principe.** Nous mettons de côté un **test**, qui ne sert qu'une fois, à la fin, pour mesurer le modèle choisi. Le reste sert aux expériences, avec une **validation croisée en 5 folds** : le reste est coupé en 5 parts ; on entraîne 5 fois, à chaque fois sur 4 parts, et on mesure sur la 5e. Chaque paragraphe hors test est ainsi mesuré une fois. Une seule petite part de validation donnerait un score qui dépend beaucoup du hasard des paragraphes qui y tombent.

**Garder les mêmes proportions.** Chaque paragraphe reçoit une étiquette : la liste des sentiments qu'il contient (« Positive », « Negative + Positive »…). Il y a 7 étiquettes possibles. Le tirage garde à peu près la même proportion de chaque étiquette dans chaque partie. Les deux paragraphes d'une copie restent ensemble.

**Le tirage.** Il est fait au hasard, avec une graine fixée à l'avance (42), pour pouvoir le refaire à l'identique.

**Résultat.**

| Partie | Paragraphes |
|---|---|
| Test | 194 (20 %) |
| Chaque fold de validation croisée | 154 ou 155 |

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

**Comment on le mesure.** Avec la validation croisée : pour chaque fold, le dictionnaire est construit sur les 4 autres folds, puis mesuré sur ce fold. Le test n'est pas utilisé.

**Résultat.**

| | Précision | Rappel | F1 |
|---|---|---|---|
| Les 5 folds ensemble (1 700 entités annotées) | 0,456 | 0,296 | **0,359** |

- Le calcul prend moins d'une seconde et ne coûte rien.
- D'un fold à l'autre, le F1 va de 0,300 à 0,453 : le score dépend beaucoup des paragraphes mesurés. C'est pourquoi nous regardons les 5 folds ensemble.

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

**Résultat.** 968 paragraphes, 47 391 mots : 2 101 `B-ENT`, 1 881 `I-ENT`, 43 409 `O`. Le dataset est enregistré dans `data/processed/ner.jsonl`, avec le même découpage (test et 5 folds).

### 4.2 La mesure : le F1 strict sur la position (notebook 3.2)

Une entité trouvée est **juste** si son début et sa fin sont exactement ceux d'une entité annotée. Le sentiment n'est pas regardé. C'est la règle du 3.1 de ce rapport, sans le sentiment.

**La référence.** Mesuré ainsi, en validation croisée, le dictionnaire du 3.2 de ce rapport obtient :

| | Précision | Rappel | F1 |
|---|---|---|---|
| Dictionnaire (5 folds ensemble) | 0,811 | 0,526 | **0,638** |

Quand il trouve un nom, il a souvent raison (précision 0,81), mais il rate presque la moitié des entités : celles absentes de l'entraînement.

### 4.3 Un modèle pré-entraîné : bert-base-cased (notebook 3.3)

**Le principe : le transfer learning.** BERT est un modèle qui a déjà lu une grande quantité de texte anglais : il sait reconnaître le rôle d'un mot d'après les mots qui l'entourent. On lui ajoute une dernière couche qui donne une étiquette (`B-ENT`, `I-ENT` ou `O`) à chaque mot, puis on l'entraîne sur nos paragraphes. La version `cased` distingue les majuscules : une majuscule aide à repérer un nom.

BERT découpe les mots rares en morceaux (« Huhtamaki » devient « Hu », « ##ht », « ##ama », « ##ki »). Seul le premier morceau de chaque mot est entraîné et lu, les autres sont ignorés.

**Pourquoi.** Le dictionnaire ne peut pas trouver un nom qu'il n'a jamais vu. BERT, lui, peut deviner d'après le contexte : dans « X shares rose 3% », X est presque sûrement une entreprise.

**Les réglages**, fixés à l'avance et non ajustés : 4 passes sur les données d'entraînement, taux d'apprentissage 3e-5, lots de 16 paragraphes, graine 42. Les ajuster sur les folds de validation croisée gonflerait un peu le score mesuré.

**La mesure.** Même validation croisée que le dictionnaire : pour chaque fold, un nouveau modèle est entraîné sur les 4 autres folds, puis mesuré sur ce fold. Le test n'est pas utilisé.

**Résultat.**

| Fold mesuré | Précision | Rappel | F1 |
|---|---|---|---|
| fold_1 | 0,936 | 0,945 | 0,940 |
| fold_2 | 0,957 | 0,963 | 0,960 |
| fold_3 | 0,914 | 0,965 | 0,939 |
| fold_4 | 0,911 | 0,934 | 0,922 |
| fold_5 | 0,945 | 0,985 | 0,964 |
| **Les 5 folds ensemble** | **0,932** | **0,958** | **0,945** |

| | Précision | Rappel | F1 |
|---|---|---|---|
| Dictionnaire | 0,811 | 0,526 | 0,638 |
| bert-base-cased | 0,932 | 0,958 | **0,945** |

- Le rappel passe de 0,53 à 0,96 : BERT trouve les entités qu'il n'a jamais vues.
- Le score varie peu d'un fold à l'autre (0,922 à 0,964), bien moins que celui du dictionnaire (0,579 à 0,713).
- **Coût :** environ 9 minutes d'entraînement par fold sur un processeur ordinaire (4 cœurs, sans carte graphique), 45 minutes pour les 5 folds. Les étiquettes prédites sont enregistrées dans `data/processed/ner_bert_cv_tags.json`, et le notebook les relit au lieu de tout réentraîner.

### 4.4 Les erreurs de BERT (notebook 3.4)

Sur les 1 700 entités annotées des 5 folds, il reste 152 erreurs, de trois types.

| Type | Nombre | Exemples |
|---|---|---|
| Entité en trop : trouvée, mais ne touche aucune entité annotée | 71 | Musk, Biden, Tokyo, Berlin, COVID, Black Friday |
| Mauvaises limites : touche une entité annotée, sans les mêmes début et fin | 48 | « Hargreaves » pour « Hargreaves Lansdown », « Google owner » pour « Google » |
| Entité ratée : aucune entité trouvée ne la touche | 33 | FAA, CONSOB, MUFG, Google, Twitter |

**Les entités en trop.** Le dataset n'annote que les entreprises, organisations et actifs financiers, pas les personnes, les lieux ou les événements. Le modèle a en partie appris « nom propre » au lieu de « entité financière » : il marque Musk, Tokyo ou COVID. Seules 8 des 71 portent un nom annoté ailleurs dans le dataset (OPEC, SEC, IBES…) : pour celles-là, c'est l'annotation qui est incohérente. Quelques erreurs sont des morceaux de « U.S. » : le point reçoit `I-ENT` sans `B-ENT` devant, et devient une entité à lui seul.

**Les mauvaises limites.** Le modèle coupe les noms longs (« Van » et « Phat Holdings Group » au lieu de « Van Thinh Phat Holdings Group ») ou ajoute un mot voisin. Une partie vient d'annotations hésitantes : « Brent crude » est annoté entier dans un paragraphe, « Brent » seul dans un autre.

**Les entités ratées.** Ce sont surtout des sigles (FAA, NSE, CONSOB, MUFG, GSK) et des entreprises citées en passant.

**Pistes d'amélioration**, à mesurer de la même façon :

- interdire les suites d'étiquettes impossibles (un `I-ENT` après un `O`), ce qui supprime les entités d'un seul signe de ponctuation ;
- essayer un modèle entraîné sur du texte financier ;
- pour la suite du projet : une entité en trop ne coûte peut-être pas cher si la tâche de sentiment lui donne « Neutral ». Il faudra le vérifier sur la tâche complète.

## 5. Deuxième tâche : le sentiment de chaque entité

**Le principe.** Un second modèle reçoit le paragraphe et **une** entité, et donne le sentiment de cette entité dans ce paragraphe. Dans la chaîne complète, le NER de la section 4 trouve les entités, puis ce modèle classe chacune d'elles.

### 5.1 Le dataset de classification (notebook 4.1)

Un exemple par entité : on entoure l'entité de deux nouveaux tokens, `[ENT]` et `[/ENT]`, et l'étiquette est son sentiment.

> Nearly all major `[ENT]` S&P 500 `[/ENT]` sectors are red, with materials… → Negative

Un paragraphe à trois entités donne trois exemples : le même texte, avec une entité marquée différente à chaque fois. C'est ce qui permet de donner des sentiments différents à deux entités d'une même phrase.

**Résultat.** 2 101 exemples : 1 118 neutres, 492 négatifs, 491 positifs. Ils sont enregistrés dans `data/processed/sentiment.jsonl`, avec le même découpage (test et 5 folds).

**Pourquoi on apprend sur les vraies entités.** Le classifieur s'entraîne sur les entités annotées, les seules dont on connaît le sentiment. Les entités trouvées par le NER ne servent qu'à l'utilisation et à la mesure de la chaîne complète.

### 5.2 Deux références (notebook 4.2)

Mesurées sur les vraies entités, en validation croisée :

- **toujours `Neutral`**, le sentiment le plus fréquent ;
- **le dictionnaire** : le sentiment le plus fréquent du nom dans les folds d'entraînement, `Neutral` si le nom n'y apparaît pas.

On mesure l'**accuracy** (la part d'entités bien classées) et le **F1 macro** (la moyenne des F1 des trois sentiments). Le F1 macro ne monte que si les trois sentiments sont bien reconnus : « toujours `Neutral` » a une accuracy de 0,53 mais un F1 macro de 0,23.

### 5.3 Le modèle : BERT, deux nouveaux tokens, des couches gelées et une tête de classification (notebook 4.3)

- **Les nouveaux tokens.** `[ENT]` et `[/ENT]` sont ajoutés au vocabulaire de bert-base-cased, comme tokens spéciaux, jamais coupés en morceaux.
- **La tête de classification.** Au-dessus de BERT, une couche donne une note à chacun des trois sentiments, à partir du token `[CLS]`, qui résume le paragraphe. Le sentiment retenu est celui qui a la plus haute note.
- **Les couches gelées.** BERT a 12 couches. Les 8 premières, qui portent la connaissance générale de la langue, sont figées. Les 4 dernières et la tête sont entraînées. Les embeddings des mots sont figés aussi, sauf ceux des deux nouveaux tokens : ils partent sans sens et doivent être appris. On vérifie sur un petit entraînement que la première couche ne bouge pas, que la dernière bouge, et que seules les lignes de `[ENT]` et `[/ENT]` changent dans le vocabulaire.

Au total, 27 % des paramètres sont entraînés (28,9 millions sur 108,3 millions).

**Pourquoi geler.** Avec 1 700 exemples d'entraînement par fold, entraîner tout BERT risque de lui faire oublier ce qu'il sait de la langue. Les premières couches, plus générales, servent telles quelles. Les dernières, plus proches de la tâche, s'adaptent.

**Les réglages**, fixés à l'avance et non ajustés : 8 couches gelées, 4 passes, taux d'apprentissage 5e-5, lots de 16, graine 42. Il n'y a pas de weight decay, car il réduirait aussi les lignes figées du vocabulaire.

**Coût :** 17 à 23 minutes d'entraînement par fold sur un processeur, environ 1 h 45 pour les 5 folds. Les sentiments prédits sont enregistrés dans `data/processed/sentiment_bert_cv_predictions.json`.

**Résultat de la classification seule** (vraies entités, validation croisée) :

| Méthode | Accuracy | F1 macro |
|---|---|---|
| Toujours `Neutral` | 0,534 | 0,232 |
| Dictionnaire | 0,555 | 0,420 |
| **BERT, 8 couches gelées** | **0,868** | **0,855** |

D'un fold à l'autre, l'accuracy de BERT va de 0,848 à 0,887.

Les confusions (lignes : vrai sentiment ; colonnes : sentiment prédit) :

| | Positive | Negative | Neutral |
|---|---|---|---|
| **Positive** | 334 | 14 | 55 |
| **Negative** | 25 | 328 | 37 |
| **Neutral** | 58 | 36 | 813 |

La plupart des erreurs se font avec `Neutral`. Positif et négatif sont rarement confondus (39 fois sur 793).

### 5.4 La chaîne complète : NER puis sentiment (notebook 4.4)

C'est la tâche du projet : on part du paragraphe seul, le NER trouve les entités, le classifieur leur donne un sentiment, et on mesure avec le F1 strict du 3.1 (début, fin et sentiment exacts). Pour chaque fold, le NER et le classifieur ont été entraînés sans ce fold.

| Méthode | Précision | Rappel | F1 |
|---|---|---|---|
| Dictionnaire (3.2) | 0,456 | 0,296 | 0,359 |
| NER BERT + toujours `Neutral` | 0,490 | 0,504 | 0,497 |
| **NER BERT + sentiment BERT** | **0,806** | **0,828** | **0,817** |

**Le résultat.** Le F1 de la tâche complète passe de 0,359 avec le dictionnaire à **0,817**.

**D'où viennent les erreurs.** Sur les 1 700 entités annotées, le NER en trouve 1 628 au bon endroit, et le classifieur donne le bon sentiment à 1 407 d'entre elles (86 %). Les erreurs de sentiment pèsent donc trois fois plus que celles du NER (221 contre 72).

**La faiblesse principale : les paragraphes aux sentiments mélangés (notebook 4.4).**

| Paragraphes | Entités | Accuracy | F1 macro |
|---|---|---|---|
| À un seul sentiment | 1 413 | 0,920 | 0,911 |
| À sentiments mélangés | 287 | 0,610 | 0,612 |

Quand toutes les entités d'un paragraphe ont le même sentiment, le classifieur a raison 92 fois sur 100. Quand elles diffèrent (« Apple monte, Intel baisse »), il n'a raison que 61 fois sur 100. Il lit donc en partie le ton général du paragraphe plutôt que ce qui est dit de l'entité marquée. Par exemple, dans « Macy's raised its annual profit forecast, easing worries after recent disappointments from `[ENT]` Walmart `[/ENT]` », il donne Positive à Walmart, qui est annoté Negative.

**Une explication probable.** La tête de classification part du token `[CLS]`, qui résume tout le paragraphe. L'entité marquée n'y pèse qu'indirectement.

**Pistes d'amélioration**, à mesurer de la même façon :

- faire partir la tête de classification du token `[ENT]`, placé sur l'entité, plutôt que de `[CLS]` ;
- comparer avec moins de couches gelées (4, ou aucune) pour voir ce que le gel apporte ;
- donner plus de poids aux paragraphes mélangés pendant l'entraînement.

## 6. Tout en un appel : la fonction `analyze` (notebook 5)

**Le principe.** La fonction `finentity.pipeline.analyze(texte, pipeline)` fait toute la tâche :

1. elle coupe le texte en mots et demande au NER les entités ;
2. elle marque chaque entité trouvée avec `[ENT]` … `[/ENT]` et demande son sentiment au classifieur ;
3. elle renvoie la liste des entités, chacune avec son nom, sa position (début et fin en caractères) et son sentiment.

**Les modèles définitifs.** Les deux modèles sont réentraînés avec les réglages mesurés en validation croisée, sur les 774 paragraphes hors test (les 5 folds réunis). Cela prend 36 minutes sur un processeur. Ils sont enregistrés dans `data/models/final/` en demi-précision (environ 200 Mo chacun, hors git), puis relus en pleine précision. Le test n'a toujours pas servi : il servira une seule fois, à la fin du projet, pour mesurer cette fonction.

**Un essai sur des phrases inventées**, qui ne viennent pas du dataset :

| Phrase | Résultat |
|---|---|
| Apple shares jumped 4% after strong iPhone sales, while Intel slumped on weak guidance. | Apple : Positive, iPhone : Positive, Intel : Negative |
| Brent crude <LCOc1> rose 2% to $85 a barrel as OPEC signalled further output cuts. | Brent crude : Positive, OPEC : Neutral |
| The Federal Reserve kept rates unchanged, and the S&P 500 ended the day flat. | Federal Reserve : Neutral, S&P 500 : Negative |

La première phrase, aux sentiments mélangés, est bien traitée. Deux erreurs apparaissent : « iPhone » est un produit, pas une entreprise (le NER confond encore nom propre et entité financière, comme au 4.4), et le S&P 500 « flat » devrait être neutre.

## 7. Évaluation des LLM (notebook 6)

### 7.1 Protocole d'évaluation (notebook 6.1 à 6.3)

On compare BERT à deux modèles utilisés via l'API, GPT-6 Luna et GPT-6.1 Terra, sans entraînement supplémentaire. Le F1 strict reste le même : une prédiction est correcte si le début, la fin et le sentiment sont exacts. Le F1 des positions permet de distinguer les problèmes de détection des erreurs de sentiment.

Les 774 paragraphes hors test servent à constituer trois ensembles disjoints. Deux paragraphes apparentés sont exclus de la réserve :

| Ensemble | Paragraphes | Rôle |
|---|---:|---|
| Développement | 40 | Cas variés et difficiles pour analyser les erreurs et ajuster les prompts |
| Comparaison | 200 | 40 paragraphes par fold, sélectionnés avec la graine 42, pour comparer les méthodes |
| Réserve d'exemples | 532 | Exemples disponibles pour one-shot, few-shot et dynamic few-shot |

Le développement combine 30 cas structurels et 10 cas sélectionnés pour leur difficulté sémantique. Les quasi-doublons entre ensembles sont exclus de la réserve d'exemples. Les 194 paragraphes du test final restent à part. BERT est comparé sur les mêmes paragraphes à partir de ses prédictions de validation croisée, produites sans entraînement sur le fold évalué.

Chaque requête et ses paramètres sont enregistrés avec sa réponse et les statistiques de l'API. Les résultats d'évaluation partageables excluent les métadonnées API brutes et permettent de relire les prédictions sans nouvelle requête ni clé API. On mesure le temps de réponse, les tokens d'entrée et de sortie (dont le raisonnement), le cache et le coût estimé.

### 7.2 Itérations zero-shot (notebook 6.3 à 6.12)

Le premier prompt demande au LLM d'identifier les entités, de calculer leurs positions et de déterminer leur sentiment. Les deux modèles sont testés avec un raisonnement low, sur les mêmes 40 paragraphes.

| Version | Modification | F1 strict Luna (%) | F1 strict Terra (%) |
|---|---|---:|---:|
| V1 | Prompt initial, plafond 1024 tokens | 30,53 | 68,35 |
| V1 | Plafond 8192 tokens | 34,96 | 63,03 |
| V2 | Exclusion des codes Reuters entre chevrons | 43,52 | 71,89 |
| V3 | Précision du calcul des indices | 37,38 | 81,08 |
| V4 | Calcul des positions par Python | 71,23 | 80,00 |
| V5 | Définition des entités annotées | 87,04 | 80,36 |
| V6 | Exclusion des suffixes possessifs grammaticaux | 86,76 | 80,18 |
| V7 | Règles de sentiment par occurrence | 81,65 | 80,70 |

**Plafond de sortie.** Avec 1024 tokens, Luna fournit neuf réponses incomplètes ; avec 8192, les deux modèles terminent toutes les requêtes. Le plafond plus élevé permet d'évaluer le modèle sur des réponses complètes.

**Règles d'annotation.** Les deux modèles produisent chacun 40 codes Reuters supplémentaires en V1 (8192 tokens). Par exemple, un code entre chevrons à côté d'un nom ne constitue pas une mention supplémentaire du dataset. V2 explique cette convention et supprime toutes ces erreurs.

**Localisation.** Les difficultés restent importantes avec Luna : 56 incohérences entre texte et indices en V3 malgré une consigne détaillée. En V4, le LLM renvoie le nom exact, son numéro d'occurrence à partir de 1 et le sentiment. Python retrouve les positions dans le texte original. Les 1 700 mentions annotées des cinq folds peuvent être représentées de cette manière (notebook 6.9). Ce changement élimine les incohérences texte/indices dans les deux modèles et améliore le F1 strict de Luna de 33,85 points. Le coût estimé de ses 40 requêtes passe de 0,01376 $ à 0,00525 $.

**Définition des entités.** La V5 remplace la formulation ouverte de V4 par les catégories du dataset. Les organisations citées comme sources ou autorités restent éligibles, même lorsqu'elles ne sont pas directement affectées par l'événement. Luna améliore son F1 strict de 15,81 points.

| Erreur | Luna V4 | Luna V5 | Terra V4 | Terra V5 |
|---|---:|---:|---:|---:|
| Positions supplémentaires valides | 19 | 11 | 17 | 18 |
| Mentions manquantes | 10 | 3 | 5 | 2 |
| Sentiments incorrects sur les positions correctes | 16 | 7 | 11 | 12 |
| Objets invalides | 2 | 0 | 0 | 0 |

Par exemple, dans un paragraphe où Reuters rapporte une information concernant Hyundai, Luna détecte uniquement Hyundai en V4. En V5, les deux entités sont détectées et les sentiments sont corrects (Hyundai : Negative, Reuters : Neutral). L'inclusion à tort d'activités financières génériques reste une difficulté.

**Limites des noms.** V6 précise que le suffixe possessif grammatical ne fait pas partie du nom. Luna renvoie ainsi Tesla au lieu de Tesla's. Le F1 global reste proche de V5 : la modification corrige cette erreur mais d'autres réponses changent. La variabilité du modèle empêche de conclure à partir d'une seule exécution sur un petit ensemble.

**Sentiment.** V7 demande d'attribuer le sentiment à chaque occurrence et de tenir compte des conséquences conditionnelles. Le cas du paiement de 94 millions de dollars par Amazon à iRobot est correctement classé par les deux modèles en V7, mais Luna commet davantage d'autres erreurs de sentiment. Son F1 strict baisse alors que le F1 des positions augmente. La clarification d'une règle n'améliore donc pas nécessairement toutes les prédictions.

Ces résultats servent à choisir les prochaines expériences, non à conclure sur la performance finale. La comparaison et le test restent réservés aux étapes suivantes.

### 7.3 Variabilité des réponses (notebook 6.13)

Le premier essai V5 obtenait 87,04 % de F1 strict contre 86,76 % pour V6, alors que V6 précisait les limites des noms. Cet écart est trop faible pour choisir sur une seule réponse par paragraphe. On répète alors deux fois chaque version sur Luna, avec les mêmes 40 paragraphes et paramètres, pour obtenir trois essais au total.

| Version | F1 essai 1 (%) | F1 essai 2 (%) | F1 essai 3 (%) | F1 moyen (%) | Écart-type (points) |
|---|---:|---:|---:|---:|---:|
| V5 | 87,04 | 82,95 | 77,42 | 82,47 | 4,83 |
| V6 | 86,76 | 88,07 | 88,07 | 87,63 | 0,76 |

Les 13 mentions annotées suivies d'un possessif grammatical sont correctement localisées 12, 7 et 7 fois sur les trois essais V5, contre 13 fois sur 13 à chaque essai V6. Par exemple, V5 renvoie parfois Carlyle's et Blackstone's comme noms complets, alors que V6 conserve Carlyle et Blackstone. La règle améliore donc la stabilité de la localisation sur ces cas.

La moyenne et la dispersion observées favorisent V6. Les deux versions dépassent le résultat V4 de 71,23 % sur chacun des essais observés, mais V4 n'a pas été répétée. Ces trois essais sur les 40 mêmes cas donnent une indication de stabilité, non une preuve statistique de généralisation. Les 160 nouvelles requêtes ont coûté environ 0,0204 $.

### 7.4 Vérification de la consigne de sentiment (notebook 6.14)

La régression observée en V7 pouvait provenir de la variabilité. On étend la comparaison V6/V7 à cinq essais indépendants sur Luna, avec les paramètres inchangés. Quatre essais existants sont réutilisés, six nouveaux sont exécutés.

| Version | F1 moyen (%) | Écart-type (points) | Minimum (%) | Maximum (%) | Erreurs de sentiment moyennes sur positions exactes |
|---|---:|---:|---:|---:|---:|
| V6 | 87,37 | 1,25 | 85,45 | 88,48 | 6,2 |
| V7 | 81,10 | 3,69 | 74,77 | 84,40 | 11,6 |

Le meilleur essai de V7 reste en dessous du moins bon de V6. La précision sur les conséquences conditionnelles corrige le paiement Amazon/iRobot dans les cinq essais V7. Cependant, elle conduit également à classer Negative et Positive les deux mentions hypothétiques de Robinhood, alors que le dataset attend Neutral. De même, le S&P 500 est donné Negative lors d'une description historique, alors que la référence est Neutral. L'article FinEntity décrit le processus d'annotation mais ne publie pas de règle explicite pour distinguer ces cas. Il peut exister des conventions implicites ou d'autres consignes non publiées.

On écarte V7 et conserve V6 comme base. Les modifications cumulatives exploratoires V5–V7 ont ainsi permis d'identifier une amélioration et une régression ; pour chaque modification suivante, on vérifie la performance avant de la cumuler avec une autre. Le résultat est limité aux 40 paragraphes de développement. Les 240 nouvelles requêtes coûtent environ 0,0333 $.


### 7.5 Clarification du périmètre des secteurs financiers (notebook 6.15)

La V6 demande d'inclure les noms des secteurs financiers. Cela pourrait expliquer certains ajouts de termes génériques tels que investment banking ou growth stocks. La V8 précise qu'un secteur ou une classe d'actifs doit désigner une entité financière distincte, et non simplement fournir un contexte financier. On modifie uniquement cette consigne et on compare cinq essais par version sur Luna, avec les mêmes 40 paragraphes et paramètres. Les cinq essais V6 sont repris du cache.

| Version | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Positions en trop | Positions manquantes | Sentiments incorrects |
|---|---:|---:|---:|---:|---:|---:|
| V6 | 87,37 | 1,25 | 93,09 | 11,6 | 3,0 | 6,2 |
| V8 | 84,01 | 2,40 | 93,25 | 11,2 | 3,2 | 10,0 |

Les compteurs sont des moyennes par essai. La détection elle-même change peu. Par exemple, investment banking (ou investment banking business) est encore ajouté à tort dans les cinq essais V8, comme energy sector et gaming market. Les erreurs de sentiment augmentent, bien que la nouvelle consigne concerne les entités. Le F1 strict moyen baisse de 3,36 points ; la V8 n'apporte donc pas de gain global observé et la V6 reste la référence de développement. Il s'agit d'une comparaison descriptive sur les 40 mêmes paragraphes, pas d'une mesure de généralisation. Les 200 nouvelles requêtes coûtent environ 0,0264 $.


### 7.6 Influence du niveau de raisonnement (notebook 6.16)

La V6 reste la référence zero-shot. On teste si un raisonnement plus élevé améliore ses résultats sans modifier le prompt ni les 40 paragraphes. La comparaison porte sur cinq essais Luna low et cinq essais medium ; les cinq essais low sont réutilisés.

| Niveau | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Sentiments incorrects moyens | Temps moyen / requête (s) | Coût estimé / 40 requêtes ($) |
|---|---:|---:|---:|---:|---:|---:|
| low | 87,37 | 1,25 | 93,09 | 6,2 | 1,79 | 0,005190 |
| medium | 86,22 | 1,52 | 93,21 | 7,6 | 2,07 | 0,006583 |

Avec medium, les tokens de raisonnement augmentent d'environ 49 % et le coût de 27 %. Pourtant, le F1 strict moyen baisse de 1,14 point. Tesla, annotée Positive dans un paragraphe mentionnant sa troisième place parmi les vendeurs de véhicules électriques en Chine, est classée Neutral dans cinq essais medium contre trois essais low. Le raisonnement supplémentaire ne résout pas nécessairement les conventions d'annotation implicites. Les scores des deux configurations se recouvrent ; on ne conclut pas à une supériorité générale de low, mais il constitue le meilleur compromis observé entre coût, latence et performance sur le développement. Les 200 nouvelles requêtes coûtent environ 0,0329 $.


### 7.7 One-shot avec un exemple représentatif (notebook 6.17)

À partir du prompt V6, on ajoute un exemple fixe issu de la réserve de 532 paragraphes, sans modifier les autres consignes. Un filtrage simple (3 à 7 mentions, plusieurs noms et au moins deux sentiments) retourne 21 candidats. Le paragraphe 96 est choisi car ses six annotations illustrent les trois sentiments, les références aux codes Reuters et les mentions neutres d'entreprises dont les résultats sont attendus. Les cinq essais one-shot sont comparés aux cinq essais zero-shot low sur les mêmes 40 paragraphes.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Temps moyen (s/requête) | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot | 87,37 | 1,25 | 93,09 | 11,6 | 3,0 | 6,2 | 1,79 | 0,005190 |
| One-shot | 83,20 | 2,54 | 93,53 | 8,8 | 4,4 | 11,0 | 1,36 | 0,005235 |

Le one-shot réduit les ajouts erronés mais augmente les omissions et surtout les erreurs de sentiment. Par exemple, UnitedHealth, annotée Neutral lors de la description d'une offre d'achat, est classée Positive dans les cinq essais one-shot alors que le zero-shot respecte la référence. À l'inverse, le paiement conditionnel Amazon/iRobot est généralement mieux classé. L'exemple unique n'apporte donc pas de gain global sur les 40 cas étudiés. Le coût reste proche du zero-shot car les tokens supplémentaires d'entrée sont compensés par une réduction des tokens de sortie et de raisonnement. Les 200 requêtes one-shot coûtent environ 0,0262 $.


### 7.8 Few-shot avec deux exemples fixes (notebook 6.18)

L'analyse du one-shot révèle une augmentation des sentiments incorrects sur les entités annotées Neutral (49 erreurs, contre 9 en zero-shot sur cinq essais). On conserve l'exemple 96 et ajoute le paragraphe 445, dans lequel les trois mentions liées à une offre d'achat et ses conditions sont Neutral. Le reste de la configuration est inchangé.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens |
|---|---:|---:|---:|---:|---:|---:|
| One-shot | 83,20 | 2,54 | 93,53 | 8,8 | 4,4 | 11,0 |
| Few-shot (2) | 85,09 | 2,55 | 94,85 | 8,2 | 2,8 | 10,4 |

Les erreurs sur les mentions réellement Neutral passent de 49 à 31. UnitedHealth et Amazon, lors d'une offre d'achat, sont classées correctement dans les cinq essais few-shot. Cependant, les mentions Positive/Negative prédites Neutral passent de 4 à 20. Ainsi, dans le cas du paiement conditionnel Amazon/iRobot, les deux entités non neutres sont classées Neutral dans tous les essais. L'exemple supplémentaire améliore donc certains cas ciblés mais ne résout pas toutes les conventions de sentiment. Le few-shot à deux exemples améliore le one-shot sans dépasser le zero-shot en F1 strict moyen. Les 200 réponses reçues coûtent environ 0,0281 $, latence moyenne 1,30 s par requête réussie. Une erreur HTTP 504 a interrompu le dernier essai ; la reprise du cache a permis de terminer les 38 réponses manquantes sans réexécuter les 162 déjà conservées.


### 7.9 Few-shot avec trois exemples fixes (notebook 6.19)

Le deuxième exemple a réduit les erreurs sur les mentions neutres, mais certaines situations défavorables ou favorables sont désormais classées Neutral. On ajoute le paragraphe 723, où UBS est mentionnée sans impact financier et Credit Suisse est annotée Negative en raison d'une perte attendue. Les deux exemples précédents, le prompt V6, Luna low, le plafond de tokens et les 40 paragraphes restent inchangés.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Few-shot (2) | 85,09 | 2,55 | 94,85 | 8,2 | 2,8 | 10,4 | 0,005628 |
| Few-shot (3) | 85,21 | 1,84 | 93,77 | 10,2 | 3,2 | 9,2 | 0,006181 |

Sur cinq essais, les vrais sentiments non neutres classés Neutral diminuent de 20 à 16. Le paiement conditionnel d'Amazon à iRobot est un peu mieux traité (8 erreurs sur 10 mentions non neutres contre 10/10), mais la seconde mention de Pemex, liée à un risque de baisse des prix et annotée Neutral, est désormais classée Negative cinq fois au lieu d'une. Le F1 strict ne gagne que 0,12 point, alors que les écarts-types dépassent 1,8 point et que le F1 positions diminue. Le coût augmente d'environ 10 % par rapport aux deux exemples ; les 200 réponses coûtent environ 0,0309 $, pour une latence moyenne de 1,38 s par requête. Le résultat n'établit pas de gain robuste en ajoutant un troisième exemple.



### 7.10 Few-shot avec six exemples fixes (notebook 6.20)

Les trois exemples précédents apportent un gain très faible par rapport aux deux exemples. On teste si un ensemble plus diversifié permet de mieux respecter les annotations. Trois nouvelles situations sont représentées : une décision de politique monétaire factuelle (124), une accusation judiciaire distinguant l'entreprise visée du régulateur et des autres entités mentionnées (762), et une entreprise répétée avec des sentiments opposés (770). Les exemples précédents, les instructions V6, Luna low et les 40 paragraphes restent inchangés.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Few-shot (3) | 85,21 | 1,84 | 93,77 | 10,2 | 3,2 | 9,2 | 0,006181 |
| Few-shot (6) | 83,19 | 2,65 | 94,46 | 8,2 | 3,4 | 12,0 | 0,003540 |

La détection reste performante mais le sentiment se dégrade : les erreurs sur les entités annotées Neutral passent de 29 à 44 sur cinq essais. Par exemple, Tesla est mieux classée, mais BYD Motor et SAIC-GM-Wuling, citées comme termes de comparaison et annotées Neutral, deviennent Positive quatre fois sur cinq chacune. Le gain de diversité n'a donc pas amélioré le score global dans ces conditions. Le cache de préfixe de l'API est désormais exploité : en moyenne 97,8 % des tokens d'entrée sont lus depuis ce cache, ce qui réduit le coût estimé malgré un prompt plus long. Les 200 réponses coûtent environ 0,0177 $, pour une latence moyenne de 1,40 s par requête.



### 7.11 Dynamic few-shot : TF-IDF (notebook 6.21)

La sélection d'exemples est rendue dynamique : pour chaque texte évalué, deux paragraphes annotés sont sélectionnés dans la réserve par similarité cosinus sur des vecteurs TF-IDF (mots et bigrammes, sans codes Reuters ni mots-outils anglais). Les textes évalués n'interviennent pas dans l'apprentissage du vocabulaire et leurs annotations ne sont pas utilisées. Les quasi-doublons connus et une paire de textes probablement liés au même article, repérée lors de l'inspection des premiers candidats, sont exclus. On conserve deux exemples afin de comparer avec le few-shot fixe, le prompt V6, Luna low et cinq répétitions sur les 40 paragraphes.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Sentiments incorrects moyens | Temps moyen (s/requête) | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot | 87,37 | 1,25 | 93,09 | 6,2 | 1,79 | 0,005190 |
| Few-shot fixe (2) | 85,09 | 2,55 | 94,85 | 10,4 | 1,30 | 0,005628 |
| Dynamic few-shot TF-IDF (2) | 83,41 | 1,74 | 94,10 | 11,4 | 1,32 | 0,004955 |

La sélection dynamique n'améliore pas le score sur le développement. Le TF-IDF peut privilégier la ressemblance lexicale : un paragraphe sur le classement des ventes de Tesla est rapproché d'un paragraphe sur les ventes d'un médicament, avec une formulation semblable (« best-selling »), mais une convention d'annotation différente. Les deux autres constructeurs du paragraphe Tesla, annotés Neutral, sont incorrectement classés Positive quatre fois sur cinq. L'adaptation par proximité lexicale ne garantit donc pas des exemples pertinents pour le sentiment de chaque entité. Les 200 réponses coûtent environ 0,0248 $ ; le cache de préfixe du fournisseur n'est pas utilisé sur ces requêtes aux prompts différents.



### 7.12 Dynamic few-shot : cinq exemples TF-IDF (notebook 6.22)

On augmente le nombre d'exemples récupérés de deux à cinq, sans changement de la méthode TF-IDF, du modèle Luna low, du prompt V6, des 40 paragraphes ou des exclusions. Les deux premiers exemples demeurent identiques. Cinq essais pour mesurer l'effet de la quantité d'exemples.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic TF-IDF (2) | 83,41 | 1,74 | 94,10 | 8,4 | 3,6 | 11,4 | 0,004955 |
| Dynamic TF-IDF (5) | 84,32 | 1,30 | 94,97 | 6,6 | 4,0 | 11,2 | 0,006195 |

Le score strict augmente de 0,91 point, notamment grâce à une réduction des entités supplémentaires ; le nombre d'erreurs de sentiment varie peu. Hyundai, annotée Negative lorsque l'entreprise est prise au dépourvu par une loi, est correctement classée cinq fois sur cinq contre aucune à deux exemples. Mais les deux entreprises d'une description d'offres, UnitedHealth et Amazon, toutes deux Neutral en référence, présentent cinq erreurs sur dix mentions contre aucune auparavant. Le gain est donc modeste et accompagné d'effets contradictoires. Les 200 réponses coûtent environ 0,0310 $, avec 1,20 s par requête en moyenne.


### 7.13 Dynamic few-shot : dix exemples TF-IDF (notebook 6.23)

On double le nombre d'exemples de cinq à dix. Les cinq premiers exemples sont identiques pour chaque paragraphe ; aucun autre paramètre, exclusion ou texte de développement ne change.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions moyen (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic TF-IDF (5) | 84,32 | 1,30 | 94,97 | 6,6 | 4,0 | 11,2 | 0,006195 |
| Dynamic TF-IDF (10) | 85,42 | 2,54 | 96,03 | 5,4 | 2,6 | 11,2 | 0,004681 |

Le F1 strict gagne 1,09 point par rapport à cinq exemples mais les erreurs de sentiment restent identiques en moyenne. La détection progresse, tandis que le score strict reste inférieur au zero-shot V6 (87,37 %). Par exemple, Citigroup, correctement classé Negative dans les cinq essais à cinq exemples, est classé Positive trois fois et Neutral une fois à dix exemples. Inversement Nvidia, annoté Neutral, est correctement classé trois fois à dix contre aucune à cinq. Les 200 réponses coûtent environ 0,0234 $ : la forte réutilisation des tokens d'entrée en cache dans les quatre répétitions suivantes réduit le coût malgré des prompts plus longs. Le coût du premier essai seul est 0,00999 $. La latence moyenne est de 1,23 s par requête. Le bénéfice modeste et variable reste principalement lié à la détection ; le test suivant change la méthode de sélection en conservant dix exemples.


### 7.14 Dynamic few-shot : comparaison sémantique BGE (notebook 6.24)

On conserve dix exemples, le prompt V6, Luna low, les exclusions et les 40 paragraphes ; les vecteurs TF-IDF sont remplacés par des embeddings issus de BGE-base-en-v1.5. Ce modèle anglophone présente un bon compromis entre poids (438 Mo) et résultats de recherche/similarité sur MTEB. Les exemples de référence et textes évalués sont encodés une seule fois ; les deux méthodes conservent la sélection par cosinus. Les listes de dix exemples partagent en moyenne 2,7 IDs.

| Stratégie | F1 strict (%) | Écart-type (points) | F1 positions (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Coût estimé ($/40 requêtes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dynamic TF-IDF (10) | 85,42 | 2,54 | 96,03 | 5,4 | 2,6 | 11,2 | 0,004681 |
| Dynamic BGE (10) | 87,52 | 1,63 | 96,86 | 4,2 | 2,4 | 9,8 | 0,004752 |
| Zero-shot V6 | 87,37 | 1,25 | 93,09 | 11,6 | 3,0 | 6,2 | 0,005190 |

BGE progresse de 2,10 points par rapport à TF-IDF, notamment en réduisant à la fois les erreurs de détection et celles de sentiment. Le F1 strict rejoint le zero-shot, sans preuve de supériorité (+0,15 point). Citigroup est mieux classé (quatre erreurs contre deux), tandis que Nvidia, annoté Neutral, devient Negative cinq fois au lieu de deux. Le modèle d'embedding ne garantit donc pas des exemples cohérents avec toutes les conventions de sentiment. La préparation des 572 embeddings et la sélection ont pris 45,25 s sur CPU, chargement du modèle compris. La latence LLM moyenne de 1,07 s par requête exclut cette préparation. Les 200 réponses coûtent environ 0,0238 $ avec réutilisation du cache fournisseur. Le prochain test pourra réduire le nombre d'exemples BGE à cinq pour mesurer l'effet de quantité.

### 7.15 Dynamic few-shot : influence du nombre d'exemples BGE-base (notebook 6.25–6.27)

Chaque sélection est recalculée indépendamment à partir de BGE-base-en-v1.5 et de la même réserve de 532 paragraphes. La comparaison porte sur les mêmes 40 paragraphes, le même prompt V6, Luna low et cinq répétitions par configuration. Les sélections obtenues sont bien emboîtées sur les 40 paragraphes : les cinq premiers exemples coïncident à 5 et 10, les dix premiers à 10 et 20.

| Exemples | F1 strict moyen (%) | Écart-type (points) | F1 positions (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Tokens d'entrée/40 | Coût estimé premier essai ($/40) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 86,23 | 3,08 | 95,60 | 5,2 | 4,0 | 9,8 | 36 482 | 0,00659 |
| 10 | 87,52 | 1,63 | 96,86 | 4,2 | 2,4 | 9,8 | 62 019 | 0,01040 |
| 20 | 86,39 | 2,49 | 96,55 | 4,0 | 3,2 | 10,6 | 111 525 | 0,01635 |

Les résultats forment une courbe dont le maximum observé est à dix exemples (+1,29 point par rapport à cinq, -1,13 point en passant de dix à vingt). Il ne s'agit pas d'une preuve de supériorité statistique : les écarts entre configurations sont modestes devant leur variabilité. Les cinq essais à dix exemples sont les plus stables. Vingt exemples augmentent les tokens d'entrée de 79,8 % par rapport à dix, sans gain de F1 strict. La comparaison avec le zero-shot V6 (87,37 %) reste à faire sur un ensemble indépendant. On retient dix exemples pour le dernier essai avec BGE-large, afin de mesurer l'effet du modèle d'embedding seul.

### 7.16 Dynamic few-shot : BGE-large contre BGE-base (notebook 6.28)

On conserve dix exemples, le prompt V6, Luna low, les exclusions, les 40 paragraphes et les cinq répétitions. La sélection est recalculée avec BGE-large-en-v1.5 (1,34 Go). Les deux modèles partagent en moyenne 5,58 exemples parmi dix.

| Sélection | F1 strict moyen (%) | Écart-type (points) | F1 positions (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens | Entités invalides moyennes |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-base | 87,52 | 1,63 | 96,86 | 4,2 | 2,4 | 9,8 | 0,0 |
| BGE-large | 84,84 | 1,92 | 96,48 | 4,0 | 2,8 | 12,2 | 0,6 |

BGE-large ne confirme pas une amélioration pour la tâche : -2,68 points de F1 strict, principalement en lien avec davantage d'erreurs de sentiment. Le nombre de confusions Neutral vers Positive ou Negative passe de 29 à 45 sur cinq répétitions. Par exemple, UBS (Neutral) est trois fois classée Positive avec Large, contre aucune avec Base. D'autres erreurs diminuent, mais le bilan global ne justifie pas le modèle plus lourd. La préparation des embeddings a pris 97,09 s contre 45,25 s lors du test Base à dix (temps observés incluant chargement et encodage, pas une mesure isolée de latence par paragraphe). Le coût LLM estimé des 200 réponses est de 0,02323 $ ; celui de Base était de 0,02376 $, dont une grande part de tokens d'entrée réutilisés en cache.

**Conclusion de l'optimisation du dynamic few-shot :** BGE-base avec dix exemples fournit le meilleur F1 strict moyen parmi les configurations dynamiques testées. La différence avec le zero-shot V6 sur le développement (+0,15 point) reste trop faible pour conclure à une supériorité. On retient cette configuration pour la première comparaison sur des paragraphes distincts de ceux utilisés pour ces décisions.

L'analyse des démonstrations récupérées soutient une interprétation importante : la similarité au niveau du paragraphe ne garantit pas la pertinence pour le sentiment d'une entité. Dans un exemple sur Sony, Nintendo et Nvidia, les trois entreprises sont détectables mais Nvidia est annotée Neutral. Les exemples BGE-base et BGE-large à dix ne comportent aucune annotation Neutral pour ce paragraphe cible (contrairement aux onze annotations Neutral retrouvées par TF-IDF à dix), et Nvidia est classée Negative cinq fois sur cinq avec BGE contre deux fois avec TF-IDF. Sur un autre paragraphe, le risque hypothétique de Pemex est annoté Neutral : aucune confusion de sentiment à cinq et dix exemples BGE-base, contre trois à vingt. Ces observations illustrent un risque de généralisation contextuelle inadaptée, non une causalité démontrée d'un exemple précis. Les proportions Neutral dans les démonstrations Base et Large sont pourtant presque identiques globalement (42,5 % et 42,6 %). Une piste de travail futur serait une recherche orientée vers le rôle et le sentiment des entités plutôt que vers la seule proximité textuelle.

### 7.17 Few-shot ciblé : portée du sentiment et quatre exemples fixes (notebook 6.29)

Les erreurs de sélection dynamique conduisent à une nouvelle hypothèse : préciser l'attribution du sentiment à l'occurrence elle-même et présenter des démonstrations qui illustrent les rôles de source et de comparaison. On conserve V6, on ajoute une unique consigne ciblée et quatre exemples de la réserve (96 généraliste, 804 source, 903 comparateur, 552 portée de la mention). L'expérience évalue la combinaison des changements, et non l'effet isolé de l'instruction ou des exemples. Luna low, 40 paragraphes et cinq répétitions inchangés.

| Stratégie | F1 strict moyen (%) | Écart-type (points) | F1 positions (%) | Ajouts moyens | Manques moyens | Sentiments incorrects moyens |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot V6 | 87,37 | 1,25 | 93,09 | 11,6 | 3,0 | 6,2 |
| Few-shot fixe (3) V6 | 85,21 | 1,84 | 93,77 | 10,2 | 3,2 | 9,2 |
| Dynamic BGE-base (10) V6 | 87,52 | 1,63 | 96,86 | 4,2 | 2,4 | 9,8 |
| Few-shot ciblé (4) V6 | 87,70 | 2,71 | 94,27 | 8,4 | 3,8 | 7,0 |

La variante ciblée améliore le F1 strict de 2,49 points par rapport à la meilleure configuration fixe précédente tout en réduisant les erreurs de sentiment. Le gain sur le zero-shot (+0,34 point) et sur le dynamic BGE (+0,18 point) reste trop faible devant la variabilité pour affirmer une supériorité. Nvidia (Neutral) est correctement détectée et classée quatre fois sur cinq, contre zéro avec BGE-base à dix. Dans le paragraphe consacré à l'offre Amazon/iRobot, les deux mentions dont le sentiment est respectivement Negative et Positive sont correctement détectées et classées quatre fois chacune, contre zéro avec BGE-base. En revanche la seconde occurrence de Freeport LNG, Neutral, est classée Positive cinq fois sur cinq ; les deux occurrences de Robinhood demeurent mal interprétées. Les 200 réponses coûtent environ 0,03234 $, avec une latence LLM de 1,27 s/requête ; aucune entité invalide, aucun JSON invalide ou incomplet.

Ce résultat justifie de retenir le few-shot ciblé pour représenter la stratégie fixe lors de la comparaison indépendante, sans poursuivre l'optimisation sur le développement. Le F1 positions plus élevé du dynamic BGE et le nombre d'erreurs de sentiment plus faible du zero-shot montrent que les stratégies ont des avantages différents.

### 7.18 Comparaison sur 200 paragraphes distincts (notebook 6.30)

Après la phase d'optimisation sur 40 paragraphes, les quatre configurations retenues sont évaluées sur les mêmes 200 paragraphes de comparaison (40 par fold, 469 occurrences de référence). La réserve des 532 paragraphes fournit les démonstrations ; aucun paragraphe de comparaison n'en fait partie. Le jeu de test final de 194 paragraphes reste à part. Les quatre stratégies utilisent GPT-6 Luna, raisonnement low, plafond de 8192 tokens et reconstruction Python des positions. Une seule exécution est réalisée par stratégie (800 requêtes). BERT utilise ses prédictions de validation croisée hors fold.

| Stratégie | Précision (%) | Rappel (%) | F1 strict (%) | F1 positions (%) | Ajouts valides | Manques | Sentiments incorrects |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERT (CV) | 81,37 | 83,80 | 82,56 | 94,12 | 35 | 21 | 55 |
| Zero-shot V6 | 75,58 | 90,41 | 82,33 | 89,32 | 100 | 9 | 36 |
| One-shot V6 | 78,89 | 90,83 | 84,44 | 90,39 | 84 | 13 | 30 |
| Few-shot ciblé (4) V6 | 80,15 | 90,41 | 84,97 | 91,18 | 74 | 14 | 31 |
| Dynamic few-shot BGE-base (10) V6 | **84,48** | **94,03** | **89,00** | 93,44 | 59 | 6 | 22 |

Le dynamic few-shot améliore le F1 strict de 6,67 points par rapport au zero-shot, de 4,03 points par rapport au few-shot ciblé et de 6,44 points par rapport à BERT. BERT détecte les positions avec une meilleure précision, mais le LLM dynamique retrouve davantage d'occurrences et commet moins d'erreurs de sentiment. Le passage de 424 à 441 occurrences strictement correctes par rapport au zero-shot s'accompagne de 41 ajouts valides en moins, de trois manques en moins et de 14 erreurs de sentiment en moins. Le zero-shot contient aussi une entité invalide ; aucun JSON invalide ou résultat incomplet n'est relevé.

Les exemples confirment les deux améliorations. Sur le paragraphe 943, BGE conserve le span complet « Nasdaq 100 futures » et « S&P 500 futures », au lieu du nom de l'indice seul en zero-shot. Sur le paragraphe 442, les quatre organisations sont correctement classées Neutral, alors que les trois autres configurations LLM donnent Positive. Le paragraphe 546 illustre la distinction entre la décision monétaire, la banque centrale citée (Neutral) et les activités qui ne sont pas annotées comme entités. À l'inverse, BGE peut mal interpréter des résultats financiers nuancés : sur le paragraphe 116, Walmart Inc est annoté Positive malgré les réserves sur la période des fêtes ; BGE prédit Negative, tandis que les autres stratégies donnent Positive.

Le coût estimé des 200 requêtes est respectivement 0,02297 $, 0,02456 $, 0,03096 $ et 0,04868 $. Pour BGE, la préparation des embeddings dure 34,85 s sur la machine de test et la latence moyenne des requêtes LLM est de 1,21 s (hors préparation), contre 1,37 s pour le zero-shot. Un seul passage permet de constater les écarts, sans mesurer la variabilité inter-exécutions. Un bootstrap apparié par paragraphe, 10 000 rééchantillonnages, donne pour l'écart BGE contre zero-shot un intervalle percentile à 95 % d'environ [+3,00 ; +10,66] points et contre few-shot ciblé [+0,84 ; +7,58] points ; ces intervalles sont conditionnels aux réponses observées.

Les sélections excluent les paires apparentées identifiées et les identifiants de paragraphe évalués. Toutefois, quatre cibles comportent une référence Reuters également présente dans un exemple dynamique sélectionné. Cela signale une proximité documentaire possible ; le corpus ne fournit pas d'identifiant d'article complet permettant d'assurer une séparation au niveau des articles. En excluant ces quatre cibles des cinq résultats (196 paragraphes, 461 occurrences), BGE atteint 89,03 %, contre 82,92 % en zero-shot, 85,08 % en one-shot, 85,63 % en few-shot ciblé et 82,69 % pour BERT. Le classement reste inchangé. Cette vérification ne garantit pas l'absence de toute autre proximité documentaire.

Le dynamic few-shot BGE-base à dix exemples est le candidat privilégié à ce stade. Les essais suivants vérifient le nombre de démonstrations et une dernière précision du prompt sur cet ensemble de comparaison ; le test final reste réservé.

### 7.19 Sensibilité du dynamic few-shot au nombre d'exemples sur 200 paragraphes (notebook 6.31)

On complète la comparaison avec BGE-base-en-v1.5 à cinq et vingt exemples, sur les mêmes 200 paragraphes. Même modèle LLM, prompt V6, méthode de sélection, réserve, exclusions et paramètres que pour dix exemples. Les deux sélections sont recalculées indépendamment ; la vérification a posteriori confirme pour les 200 cibles que les listes à cinq et dix exemples correspondent aux préfixes des listes à vingt. Le résultat à dix est réutilisé. Les deux nouveaux passages représentent 400 requêtes, sans échec, JSON invalide, entité invalide ou résultat incomplet.

| Exemples | Précision (%) | Rappel (%) | F1 strict (%) | F1 positions (%) | Ajouts | Manques | Sentiments incorrects | Tokens d'entrée | Coût estimé ($) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 82,51 | 92,54 | 87,24 | 92,46 | 66 | 9 | 26 | 176 337 | 0,03081 |
| 10 | 84,48 | 94,03 | 89,00 | 93,44 | 59 | 6 | 22 | 295 687 | 0,04868 |
| 20 | 83,17 | 92,75 | 87,70 | 92,94 | 62 | 8 | 26 | 531 425 | 0,07807 |

Le maximum observé à dix exemples confirme la tendance de la courbe sur 40 paragraphes. Dix exemples améliorent le F1 strict de 1,76 point par rapport à cinq, et de 1,30 point par rapport à vingt. Un bootstrap apparié par paragraphe (10 000 rééchantillonnages) donne des intervalles percentiles à 95 % de [-0,85 ; +4,83] et [-1,03 ; +3,85] points respectivement : les écarts internes aux trois configurations ne prouvent pas une supériorité statistique. Vingt exemples coûtent 60,4 % de plus que dix sur ces passages, avec 79,7 % de tokens d'entrée supplémentaires ; les prix dépendent des tokens et du cache du fournisseur.

Par exemple, deux mentions de Boeing (91) simplement citées à propos de la sécurité aérienne sont Neutral à dix exemples, mais Positive à cinq et vingt. Les quatre organisations citées au sujet de RE100 (442) sont Neutral à dix et vingt, Positive à cinq. À l'inverse, Walmart (116) ainsi que STOXX 600 et Credit Suisse (334) sont correctement classés à cinq et vingt, mais pas à dix. Les mêmes trois démonstrations Walmart partageant une référence Reuters sont présentes aux trois tailles : il n'est donc pas possible d'attribuer l'erreur de dix exemples à ces démonstrations seules. Ces cas confirment que la qualité de la sélection dépend du rôle des entités et de la composition du contexte, pas uniquement de sa longueur.

Les 200 paragraphes servent désormais aussi au choix du nombre d'exemples. BGE-base à dix exemples demeure le candidat privilégié : meilleur score observé et coût intermédiaire. Les 194 paragraphes du test final restent intacts.

### 7.20 Dernier essai : attribution explicite du sentiment (notebook 6.32)

La dernière expérience conserve les mêmes 200 paragraphes, les mêmes dix démonstrations BGE-base (ordre et contenu vérifiés), le même modèle et les mêmes paramètres. Seule une précision est ajoutée au prompt V6 : attribuer le sentiment à l'occurrence elle-même et classer une source ou un comparateur Neutral sauf si le texte exprime également un sentiment envers cette entité.

| Configuration | F1 strict (%) | F1 positions (%) | Ajouts | Manques | Sentiments incorrects | Coût estimé ($/200) |
|---|---:|---:|---:|---:|---:|---:|
| V6, BGE-base (10) | 89,00 | 93,44 | 59 | 6 | 22 | 0,04868 |
| V6 + attribution, BGE-base (10) | 87,09 | 91,89 | 71 | 10 | 24 | 0,05107 |

La consigne corrige effectivement Credit Suisse et STOXX 600 dans le paragraphe 334, et l'indice S&P 500 dans le paragraphe 585 : le sentiment exprimé envers l'entreprise ne concerne pas nécessairement les autres organisations citées. Cependant, Piper Sandler (paragraphe 121) devient Neutral alors que la référence attend Positive ; Snapchat (314) est omis et trois activités financières sont ajoutées à tort dans le paragraphe 546. Six mentions strictement correctes sont récupérées, douze sont perdues. La diminution de F1 strict de 1,91 point n'est pas statistiquement certaine (intervalle bootstrap apparié 95 % [-4,31 ; +0,31] points), mais aucune amélioration globale n'est constatée.

**Configuration retenue :** GPT-6 Luna, raisonnement low, plafond 8192, localisation Python, prompt V6 sans cette nouvelle consigne et BGE-base-en-v1.5 avec dix exemples dynamiques. On arrête l'optimisation. Les 200 paragraphes sont devenus un ensemble de sélection de configuration ; ils ne constituent donc pas le test final. Les 194 paragraphes réservés n'ont pas encore été évalués.
