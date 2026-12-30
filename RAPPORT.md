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
