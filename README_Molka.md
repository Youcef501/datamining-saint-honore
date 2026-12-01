# Saint-Honoré : analyse de la clientèle (data mining)

Projet de data mining sur la clientèle d'une maison de maroquinerie de luxe : 24 boutiques, 6 400 clients, dont un échantillon de **700 clients** analysé ici. La direction pose neuf questions (panier, valeur client, prochain achat, départs, appels, segmentation, anomalies) et attend, pour chacune, **un chiffre, une décision et ce qu'elle rapporte**.

Tout le code est en Python (pandas, scikit-learn, matplotlib), un notebook par question.

## Équipe et rôles

| Rôle | Partie | Notebook(s) | Livré aux autres |
|---|---|---|---|
| 1 (Youssef) | Audit, nettoyage, Q5 et Q6 | `00_audit_nettoyage`, `05_q5_churn`, `06_q6_appels` | Le fichier `clients_clean.csv` ; la liste des clients à appeler |
| 2 (Aziz) | Q3 et Q4 | `03_q3_prochain_achat`, `04_q4_fiabilite` | Le montant prévu du prochain achat ; les profils où la prévision est fiable |
| 3 (Sebastian) | Q1 et Q2 | `01_q1_panier`, `02_q2_valeur_client` | Le segment où le panier recule ; la définition de la valeur client |
| 4 (Lina) | Q7 et Q8 | `07_08_analyse` | Le groupe de chaque client ; l'action recommandée par groupe |
| 5 (Taha) | Q9 | `09_q9_anomalies` | La liste des dossiers suspects |
| 6 (Molka) | Synthèse, README, slides | `10_synthese` | La feuille de route finale |

## Structure du dépôt

```
data/raw/        fichiers bruts (jamais modifiés)
data/clean/      clients_clean.csv : le fichier nettoyé utilisé par tout le monde
data/results/    sorties de la synthèse (feuille de route, CA par groupe)
notebooks/       un notebook par question
docs/            résumés écrits détaillés (étape 0 + Q5-Q6, Q3-Q4, Q9)
slides/          graphiques et présentation
src/             (réservé)
```

## Installer et lancer

```bash
git clone https://github.com/Youcef501/datamining-saint-honore.git ~/Projets/datamining-saint-honore   # hors iCloud
cd ~/Projets/datamining-saint-honore
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Ordre : `00_audit_nettoyage` d'abord (il produit `data/clean/clients_clean.csv`), puis n'importe quelle question, puis `10_synthese` en dernier. Tous les notebooks lisent `data/clean/clients_clean.csv` et utilisent `random_state=42` : les résultats sont reproductibles (*Kernel → Restart Kernel and Run All Cells*).

## Règles de travail

`git pull` avant de travailler ; `git add`, `git commit -m "..."`, `git push` après. Chacun commite depuis son compte, souvent, avec un message clair. On ne modifie jamais le notebook d'un autre. `.venv/` et les fichiers personnels (`.DS_Store`) ne vont pas sur GitHub.

---

## Étape 0 : audit et nettoyage (`00_audit_nettoyage`)

**Ce qu'on a compris.** Les fichiers ne sont pas propres : il faut trouver les valeurs manquantes, les doublons, les valeurs impossibles et les unités piégées avant toute analyse, et justifier chaque correction.

**Méthode.** Audit colonne par colonne (types, valeurs manquantes, doublons, minimums et maximums, variantes d'écriture), vérification de cohérence entre colonnes (`montant_total_centimes = nb_achats_12m × panier_moyen_eur × 100`), audit du fichier boutiques et jointure clients ↔ boutiques.

**Décisions de nettoyage.** Le fichier brut contient 770 lignes.

| Problème | Décision | Justification |
|---|---|---|
| 70 lignes dupliquées à l'identique | Supprimées (**700 clients** restent) | Les garder compterait deux fois le même client dans le CA et les modèles. |
| 3 clients avec `nb_achats_12m = 0` mais un montant non nul | Corrigés à 2 | Montant total ÷ (panier × 100) = 2 pour les trois. |
| 3 paniers à exactement −200 € | Traités comme manquants, puis recalculés | Valeur impossible, identique 3 fois : code d'erreur du système. |
| 21 paniers manquants | Recalculés : montant total ÷ (nombre d'achats × 100) | La relation montant = achats × panier est vraie sur 673 / 679 lignes vérifiables. |
| `montant_total_centimes` en centimes | Converti en euros (`montant_total_eur`) | Tous les montants dans la même unité. |
| 21 cartes de fidélité manquantes | Catégorie « inconnue » | On ne sait pas si le client n'a pas de carte ou si l'information est perdue : on n'invente pas « aucune ». |
| `montant_prochain_achat_eur` renseigné pour tous, y compris les 412 non revenus | Conservé, signalé | Probablement un achat postérieur aux 6 mois. Information du futur, jamais utilisée comme variable explicative en Q5. |
| Valeurs très élevées (panier jusqu'à 12 685 €) | Conservées | Plausibles dans le luxe : elles relèvent de Q9, pas du nettoyage. |
| Fichier boutiques (24 boutiques) | Aucune correction | Aucune valeur manquante ni doublon ; chaque client est rattaché à une boutique existante. |

**Vérifications.** Après correction, la relation montant = achats × panier est vraie sur **700 / 700** lignes (673 avant), aucun `client_id` en double, **0 valeur manquante**.

**Résultat.** `data/clean/clients_clean.csv` : **700 clients, 18 colonnes**. Colonnes ajoutées : `ville`, `surface_m2`, `vendeurs`, `ouverte_depuis_mois`, `pays_boutique`.

**À savoir pour la suite.** Le « montant total » correspond aux 12 derniers mois, pas à un cumul depuis le début. Touriste = `pays_residence` différent de `pays_boutique` (78 % des clients). `est_revenu_6m` ne doit jamais être une variable explicative.

---

## Résultats par question

### Q1 : d'où vient la baisse du panier moyen ? (`01_q1_panier`)

**Ce qu'on a compris.** Les directeurs de boutique accusent les touristes, l'équipe digitale accuse le web. Il faut trancher et trouver le vrai segment en recul.

**Méthode.** On compare le prochain achat au panier moyen, en médiane et en moyenne (quelques paniers à 12 685 € tirent la moyenne), par profil géographique, canal, carte de fidélité et ancienneté.

**Pourquoi celle-là.** On teste d'abord les deux hypothèses de la direction avant d'en chercher une autre.

**Résultat.** Touristes (−23,3 %) et locaux (−22,4 %), boutique (−22,9 %) et en ligne (−23,8 %) baissent autant : ni l'un ni l'autre n'a raison. Le vrai segment : les clients **sans carte Or et de moins de 28 mois** (49 % des clients, 88,6 % en recul, −31,2 % en médiane). Les clients Carte Or progressent de +9,6 %.

**Recommandation.** Traiter en priorité le segment « sans carte Or, récent ». Dans la synthèse, il porte **77 % de la baisse** totale (361 000 € sur 470 000 € dans l'échantillon).

### Q2 : le montant cumulé suffit-il à mesurer la valeur d'un client ? (`02_q2_valeur_client`)

**Ce qu'on a compris.** La direction classe les clients par montant cumulé. Est-ce un bon indicateur de valeur ?

**Méthode.** Corrélations, puis K-Means à 4 groupes sur des variables standardisées (activité récente, fréquence, panier, ancienneté).

**Résultat.** Non. Dans le Top 20 % du cumul (≥ 10 884 €), **44 % des clients (62 sur 140) ne sont pas revenus depuis 6 mois** (« faux VIP »), et 18 clients récents et actifs en sont exclus (« VIP oubliés »).

**Recommandation.** Remplacer le tri sur le cumul par un score qui combine récence, fréquence et panier (RFM).

### Q3 : combien chaque client dépensera-t-il à son prochain achat ? (`03_q3_prochain_achat`)

**Ce qu'on a compris.** Pour préparer les invitations à la nouvelle collection, estimer, client par client, le montant de son prochain achat. C'est un problème de **régression**.

**Méthode.** Entraînement sur les 700 clients, 26 colonnes (9 variables numériques + 4 catégorielles encodées en 0/1). Validation croisée à 5 plis, métriques MAE (principale, lisible en €), RMSE et R². Comparaison d'une baseline (même valeur pour tous) et de 3 modèles.

**Pourquoi celle-là.**
- **Régression linéaire retenue** : meilleure erreur, la plus simple, et lisible. Ridge donne exactement le même résultat, donc les coefficients sont stables.
- **Random Forest écartée** : moins bonne en validation croisée et en surapprentissage (MAE 126 € sur les clients appris contre 339 € sur des nouveaux).
- **Tous les clients gardés** : aucun montant à 0 €, la cible est exploitable pour les 700.

**Vérifications.** Cible inspectée (asymétrique à droite : moyenne 1 972 € > médiane 1 692 €). Pas de fuite de données : `est_revenu_6m` et `client_id` exclus. Variables redondantes retirées (`boutique_principale`, `ville`). Contrôle du surapprentissage (score train vs validation croisée).

**Résultat.**

| Modèle | MAE CV | RMSE CV | R² CV |
|---|---|---|---|
| Baseline (médiane) | 791 € | 1 163 € | n.d. |
| **Régression linéaire** | **315 €** | 391 € | **0,88** |
| Ridge | 315 € | 391 € | 0,88 |
| Random Forest | 339 € | 431 € | 0,85 |

Le modèle divise l'erreur par 2,5 (−60 %). Variables les plus influentes : le panier moyen (de loin), la carte Or (≈ +886 € à profil égal) et le nombre d'achats.

**Recommandation.** Utiliser la prédiction pour classer les clients avant les invitations. Les clients Premium sans carte Or (49 %) sont une opportunité à saisir.

### Q4 : sur quels profils l'estimation est-elle fiable ? (`04_q4_fiabilite`)

**Ce qu'on a compris.** Avant d'inviter quelqu'un sur la base d'un chiffre, savoir pour quels clients la prédiction est fiable.

**Méthode.** Une prédiction hors échantillon par client (`cross_val_predict`, 5 plis), calcul de l'erreur en € et en %, comparée par tranche de dépense et par profil. Trois niveaux de confiance construits sur le **montant prédit**, la seule information dont dispose le marketing.

**Pourquoi celle-là.** `cross_val_predict` évite d'évaluer le modèle sur des clients déjà vus. L'erreur en % compte plus que l'erreur en € : 300 € d'erreur, c'est grave sur 900 €, négligeable sur 4 000 €.

**Vérifications.** MAE hors échantillon = 315 € (identique à Q3). Graphique vrai vs prédit : les points suivent la diagonale. `est_revenu_6m` utilisé seulement pour analyser les erreurs.

**Résultat.** 63 % des clients sont prédits à moins de 20 % près. L'erreur en € est stable, donc l'erreur en % baisse avec le montant : 32 % sur les plus petits acheteurs, 9 % sur les plus gros.

| Niveau (montant prédit) | Clients | Erreur typique | Erreur > 50 % | Part du CA à venir |
|---|---|---|---|---|
| A (≥ 2 300 €) | 169 | **8 %** | **0 %** | **42 %** (≈ 585 k€) |
| B (1 300 à 2 300 €) | 357 | 16 % | 9 % | 44 % |
| C (< 1 300 €) | 174 | 21 % | 14 % | 13 % |

**Recommandation.** Inviter en priorité les 169 clients du niveau A. Pour le niveau C, ne pas décider sur ce chiffre seul (avis du vendeur ou probabilité de retour de Q5).

### Q5 : qui va partir ? (`05_q5_churn`)

**Ce qu'on a compris.** Un client qui ne revient pas en six mois est perdu neuf fois sur dix. Il faut repérer à l'avance ceux qui risquent de ne pas revenir (`est_revenu_6m = non`). C'est une **classification binaire**.

**Méthode.** Comparaison revenus / partis variable par variable ; tests de Mann-Whitney (numériques) et du khi-deux (catégorielles), seuil 5 % ; 14 variables (dont `touriste` créée) ; découpage train 75 % / test 25 % stratifié ; régression logistique (pipeline `StandardScaler` + `LogisticRegression`) ; validation croisée à 5 plis ; comparaison avec un Random Forest (300 arbres).

**Pourquoi celle-là.**
- **Régression logistique** : cible binaire, probabilité de départ par client (nécessaire en Q6), coefficients interprétables.
- **Mann-Whitney** plutôt que Student : montants très dispersés.
- **Variables exclues** : `montant_prochain_achat_eur` (information du futur), `montant_total_eur` (= achats × panier, colinéarité), identifiants et variables à trop de catégories.
- **Pipeline** : la standardisation est apprise sur le train seulement.

**Vérifications.** Référence « toujours parti » : 59 % d'accuracy, le modèle fait 66 %. Validation croisée : AUC moyenne **0,627 (± 0,038)**, toujours au-dessus du hasard. Random Forest : 0,616 (± 0,050), donc pas de gain avec un modèle plus complexe.

**Résultat.**

| Variable | Revenus | Partis | p-value | Lien avec le départ |
|---|---|---|---|---|
| Nombre d'achats (12 mois) | 4,4 | 3,2 | < 0,001 | Oui, fort |
| Montant total (€) | 16 816 | 9 780 | < 0,001 | Oui, fort |
| Panier moyen (€) | 2 940 | 2 436 | 0,001 | Oui |
| Ancienneté (mois) | 34,1 | 28,5 | 0,003 | Oui |
| SAV, retours, carte, touriste | | | > 0,05 | Non |

Profils à risque : 1 seul achat dans l'année = **71 %** de départ ; moins d'1 an d'ancienneté = **68 %**. Les clients partis représentent **4,03 M€** de CA sur 12 mois, soit **45 % du total** (≈ **37 M€ par an** sur 6 400 clients, si l'échantillon est représentatif).

**Recommandation.** Surveiller en priorité les clients récents à 1 ou 2 achats ; revoir le programme de fidélité (la carte Or ne retient pas mieux que l'absence de carte) ; collecter la date du dernier achat.

### Q6 : à qui passer les 40 appels par boutique ? (`06_q6_appels`)

**Ce qu'on a compris.** Chaque boutique peut passer 40 appels par mois. La direction préfère rater quelques clients plutôt qu'appeler des clients qui seraient revenus de toute façon : on privilégie la **précision**.

**Méthode.**
1. Mise à l'échelle : 40 appels sur ≈ 267 clients par boutique = **15 %**, soit 4 à 6 appels par boutique dans l'échantillon, **116 au total**.
2. Probabilités honnêtes par `cross_val_predict` (AUC 0,626).
3. Classement par boutique avec quota de 15 %.
4. Trois règles comparées : risque de départ, perte attendue (probabilité × CA annuel), règle mixte (probabilité ≥ médiane, puis perte attendue).

**Pourquoi celle-là.** Pas de seuil à 0,5 (il signalerait 75 % des clients). Les clients les plus à risque sont aussi les plus petits : il faut arbitrer entre précision et chiffre d'affaires.

**Vérifications.** La précision plafonne autour de 70 % entre 10 % et 50 % de clients appelés (59 % au hasard). Classer boutique par boutique ne dégrade pas la liste (69,8 % de précision). Les écarts entre boutiques reposent sur 4 à 6 appels : non significatifs.

**Résultat.**

| Règle | Précision | CA des partants touchés (6 400 clients) |
|---|---|---|
| Au hasard | 59 % | n.d. |
| 1. Risque de départ | **70 %** | ≈ 3,0 M€ |
| **3. Mixte (retenue)** | **64 %** | **≈ 5,8 M€** |
| 2. Perte attendue | 47 % | ≈ 20,7 M€ |

**Recommandation.** Appliquer la règle mixte : elle respecte la demande de la direction et protège presque 2 fois plus de CA que la règle du risque seul. Si 1 client appelé sur 10 reste : ≈ 580 000 € sauvés par an (1,15 M€ à 2 sur 10). Ce sont des hypothèses : mesurer le vrai taux de rétention pendant 3 mois.

### Q7 : quels groupes de clients ? (`07_08_analyse`)

**Ce qu'on a compris.** Combien de types de clients existent réellement, et en quoi se distinguent-ils ?

**Méthode.** K-Means sur 5 variables standardisées (ancienneté, achats, panier, retours, SAV). Coude et silhouette comparés.

**Résultat.** 4 groupes : **premium** (95 clients, 9,4 achats, panier 6 414 €), **historiques** (179, 63 mois d'ancienneté), **sollicitant le SAV** (174, 1,3 demande), **occasionnels** (252).

**Point d'attention.** La silhouette est meilleure à 2 groupes (0,46) qu'à 4 (0,30). Le choix de 4 est justifié par l'usage commercial, pas par les chiffres.

### Q8 : quelle contribution au CA et quelle action par groupe ? (`07_08_analyse`)

**Résultat.** Les 95 clients premium (13,6 % des clients) portent **62,6 % du CA** (5,55 M€ sur 8,87 M€).

**Recommandation.** Avant-première (premium), invitation (historiques), relance (occasionnels), aucune action commerciale (SAV).

### Q9 : les achats qui ne ressemblent à rien de connu (`09_q9_anomalies`)

**Ce qu'on a compris.** La direction a repéré des volumes inhabituels, des retours en série, une fréquence anormale. Très gros clients, erreurs de saisie ou revente parallèle ? Combien de dossiers faire vérifier ? Aucun client n'est étiqueté : détection d'anomalies **non supervisée**.

**Méthode.** Une variable par symptôme, standardisées : `achats_par_mois`, `panier_moyen_eur`, `taux_retour`. DBSCAN avec minPts = 6, ε = 1,2 (au milieu de la plage stable 1,1 à 1,4). Les clients isolés et le petit groupe anormal sont qualifiés en trois familles par des règles simples.

**Pourquoi celle-là.** K-Means range chaque client dans un groupe et le nombre de suspects change avec k (14, 10 puis 8). DBSCAN ne demande pas le nombre de groupes et isole les clients qui ne ressemblent à personne. Des taux plutôt que des comptes : 3 retours sur 15 achats est normal, 3 sur 1 achat ne l'est pas.

**Vérifications.** Stable de ε = 1,1 à 1,4 (toujours 14 isolés + un groupe de 6). Ajouter les demandes SAV ne fait apparaître aucun nouveau suspect. Contrôle visuel sur les nuages de points.

**Résultat.** **20 dossiers (3 % des clients, 8 % du CA : 710 000 € sur 8,87 M€).**

| Famille | Dossiers | CA 12 mois | Ce que c'est |
|---|---|---|---|
| Fréquence anormale | 9 | 545 k€ | environ 10 achats à 6 000 €, tous avec une ancienneté de 1 mois |
| Erreur de saisie | 10 | 51 k€ | plus de retours que d'achats |
| Très gros client | 1 | 114 k€ | CT80672 : 9 achats à 12 685 € |

Le fichier compte **50 clients à 1 mois d'ancienneté contre 4 à 2 mois**, signe d'une valeur saisie par défaut.

**Recommandation.** **19 dossiers à faire vérifier, 1 client à choyer.** Vérifier la date d'ouverture des 9 comptes à fréquence anormale avant les invitations (545 000 € en jeu) ; faire corriger les 10 fiches où les retours dépassent les achats ; contrôler toutes les anciennetés à « 1 mois » ; inviter CT80672 aux avant-premières.

---

## Synthèse : la feuille de route (`10_synthese`)

**Ce qu'on a compris.** Transformer les résultats en feuille de route lisible par un directeur commercial : qui on invite, qui on rappelle, qui on laisse tranquille, et le chiffre d'affaires en jeu sur chaque groupe.

**Méthode.** Le notebook reconstitue les résultats des autres questions, **vérifie qu'ils correspondent aux chiffres annoncés** (`assert`), puis range chaque client dans **un seul groupe d'action**, selon une règle de priorité : vérifier, puis rappeler, puis le groupe de la Q7. Cela évite de compter deux fois le même CA.

**Pourquoi celle-là.** Un client peut être à la fois suspect (Q9), à rappeler (Q6) et premium (Q7). Sans règle de priorité, son CA serait compté plusieurs fois et les décisions se contrediraient (inviter un client dont la fiche est peut-être fausse).

**Vérifications.** Contrôles `assert` sur les chiffres de chaque question ; un client = un seul groupe ; somme des 700 clients = 100 % du CA.

**Résultat.** Chiffres de l'échantillon (700 clients), extrapolés à 6 400 en supposant l'échantillon représentatif.

| Groupe | Clients | Part du CA 12 mois | CA 12 mois (6 400) | Prochain achat prévu (6 400) | Décision |
|---|---|---|---|---|---|
| 1. À vérifier d'abord | 19 | 6,7 % | 5,4 M€ | 0,5 M€ | Contrôler la fiche avant toute invitation ou appel |
| 2. À rappeler | 112 | 10,9 % | 8,8 M€ | 2,0 M€ | Appel du vendeur ce mois-ci |
| 3. Avant-première | 78 | **53,5 %** | 43,4 M€ | 2,9 M€ | Avant-première, vendeur dédié |
| 4. Invitation | 169 | 12,0 % | 9,7 M€ | 2,3 M€ | Inviter à la collection |
| 5. Relance | 187 | 8,9 % | 7,2 M€ | 2,9 M€ | Campagne de réactivation |
| 6. Laisser tranquille | 135 | 8,1 % | 6,5 M€ | 2,0 M€ | Aucune sollicitation commerciale, suivi du SAV |

![Groupes d'action](slides/synthese_groupes_action.png)

**Recommandation.**
- **78 clients portent 54 % du CA** : les protéger passe avant tout le reste. Leur prévision est fiable (72 sur 78 en niveau A).
- **Les appels** : 112 clients, environ 5,5 M€ de CA annuel parmi ceux qui ne reviendraient pas. Si 10 % restent clients, **environ 546 000 € sauvés par an** (1,1 M€ à 20 %). Le taux de rétention est une hypothèse à mesurer en notant le résultat de chaque appel.
- **Les 19 dossiers à vérifier** pèsent 596 000 € de CA : on les contrôle avant d'envoyer la moindre invitation.
- **Le panier baisse surtout chez les clients sans carte Or de moins de 28 mois** : 49 % des clients, 77 % de la baisse.
- **8,1 M€ de prochain achat** sont à portée dans les groupes à inviter ou à relancer (sur un total de 12,6 M€).

Fichiers produits : `data/results/feuille_de_route_clients.csv` (un client par ligne : groupe, action, probabilité de départ, niveau de confiance) et `data/results/ca_par_groupe_action.csv`.

## Limites et points à connaître

- **Extrapolation** : 700 clients sur 6 400, supposés représentatifs.
- **Modèle de départ modeste** : AUC de 0,63. La liste d'appels fait mieux que le hasard (64 % contre 59 %), sans plus. Il manque la date du dernier achat.
- **Taux de rétention et de conversion inconnus** : les gains des appels sont un scénario ; pour les invitations, on donne le CA à portée, pas un gain.
- **Q7** : 4 groupes retenus alors que la silhouette préfère 2.
- **Liste d'appels de la synthèse (112)** : 4 clients de la liste Q6 (116) sont aussi des dossiers suspects ; ils sont vérifiés d'abord. C'est pourquoi les montants de la synthèse (≈ 5,5 M€ ; ≈ 546 000 €) sont légèrement inférieurs à ceux de Q6 (≈ 5,8 M€ ; ≈ 580 000 €).
- **Groupe « laisser tranquille »** : 36 clients du segment SAV sont dans la liste d'appels ; l'appel est un geste de relation client, pas une offre commerciale.
- **Données** : 10 fiches ont plus de retours que d'achats et ne sont pas corrigées dans le fichier propre (elles sont traitées comme dossiers suspects en Q9).
