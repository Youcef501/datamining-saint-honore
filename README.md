# Saint-Honoré : analyse de la clientèle (data mining)

Projet de data mining sur la clientèle d'une maison de luxe : 24 boutiques, 6 400 clients, dont un échantillon de **700 clients** analysé ici. La direction pose neuf questions (panier, valeur client, prochain achat, départs, appels, segmentation, anomalies) et attend, pour chacune, **un chiffre, une décision et ce qu'elle rapporte**.

Tout le code est en Python (pandas, scikit-learn, matplotlib), un notebook par question.

## Équipe et rôles

| Partie | Notebook(s) | Livré aux autres |
|---|---|---|
| Audit, nettoyage, Q5 et Q6 (Youssef) | `00_audit_nettoyage`, `05_q5_churn`, `06_q6_appels` | Le fichier `clients_clean.csv` ; la liste des clients à appeler |
| Q3 et Q4 (Aziz) | `03_q3_prochain_achat`, `04_q4_fiabilite` | Le montant prévu du prochain achat ; les profils où la prévision est fiable |
| Q1 et Q2 (Sebastian) | `01_q1_panier`, `02_q2_valeur_client` | Le segment où le panier recule ; la définition de la valeur client |
| Q7 et Q8 (Lina) | `07_08_analyse` | Le groupe de chaque client ; l'action recommandée par groupe |
| Q9 (Taha) | `09_q9_anomalies` | La liste des dossiers suspects |
| Synthèse, README, slides (Rôle 6) | `10_synthese` | La feuille de route finale |

## Structure du dépôt

```
data/raw/        fichiers bruts (jamais modifiés)
data/clean/      clients_clean.csv : le fichier nettoyé utilisé par tout le monde
data/results/    sorties de la synthèse (feuille de route, CA par groupe)
notebooks/       un notebook par question
docs/            résumé écrit des questions Q3-Q4 et Q9
slides/          graphiques et présentation
src/             (réservé)
```

## Installer et lancer

```bash
git clone <url-du-depot> ~/Projets/datamining-saint-honore   # hors iCloud
cd ~/Projets/datamining-saint-honore
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Ordre : `00_audit_nettoyage` d'abord (il produit `data/clean/clients_clean.csv`), puis n'importe quelle question, puis `10_synthese` en dernier. Tous les notebooks lisent `data/clean/clients_clean.csv` et utilisent `random_state=42` : les résultats sont reproductibles.

## Règles de travail

`git pull` avant de travailler ; `git add`, `git commit -m "..."`, `git push` après. Chacun commite depuis son compte, souvent, avec un message clair. On ne modifie jamais le notebook d'un autre. `.venv/` et les fichiers personnels (`.DS_Store`) ne vont pas sur GitHub.

## Étape 0 : audit et nettoyage (`00_audit_nettoyage`)

Le fichier brut contient 770 lignes. On corrige, dans cet ordre :

| Problème | Nombre | Traitement |
|---|---|---|
| Lignes en double | 70 | Supprimées (700 clients restent) |
| Montant total en **centimes** | toute la colonne | Converti en euros (`montant_total_eur`) |
| Nombre d'achats à 0 alors qu'un montant existe | 3 | Recalculé : montant ÷ panier |
| Panier à `-200` (code d'erreur) | 3 | Remplacé par une valeur manquante, puis recalculé |
| Panier manquant | 21 | Recalculé : montant ÷ nombre d'achats |
| Carte de fidélité manquante | 21 | Catégorie « inconnue » |
| Informations des boutiques | 24 boutiques | Jointure sur l'identifiant, ajout du pays de la boutique |

**Vérification** : après nettoyage, la relation `montant = achats × panier` est vraie pour les 700 clients (elle ne l'était que pour 673 avant), et il ne reste aucune valeur manquante.

Résultat : `data/clean/clients_clean.csv`, 700 lignes et 18 colonnes.

## Résultats par question

### Q1 : d'où vient la baisse du panier moyen ? (`01_q1_panier`)
- **Méthode** : on compare le prochain achat au panier moyen, en médiane et en moyenne (quelques paniers à 12 685 € tirent la moyenne), par profil géographique, canal, carte de fidélité et ancienneté.
- **Pourquoi** : les directeurs de boutique accusent les touristes, l'équipe digitale accuse le web. On teste les deux hypothèses avant d'en chercher une autre.
- **Résultat** : touristes (−23,3 %) et locaux (−22,4 %), boutique (−22,9 %) et en ligne (−23,8 %) baissent autant. Ni l'un ni l'autre n'a raison. Le vrai segment : les clients **sans carte Or et de moins de 28 mois** (49 % des clients, 88,6 % en recul, −31,2 % en médiane). Les clients Carte Or progressent de +9,6 %.
- **Recommandation** : traiter le segment « sans carte Or, récent » en priorité. Dans la synthèse, il porte **77 % de la baisse** totale (361 000 € sur 470 000 € dans l'échantillon).

### Q2 : le montant cumulé suffit-il à mesurer la valeur d'un client ? (`02_q2_valeur_client`)
- **Méthode** : corrélations, puis K-Means à 4 groupes sur des variables standardisées (activité récente, fréquence, panier, ancienneté).
- **Résultat** : non. Dans le Top 20 % du cumul (≥ 10 884 €), **44 % des clients (62 sur 140) ne sont pas revenus depuis 6 mois** (« faux VIP »), et 18 clients récents et actifs en sont exclus (« VIP oubliés »).
- **Recommandation** : remplacer le tri sur le cumul par un score qui combine récence, fréquence et panier (RFM).

### Q3 : combien chaque client dépensera-t-il à son prochain achat ? (`03_q3_prochain_achat`)
- **Méthode** : régression sur les 700 clients, validation croisée à 5 parties, comparée à une prédiction naïve (la médiane pour tous).
- **Pourquoi** : la régression linéaire est la plus simple et la plus précise. Une forêt aléatoire fait moins bien (339 € d'erreur) et sur-apprend (126 € d'erreur sur les clients connus). `est_revenu_6m` est exclu : c'est une information du futur.
- **Résultat** : erreur moyenne de **315 €** contre 791 € sans modèle (−60 %), R² = 0,88. Le panier moyen pèse le plus, puis la carte Or (≈ +886 €).
- **Recommandation** : utiliser le montant prévu pour classer les clients avant les invitations.

### Q4 : sur quels profils l'estimation est-elle fiable ? (`04_q4_fiabilite`)
- **Méthode** : prédiction hors échantillon pour chaque client, puis erreur en % par profil et par tranche de montant.
- **Résultat** : 63 % des clients sont prédits à moins de 20 % près. L'erreur en euros est stable, donc l'erreur en % baisse avec le montant : 32 % sur les petits acheteurs, 9 % sur les gros. Niveau A (prévu ≥ 2 300 €) : 169 clients, 8 % d'erreur, aucune erreur supérieure à 50 %.
- **Recommandation** : inviter d'abord les 169 clients du niveau A (42 % du CA des prochains achats). Sous 1 300 € (niveau C), ne pas décider sur ce chiffre seul.

### Q5 : qui va partir ? (`05_q5_churn`)
- **Méthode** : tests de Mann-Whitney (variables numériques) et du khi-deux (catégories), puis régression logistique comparée à une forêt aléatoire en validation croisée.
- **Pourquoi** : les deux modèles se valent (AUC 0,63 contre 0,62) ; on garde le plus simple et le plus explicable.
- **Résultat** : 59 % des clients ne reviennent pas dans les 6 mois, soit **45 % du CA** (4,03 M€ dans l'échantillon, environ 37 M€ sur 6 400 clients). Les signaux : peu d'achats (71 % de départs avec 1 seul achat) et faible ancienneté. Carte de fidélité, retours, SAV et statut de touriste n'ont aucun effet.
- **Recommandation** : surveiller les clients récents avec 1 ou 2 achats, revoir le programme de fidélité, collecter la date du dernier achat.

### Q6 : à qui passer les 40 appels par boutique ? (`06_q6_appels`)
- **Méthode** : probabilité de départ par validation croisée, puis trois règles de priorité comparées dans la limite de 15 % des clients de chaque boutique (116 appels).
- **Résultat** :

| Règle | Précision | CA des partants touchés (6 400 clients) |
|---|---|---|
| Au hasard | 59 % | — |
| Risque de départ | 70 % | ≈ 3,0 M€ |
| **Mixte (risque ≥ médiane, puis perte attendue)** | **64 %** | **≈ 5,8 M€** |
| Perte attendue | 47 % | ≈ 20,7 M€ |

- **Recommandation** : la règle mixte. Elle respecte la demande de la direction (ne pas appeler des clients qui reviendraient) et protège presque 2 fois plus de CA que la règle du risque seul.

### Q7 : quels groupes de clients ? (`07_08_analyse`)
- **Méthode** : K-Means sur 5 variables standardisées (ancienneté, achats, panier, retours, SAV). Coude et silhouette comparés.
- **Résultat** : 4 groupes : **premium** (95 clients, 9,4 achats, panier 6 414 €), **historiques** (179, 63 mois d'ancienneté), **sollicitant le SAV** (174, 1,3 demande), **occasionnels** (252).
- **Point d'attention** : la silhouette est meilleure à 2 groupes (0,46) qu'à 4 (0,30). Le choix de 4 est justifié par l'usage commercial, pas par les chiffres.

### Q8 : quelle contribution au CA et quelle action par groupe ? (`07_08_analyse`)
- **Résultat** : les 95 clients premium (13,6 % des clients) portent **62,6 % du CA** (5,55 M€ sur 8,87 M€). Actions : avant-première (premium), invitation (historiques), relance (occasionnels), aucune action commerciale (SAV).

### Q9 : les achats qui ne ressemblent à rien de connu (`09_q9_anomalies`)
- **Méthode** : DBSCAN sur 3 variables (achats par mois, panier moyen, taux de retour), ε = 1,2 choisi au milieu de la plage stable (1,1 à 1,4).
- **Pourquoi pas K-Means** : il range tout le monde dans un groupe, et le nombre de suspects change avec k (14, 10, puis 8).
- **Vérifications** : le résultat ne bouge pas quand ε varie, et l'ajout des demandes SAV ne fait apparaître aucun nouveau suspect.
- **Résultat** : **20 dossiers (3 % des clients, 8 % du CA : 710 000 €)** : 10 erreurs de saisie (plus de retours que d'achats), 9 fréquences anormales (environ 10 achats à 6 000 € pour une ancienneté de 1 mois), 1 très gros client (CT80672, 114 000 €).
- **Recommandation** : 19 dossiers à faire vérifier, 1 client à choyer. En priorité, contrôler la date d'ouverture des 9 comptes à fréquence anormale (545 000 € en jeu) : 50 clients ont une ancienneté de 1 mois contre 4 à 2 mois, signe d'une valeur saisie par défaut.

## Synthèse : la feuille de route (`10_synthese`)

Le notebook reconstitue les résultats des autres questions, **vérifie qu'ils correspondent aux chiffres annoncés** (`assert`), puis range chaque client dans **un seul groupe d'action**, selon une règle de priorité : vérifier, puis rappeler, puis le groupe de la Q7. Cela évite de compter deux fois le même CA.

Chiffres de l'échantillon (700 clients). L'extrapolation à 6 400 clients suppose l'échantillon représentatif.

| Groupe | Clients | Part du CA 12 mois | CA 12 mois (6 400) | Prochain achat prévu (6 400) | Décision |
|---|---|---|---|---|---|
| 1. À vérifier d'abord | 19 | 6,7 % | 5,4 M€ | 0,5 M€ | Contrôler la fiche avant toute invitation ou appel |
| 2. À rappeler | 112 | 10,9 % | 8,8 M€ | 2,0 M€ | Appel du vendeur ce mois-ci |
| 3. Avant-première | 78 | **53,5 %** | 43,4 M€ | 2,9 M€ | Avant-première, vendeur dédié |
| 4. Invitation | 169 | 12,0 % | 9,7 M€ | 2,3 M€ | Inviter à la collection |
| 5. Relance | 187 | 8,9 % | 7,2 M€ | 2,9 M€ | Campagne de réactivation |
| 6. Laisser tranquille | 135 | 8,1 % | 6,5 M€ | 2,0 M€ | Aucune sollicitation commerciale, suivi du SAV |

![Groupes d'action](slides/synthese_groupes_action.png)

**À retenir**
- **78 clients portent 54 % du CA** : les protéger passe avant tout le reste. Leur prévision est fiable (72 sur 78 en niveau A).
- **Les appels** : 112 clients, environ 5,5 M€ de CA annuel parmi ceux qui ne reviendraient pas. Si 10 % restent clients, **environ 546 000 € sauvés par an** (1,1 M€ à 20 %). Le taux de rétention est une hypothèse à mesurer en notant le résultat de chaque appel.
- **Les 19 dossiers à vérifier** pèsent 596 000 € de CA : on les contrôle avant d'envoyer la moindre invitation.
- **Le panier baisse surtout chez les clients sans carte Or de moins de 28 mois** : 49 % des clients, 77 % de la baisse.
- **8,1 M€ de prochain achat** sont à portée dans les groupes à inviter ou à relancer (sur un total de 12,6 M€).

Fichiers produits : `data/results/feuille_de_route_clients.csv` (un client par ligne, avec son groupe, son action, sa probabilité de départ et son niveau de confiance) et `data/results/ca_par_groupe_action.csv`.

## Limites et points à connaître

- **Extrapolation** : 700 clients sur 6 400, supposés représentatifs.
- **Modèle de départ modeste** : AUC de 0,63. La liste d'appels fait mieux que le hasard (64 % contre 59 %), sans plus. Il manque la date du dernier achat.
- **Taux de rétention et de conversion inconnus** : les gains des appels sont un scénario ; pour les invitations, on donne le CA à portée, pas un gain.
- **Q7** : 4 groupes retenus alors que la silhouette préfère 2.
- **Liste d'appels de la synthèse (112)** : 4 clients de la liste Q6 (116) sont aussi des dossiers suspects ; ils sont vérifiés d'abord.
- **Groupe « laisser tranquille »** : 36 clients du segment SAV sont dans la liste d'appels ; l'appel est un geste de relation client, pas une offre commerciale.
- **Données** : 10 fiches ont plus de retours que d'achats et ne sont pas corrigées dans le fichier propre (elles sont traitées comme dossiers suspects en Q9).
