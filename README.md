# Atelier Saint-Honoré — Projet de datamining

**Bachelor 3 — Sujet 7**  
**Objectif :** transformer les analyses clients en décisions commerciales mesurables pour la maison Atelier Saint-Honoré.

> Les analyses portent sur le fichier nettoyé de 700 clients (`data/clean/clients_clean.csv`). Les montants sont exprimés en euros. Les résultats extrapolés à 6 400 clients sont des estimations et reposent sur l'hypothèse que l'échantillon est représentatif.

## Sommaire

- [Contexte et données](#contexte-et-données)
- [Q1 — Baisse du panier moyen](#q1--baisse-du-panier-moyen)
- [Q2 — Mesure de la valeur client](#q2--mesure-de-la-valeur-client)
- [Q3 — Prévision du prochain achat](#q3--prévision-du-prochain-achat)
- [Q4 — Fiabilité des prévisions](#q4--fiabilité-des-prévisions)
- [Q5 — Risque de départ (churn)](#q5--risque-de-départ-churn)
- [Q6 — Sélection des clients à appeler](#q6--sélection-des-clients-à-appeler)
- [Q7 — Segmentation des clients](#q7--segmentation-des-clients)
- [Q8 — Actions commerciales et chiffre d'affaires](#q8--actions-commerciales-et-chiffre-daffaires)
- [Q9 — Détection des anomalies](#q9--détection-des-anomalies)
- [Synthèse et feuille de route commerciale](#synthèse-et-feuille-de-route-commerciale)
- [Reproductibilité et exécution](#reproductibilité-et-exécution)

## Contexte et données

La direction souhaite comprendre la baisse du panier moyen, mesurer la valeur réelle des clients, anticiper les prochains achats et les départs, segmenter la clientèle, adapter les actions commerciales et repérer les dossiers atypiques.

Le projet utilise :
- `data/raw/SaintHonore_clients.csv` : données clients brutes ;
- `data/raw/SaintHonore_boutiques.csv` : informations sur les boutiques ;
- `data/clean/clients_clean.csv` : base nettoyée commune utilisée pour les analyses.

Le fichier nettoyé contient 700 clients et 18 colonnes. Les fichiers bruts ne doivent pas être modifiés.

## Q1 — Baisse du panier moyen

### Ce qu'on a compris
Il faut déterminer si la baisse du panier moyen est principalement liée aux touristes ou au canal web, puis identifier le segment réellement en recul.

### Méthode
Comparaison des évolutions du panier moyen et médian selon le statut touriste/résident, le canal, la carte de fidélité et l'ancienneté.

### Pourquoi cette méthode
Les moyennes peuvent être influencées par quelques paniers très élevés. La médiane complète donc la comparaison et permet de mieux décrire le client typique.

### Vérifications
Les résultats ont été comparés entre groupes et les très gros paniers n'ont pas été supprimés sans justification.

### Résultat
- Touristes : baisse de 23,3 % ; locaux : baisse de 22,4 %.
- Boutique : baisse de 22,9 % ; en ligne : baisse de 23,8 % ; mixte : baisse de 23,3 %.
- Les clients hors Carte Or représentent 85,6 % du fichier ; 83,5 % d'entre eux voient leur panier baisser.
- Le segment le plus touché est celui des clients récents hors Carte Or (ancienneté ≤ 28 mois) : 342 clients, soit 48,9 % du fichier ; 88,6 % sont en recul, avec une baisse médiane de 31,2 % (852 €).

### Recommandation
Ne pas opposer boutiques et digital ni touristes et locaux : concentrer les actions de reconquête sur les clients récents sans Carte Or et tester des actions de montée en gamme/fidélisation.

## Q2 — Mesure de la valeur client

### Ce qu'on a compris
Le montant cumulé suffit-il à identifier les clients qui ont le plus de valeur commerciale aujourd'hui et demain ?

### Méthode
Comparaison du classement par montant cumulé avec une segmentation K-Means sur l'activité récente, la fréquence d'achat, le panier moyen et l'ancienneté. Les variables de clustering sont standardisées.

### Pourquoi cette méthode
Le cumul favorise mécaniquement les clients présents depuis longtemps. Une approche combinant récence, fréquence et panier permet de mieux refléter l'activité et le potentiel actuel.

### Vérifications
Comparaison du Top 20 % du cumul avec le retour récent et repérage des clients actifs récents exclus du classement.

### Résultat
- Le montant cumulé ne suffit pas : sa corrélation avec le retour sur les six derniers mois est de 0,17.
- Dans le Top 20 % du cumul (140 clients), 62 clients (44,3 %) sont des anciens clients inactifs (« faux VIP »).
- 18 « VIP oubliés » sont exclus du Top 20 % malgré une ancienneté récente (≤ 18 mois), une activité récente et un panier moyen ≥ 2 926 €.
- Les « Fidèles actifs » représentent 27,9 % du fichier et 100 % sont revenus sur six mois.

### Recommandation
Remplacer le classement par montant cumulé seul par un score de valeur combinant récence, fréquence et panier moyen (approche RFM), à partager avec les équipes commerciales.

## Q3 — Prévision du prochain achat

### Ce qu'on a compris
Estimer le montant du prochain achat (`montant_prochain_achat_eur`) pour aider à prioriser les invitations.

### Méthode
Régression entraînée sur les 700 clients, avec validation croisée à cinq plis (`KFold`, `shuffle=True`, `random_state=42`). Comparaison d'une baseline, d'une régression linéaire, de Ridge et d'une Random Forest. Métriques : MAE, RMSE et R².

### Pourquoi cette méthode
La régression linéaire est simple et interprétable. La validation croisée mesure la capacité de généralisation sur des clients non vus à l'entraînement.

### Vérifications
La cible ne contient aucun montant nul. `est_revenu_6m` (information future) et `client_id` sont exclus des variables explicatives. Le surapprentissage est contrôlé en comparant entraînement et validation.

### Résultat
| Modèle | MAE CV | RMSE CV | R² CV |
|---|---:|---:|---:|
| Baseline médiane | 791 € | 1 163 € | — |
| Régression linéaire | **315 €** | **391 €** | **0,88** |
| Ridge | 315 € | 391 € | 0,88 |
| Random Forest | 339 € | 431 € | 0,85 |

La régression linéaire est retenue. La Random Forest présente un écart entraînement/validation et une erreur moins favorables.

### Recommandation
Utiliser le montant prédit pour aider à classer les invitations, sans en faire l'unique critère. La carte Or et le nombre d'achats sont également des signaux utiles.

## Q4 — Fiabilité des prévisions

### Ce qu'on a compris
Identifier les profils pour lesquels la prévision du prochain achat est suffisamment fiable pour guider une invitation.

### Méthode
Prédictions hors échantillon avec `cross_val_predict`, puis calcul des erreurs absolues et relatives par profil et tranche de montant prédit.

### Pourquoi cette méthode
Chaque client est prédit par un modèle qui ne l'a pas utilisé à l'entraînement. L'erreur relative permet de comparer l'importance d'une erreur selon le montant d'achat.

### Vérifications
La MAE hors échantillon est cohérente avec Q3 (315 €). `est_revenu_6m` sert uniquement à analyser les erreurs, pas à entraîner le modèle.

### Résultat
- 63 % des clients sont prédits à moins de 20 % près ; 8 % ont une erreur supérieure à 50 %.
- L'erreur relative est plus faible pour les paniers élevés.
- Niveau A (prédiction ≥ 2 300 €) : 169 clients, erreur typique de 8 %, aucune erreur supérieure à 50 %, environ 42 % du CA à venir (≈ 585 k€).
- Niveau B (1 300 à 2 300 €) : 357 clients, erreur typique de 16 %.
- Niveau C (< 1 300 €) : 174 clients, erreur typique de 21 %.

### Recommandation
Prioriser les 169 clients du niveau A pour les invitations. Pour le niveau C, croiser la prévision avec l'avis du vendeur ou le risque de départ.

## Q5 — Risque de départ (churn)

### Ce qu'on a compris
Prédire si un client reviendra dans les six mois (`est_revenu_6m`) et repérer les facteurs associés au départ.

### Méthode
Comparaison de la régression logistique et d'une Random Forest avec validation croisée à cinq plis. Analyse des variables avec tests de Mann-Whitney pour les variables numériques et khi-deux pour les variables catégorielles.

### Pourquoi cette méthode
La régression logistique est plus interprétable. Les tests non paramétriques sont adaptés aux montants dispersés sans supposer une distribution normale.

### Vérifications
`montant_prochain_achat_eur` est exclu des variables explicatives car il s'agit d'une information future. Le montant total, produit du nombre d'achats par le panier moyen, n'est pas conservé en plus de ces deux variables.

### Résultat
- 59 % des clients ne reviennent pas dans les six mois ; ils représentent 4,03 M€ de CA sur 12 mois dans l'échantillon.
- Régression logistique : AUC moyenne 0,627 (± 0,04), contre 0,616 (± 0,05) pour la Random Forest.
- Au seuil de 0,5 : rappel de 85 % et précision de 67 %.
- Le départ est davantage associé à un faible nombre d'achats et à une faible ancienneté. Tourisme, carte de fidélité, retours et SAV ne présentent pas de lien significatif dans cette analyse.

### Recommandation
Surveiller les clients récents avec un ou deux achats. Améliorer la collecte de données (date du dernier achat, activité en ligne, contacts vendeur) pour améliorer la prédiction.

## Q6 — Sélection des clients à appeler

### Ce qu'on a compris
Avec une capacité de 40 appels par boutique et par mois, sélectionner les clients à contacter en privilégiant la précision sans ignorer la valeur économique.

### Méthode
Probabilités de retour obtenues hors échantillon par validation croisée. Comparaison de trois règles : risque de départ seul, perte attendue (risque × CA annuel) et règle mixte (risque au-dessus de la médiane, puis classement par perte attendue).

### Pourquoi cette méthode
Le risque seul favorise la précision mais peut sélectionner des clients de faible valeur. La perte attendue privilégie le CA mais augmente les appels vers des clients qui seraient revenus. La règle mixte cherche un compromis.

### Vérifications
Les probabilités sont calculées hors échantillon. La capacité théorique de 40 appels par boutique et par mois est rapportée à environ 267 clients par boutique (6 400 / 24).

### Résultat
Dans l'échantillon de 700 clients, la sélection représente 116 appels (environ 4 à 6 par boutique, soit 15 % des clients de chaque boutique).
| Règle | Précision | CA des clients partants touchés, extrapolé |
|---|---:|---:|
| Risque de départ | 70 % | ≈ 3,0 M€ |
| Perte attendue | 47 % | ≈ 20,7 M€ |
| **Règle mixte** | **64 %** | **≈ 5,8 M€** |

### Recommandation
Retenir la règle mixte comme compromis : appeler les clients dont le risque est au-dessus de la médiane, en priorisant la perte attendue, dans la limite de 40 appels par boutique et par mois. Si 10 % des clients partants appelés sont retenus, le CA sauvé serait d'environ 580 k€ par an ; cette hypothèse doit être mesurée en situation réelle.

## Q7 — Segmentation des clients

### Ce qu'on a compris
Identifier des profils de clients ayant des comportements d'achat similaires pour adapter les actions commerciales.

### Méthode
K-Means sur cinq variables standardisées : ancienneté, nombre d'achats sur 12 mois, panier moyen, retours et demandes SAV. Le nombre de groupes est étudié avec la méthode du coude et le score de silhouette.

### Pourquoi cette méthode
Le coude suggère quatre groupes et le score de silhouette favorise deux groupes (0,459). Quatre groupes sont retenus pour leur intérêt opérationnel et leur interprétation commerciale plus détaillée.

### Vérifications
Les variables ont été standardisées pour éviter que les montants dominent les autres. La segmentation retenue est comparée aux niveaux de fidélité existants.

### Résultat
| Profil | Clients | Part |
|---|---:|---:|
| Clients premium | 95 | 13,57 % |
| Clients historiques | 179 | 25,57 % |
| Clients sollicitant le SAV | 174 | 24,86 % |
| Clients occasionnels | 252 | 36,00 % |

Le programme de fidélité actuel ne recouvre pas entièrement les quatre profils ; entre 44 % et 50 % des clients de chaque groupe n'ont aucune carte.

### Recommandation
Adapter le traitement au profil : avant-première pour les clients premium, invitation pour les historiques, relance pour les occasionnels et amélioration du suivi SAV pour les clients sollicitant le service après-vente.

## Q8 — Actions commerciales et chiffre d'affaires

### Ce qu'on a compris
Mesurer le poids économique des profils de Q7 et associer à chaque profil une action adaptée.

### Méthode
Agrégation pandas du montant total (`montant_total_eur`) par profil client, calcul du poids de chaque profil dans le CA et tableau croisé effectifs/CA/actions.

### Pourquoi cette méthode
Les sommes donnent le CA associé à chaque groupe, tandis que les pourcentages permettent de comparer le poids économique au poids dans la clientèle.

### Vérifications
Le notebook Q7-Q8 vérifie que `montant_total_eur` correspond à `nb_achats_12m × panier_moyen_eur` pour les 700 clients (700 valeurs conformes, aucune incohérence).

### Résultat
CA total de l'échantillon : **8 872 294 €**.
| Profil | Clients | CA 12 mois | Part du CA | Action recommandée |
|---|---:|---:|---:|---|
| Clients premium | 95 | 5 553 566 € | 62,59 % | Avant-première |
| Clients occasionnels | 252 | 1 242 629 € | 14,01 % | Relance |
| Clients historiques | 179 | 1 104 869 € | 12,45 % | Invitation |
| Clients sollicitant le SAV | 174 | 971 230 € | 10,95 % | Pas de sollicitation commerciale ; suivi SAV |

### Recommandation
Protéger en priorité le segment premium, qui représente 13,57 % des clients mais 62,59 % du CA. Développer la fréquence d'achat des occasionnels et renforcer la relation avec les historiques. Pour les clients sollicitant le SAV, résoudre d'abord les irritants avant toute campagne commerciale.

## Q9 — Détection des anomalies

### Ce qu'on a compris
Repérer les dossiers présentant des volumes inhabituels, des retours en série ou une fréquence anormale, puis distinguer erreurs de saisie, très gros clients et cas pouvant évoquer une revente parallèle.

### Méthode
DBSCAN non supervisé sur trois variables standardisées : achats par mois (achats sur 12 mois / ancienneté plafonnée à 12 mois), panier moyen et taux de retour (retours / achats). Paramètres retenus dans le rapport Q9 : `minPts = 6` et `ε = 1,2`. Les cas détectés sont ensuite qualifiés par règles métier.

### Pourquoi cette méthode
Contrairement à K-Means, DBSCAN ne force pas chaque client dans un cluster et permet d'isoler les observations atypiques. Les taux sont préférés aux comptes bruts pour tenir compte de l'exposition (nombre d'achats et ancienneté).

### Vérifications
La plage ε = 1,1 à 1,4 donne 14 clients isolés et le même petit groupe de six. L'ajout des demandes SAV comme variable (minPts = 8) donne 18 clients isolés, tous déjà présents dans les 20 dossiers. Les contrôles visuels sont décrits dans le rapport Q9.

### Résultat
20 dossiers sur 700 clients (environ 3 %) représentent environ 710 000 € de CA sur 12 mois (environ 8 % du total).
| Famille | Dossiers | CA 12 mois | Interprétation |
|---|---:|---:|---|
| Fréquence anormale | 9 | ≈ 544 525 € | Environ 10 achats avec panier ≈ 6 000 €, ancienneté enregistrée à un mois |
| Erreurs de saisie possibles | 10 | ≈ 51 345 € | Plus de retours que d'achats |
| Très gros client | 1 | ≈ 114 165 € | CT80672 : 9 achats, panier moyen de 12 685 €, un retour |

### Recommandation
Faire vérifier 19 dossiers et préserver la relation avec le très gros client CT80672. Pour les neuf clients à fréquence anormale, vérifier d'abord la date réelle d'ouverture du compte : si l'ancienneté est erronée, les clients peuvent être de bons clients ; si elle est exacte, la fréquence doit être examinée avec les boutiques. Corriger les dix fiches où les retours dépassent les achats. Ne pas sanctionner un client sur la seule base d'un score d'anomalie.

## Synthèse et feuille de route commerciale

La lecture croisée des analyses conduit à une feuille de route en plusieurs priorités :

1. **Fidéliser les clients premium.** Ils représentent 95 clients (13,57 %) et 62,59 % du CA de l'échantillon, soit 5,55 M€. Leur proposer des avant-premières et un suivi vendeur personnalisé.
2. **Inviter les clients historiques.** 179 clients, 1,10 M€ de CA (12,45 %). Récompenser leur ancienneté et maintenir le lien.
3. **Relancer les clients occasionnels.** 252 clients, 1,24 M€ de CA (14,01 %). Développer la fréquence d'achat par des relances ciblées.
4. **Réparer l'expérience des clients sollicitant le SAV.** 174 clients, 971 k€ (10,95 %). Priorité au traitement des demandes et à la satisfaction, plutôt qu'à une sollicitation commerciale immédiate.
5. **Déployer les appels de rétention.** Appliquer la règle mixte de Q6 dans la limite de 40 appels par boutique et par mois ; suivre les résultats réels des appels pour mesurer le taux de rétention.
6. **Sécuriser les données atypiques.** Vérifier les 19 dossiers signalés par Q9 et corriger les champs source si nécessaire ; traiter séparément le client à forte valeur CT80672.

**Attention à l'interprétation :** le CA par profil de Q8 est le CA observé sur les 12 derniers mois dans le fichier, pas un chiffre d'affaires futur garanti ni un montant intégralement récupérable. Les 580 k€ de Q6 sont une projection conditionnelle à une hypothèse de rétention de 10 %. Les ≈ 710 k€ de Q9 sont le CA historique des dossiers concernés, pas une perte certaine.

## Reproductibilité et exécution

### Environnement
Installer les dépendances depuis la racine du dépôt :

```bash
pip install -r requirements.txt
```
