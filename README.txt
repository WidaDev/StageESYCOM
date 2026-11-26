06/11/2026
Par Timothé Kalinka: timothekali@gmail.com

Avant de pouvoir utiliser les script ne pas oublier d'installer les bibliothèques, les commandes sont détailler si contre. (il est possible qu'une installation différente de python ou une nouvelle version empêche ces commandes de fonctionner, dans ce cas il faudra une commande adapté à votre configuration).

pip install -r requirements.txt

1. mesure_calcul_gain.py

Les fichiers de mesures doivent être nommé dXX.s1p tel que XX correspond à la distance entre l'ouverture et la plaque en um.
Ne pas oublier de régler le centre de phase selon l'antenne.
Le paramétrage se fait à partir de la ligne 410.
Si il y a une mesure à vide l'appeler "vide.s1p" ou modifier le nom dans le script dans le main.

2. simulation_calcul_gain.py

Attention: Le mode plaque est gourmant, réduire le nombre de points de mesure est conseillé. Si la barre de chargement ne passe pas à l'étape 2 pendant plusieurs minutes c'est normales, elle avancera lorsque les première mesures de l'étape 2 seront terminées.
