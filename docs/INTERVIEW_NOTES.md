# Notes d’entretien

- Problème : rechercher des contenus proches et estimer le clic sur le même catalogue multimodal.
- Réutilisation technique : vecteurs normalisés et KNN pour les voisins ; profils d’historique pour relier le candidat à l’utilisateur ; baselines comparables pour le CTR.
- Preuve de rigueur : contenus disjoints, dates strictes, historiques filtrés, test exclu de la sélection.
- Résultat : le taux moyen est meilleur sur la métrique de sélection. Le prototype ne démontre pas encore de valeur prédictive multimodale.
- Limite centrale : données vidéo, pas catalogue commercial ; embeddings fournis et images sources absentes.
- Descente de gradient : les modèles logistiques minimisent une perte ; l’optimisation est confiée à scikit-learn, sans optimiseur réimplémenté.
- Ensemble : moyenne à poids égaux des deux candidats complémentaires, rejetée selon validation.
- Fine-tuning/Roboflow : différés, aucune annotation utile ou comparaison avant/après disponible.
- Prochaine expérience : mieux couvrir les historiques, avec budget et protocole fixés avant de regarder un nouveau test.

Ne pas annoncer une amélioration, une extraction CLIP locale, une validation visuelle ou un déploiement qui n’ont pas été obtenus.
