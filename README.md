# Classification d'images avec un réseau de neurones convolutif

Reconnaître dix types de vêtements dans les images 28 × 28 de Fashion-MNIST, avec un petit CNN écrit en TensorFlow et Keras.

## Résultats

| Mesure, sur 10 000 images de test | Valeur |
|---|---|
| Exactitude | 90,95 % |
| Perte | 0,250 |

L'entraînement dure 10 époques sur 55 000 images, avec 5 000 images de validation (exactitude de validation : 91,6 %).

## Modèle

| Couche | Détails |
|---|---|
| `Conv2D` + `MaxPooling2D` + `Dropout` | 64 filtres 2 × 2, ReLU, 30 % |
| `Conv2D` + `MaxPooling2D` + `Dropout` | 32 filtres 2 × 2, ReLU, 30 % |
| `Flatten` + `Dense` + `Dropout` | 256 neurones, ReLU, 50 % |
| `Dense` | 10 sorties, softmax |

- Pixels ramenés entre 0 et 1, étiquettes entières, perte `sparse_categorical_crossentropy`, optimiseur Adam.
- `ModelCheckpoint` garde le meilleur modèle et `EarlyStopping` surveille `val_loss`.
- Les classes portent des noms personnalisés, par exemple « Tatishirt » pour un tee-shirt ou « Taserwalt » pour un pantalon.

## Démarrage

Ouvrir [notebook.ipynb](notebook.ipynb) dans Google Colab, ou en local :

```bash
git clone https://github.com/manalfarouq/Classification-d-Images-avec-un-Reseau-Neuronal.git
cd Classification-d-Images-avec-un-Reseau-Neuronal
pip install tensorflow numpy matplotlib seaborn jupyter
jupyter notebook notebook.ipynb
```

Keras télécharge les données au premier lancement.

## Limites

Fashion-MNIST contient des images propres, centrées et en niveaux de gris : le score ne dit rien de photos réelles. Le modèle entraîné n'est pas versionné.
