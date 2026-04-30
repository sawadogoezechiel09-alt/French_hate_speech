# 🚨 Détection de Discours Haineux en Français

Projet de classification de textes en français visant à détecter automatiquement
les discours haineux à l'aide du modèle CamemBERT.

## 📌 Description

Ce projet fine-tune le modèle **CamemBERT** (camembert-base) sur le dataset
**FrenchHateSpeechSuperset** (42 660 exemples) pour classifier les textes en deux catégories :
- `0` — Non haineux
- `1` — Haineux

## 📊 Résultats

| Classe       | Precision | Recall | F1-score |
|--------------|-----------|--------|----------|
| Non haineux  | 0.96      | 0.63   | 0.76     |
| Haineux      | 0.20      | 0.81   | 0.33     |
| **Weighted** | **0.88**  | **0.64** | **0.71** |

> Le recall élevé sur la classe "Haineux" (81%) est prioritaire dans ce contexte.

## 🗂️ Dataset

- **Source** : [Poulpidot/FrenchHateSpeechSuperset](https://huggingface.co/datasets/Poulpidot/FrenchHateSpeechSuperset)
- **Taille** : 42 660 exemples
- **Déséquilibre** : 38 116 non haineux vs 4 544 haineux
- **Solution** : undersampling de la classe majoritaire

## 🛠️ Technologies

- Python 3.12
- HuggingFace Transformers
- CamemBERT (camembert-base)
- PyTorch
- scikit-learn
- Google Colab (T4 GPU)

## 🚀 Utilisation

```python
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForSequenceClassification.from_pretrained("./hate-speech-model")
tokenizer = AutoTokenizer.from_pretrained("./hate-speech-model")

classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)

result = classifier("Tu es vraiment nul et tu ne vaux rien")
print(result)
```

## 📁 Structure du projet

├── hate_speech_detection.ipynb  # Notebook principal
├── README.md                    # Ce fichier


## ⚠️ Limites

- Faible precision sur la classe haineux (faux positifs élevés)
- Difficulté à détecter les menaces implicites sans vocabulaire explicite
- Modèle entraîné uniquement sur du français

## 👤 Auteur

**Ezéchiel Sawadogo**
M1 Langue & Informatique — Sorbonne Université
- [Hugging Face](https://huggingface.co/Ezeck01)
- [GitHub](https://github.com/sawadogoezechiel09-alt)

