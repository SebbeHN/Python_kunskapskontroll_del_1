# Python Kunskapskontroll - Deep Learning & AI

Detta projekt innehåller lösningar och övningar för kunskapskontroll i Python med fokus på deep learning och AI.

## Innehåll

- **Kapitel 7**: Artificiella neurala nätverk (ANN) med MNIST-data
- **Kapitel 8**: Convolutional Neural Networks (CNN) med CIFAR-100
- **Kapitel 9**: Förtränade modeller och Transfer Learning
- **Kapitel 10**: Chattbottar med RAG (Retrieval Augmented Generation)

## Installation

1. Klona repot:
```bash
git clone <repo-url>
cd "Python_kunskapskontroll del 1"
```

2. Skapa en virtuell miljö:
```bash
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# eller
.venv\Scripts\activate  # Windows
```

3. Installera dependencies:
```bash
pip install numpy pandas matplotlib scikit-learn tensorflow keras keras-tuner google-genai pypdf
```

## Användning

### Kapitel 10 - Chattbot med Google Gemini

För att använda chattboten behöver du en egen Google Gemini API-nyckel:

1. Gå till https://aistudio.google.com/
2. Skapa en API-nyckel
3. Ersätt `'DIN_EGNA_API_NYCKEL'` i notebook-filen med din nyckel

**OBS:** Dela ALDRIG din API-nyckel publikt!

## Projektstruktur

```
├── kunskapskontroll.ipynb          # Huvudfil med alla uppgifter
├── ovningsuppgifter_notebook.ipynb # Övningsuppgifter
├── pretrained_models.ipynb         # Exempel på förtränade modeller
├── images/                         # Bilder för prediktion
├── capitals.pdf                    # Dokument för chattbot
└── .gitignore                      # Ignorerar venv och känsliga filer
```

## Teknologier

- **TensorFlow/Keras**: Deep learning framework
- **Scikit-learn**: Machine learning verktyg
- **Google Gemini API**: AI-modell för chattbot
- **KerasTuner**: Hyperparameter tuning
- **Matplotlib**: Datavisualisering

## Licens

Detta är ett utbildningsprojekt.
