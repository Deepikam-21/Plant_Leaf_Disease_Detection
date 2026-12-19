# Plant Leaf Disease Detection using CNN

## Introduction
A Streamlit app that identifies plant species and leaf disease with a CNN trained on PlantVillage.

**Problem:** manual diagnosis is slow and needs expertise.
**Objectives:** classify leaves, show confidence, give care advice, report honest test metrics.
**Technologies:** Python 3.12, TensorFlow/Keras, OpenCV, Pillow, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit.

## Architecture
Image → resize (224×224) → rescale → 4 convolution blocks → pooling → dense → softmax → advice.

    app.py               web app            utils/     preprocessing, prediction, disease info
    prepare_dataset.py   download + split   models/    trained model (after training)
    train_model.py       training           results/   graphs and metrics (after training)
    evaluate_model.py    test metrics       dataset/   train, validation, test
    predict.py           command line       config.py  paths and settings

## Setup (Windows, VS Code)
Install 64-bit Python 3.12, open this folder in VS Code, then in Terminal:

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

## Dataset
PlantVillage (Kaggle: abdallahalidev/plantvillage-dataset), about 54,000 images, 38 classes.

    .venv\Scripts\python prepare_dataset.py

If the download fails, download it from Kaggle, extract into `dataset\raw`, and run the command again
(or use `--source "D:\path\to\folder"`). Splits are 70/15/15, stratified; corrupted files and exact
duplicates are removed. Limitation: different photos of the same physical leaf may fall in different
splits, which can make test scores optimistic.

## Train, evaluate, run
Quick run (up to 200 training images per class, lower accuracy):

    .venv\Scripts\python train_model.py --epochs 10 --max-per-class 200

Full training (many hours on a CPU):

    .venv\Scripts\python train_model.py

Then:

    .venv\Scripts\python evaluate_model.py
    .venv\Scripts\python -m streamlit run app.py

## Expected output
The browser opens at http://localhost:8501 with Home, Disease Detection, Model Comparison,
Prediction History, Sample Gallery and About Project. Detection shows the plant, disease,
confidence, top matches and educational care information.

## Deploy on Streamlit Community Cloud
The app entry point is `app.py`. Push the project source to a GitHub repository and create an app
from that repository at [Streamlit Community Cloud](https://share.streamlit.io/), selecting
`app.py` as the entry point and Python 3.12 in Advanced settings. Dependencies are pinned in
`requirements.txt`; the trained models and the 24 resized gallery samples are included in the
repository. The PlantVillage dataset, local virtual environments, Python caches and Streamlit
secrets are excluded by `.gitignore`.

The two model files are each below GitHub's 100 MB per-file limit and can be stored directly in
the repository; Git LFS is not required. Do not commit credentials or `secrets.toml`. After
deployment, pushing changes to the selected branch triggers an app rebuild.

## Troubleshooting
- **No matching TensorFlow version:** use 64-bit Python 3.12.
- **No trained model yet:** run the three data, training and evaluation steps.
- **Out of memory:** lower `BATCH` in `config.py` to 16.
- **DLL load failed:** install the Microsoft Visual C++ Redistributable.
- **Poor results on your own photos:** PlantVillage has plain backgrounds; field photos are harder.

Uploads are screened with simple color/blur heuristics and a confidence/margin safeguard before a
result is shown. These checks are not a botanical classifier: some unsupported leaves may still
look like a trained class, and unusual supported leaves may be rejected. Confirm important
diagnoses with an agricultural expert.
