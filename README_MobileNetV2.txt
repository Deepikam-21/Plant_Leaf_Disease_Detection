# MobileNetV2 upgrade scripts

These are additional files for the existing Plant_Leaf_Disease_Detection project.
They do not overwrite the existing CNN model or its class_names.json.

## Copy
Copy `train_mobilenet.py` and `evaluate_mobilenet.py` into the project root,
beside `train_model.py` and `evaluate_model.py`.

## Train (recommended first experiment)
Activate the existing virtual environment, then run:

```cmd
python train_mobilenet.py --epochs 8 --fine-tune-epochs 5 --max-per-class 300
```

The first run may download ImageNet pretrained MobileNetV2 weights and therefore
requires an internet connection. Training time depends on the computer; CPU-only
training may take a while.

To use all available training images per class, use `--max-per-class 0`.
Do not use that option for the first experiment unless you have enough time.

## Evaluate
After training finishes:

```cmd
python evaluate_mobilenet.py
```

Results are saved separately in `results/mobilenet_*`.
The held-out `dataset/test` folder is used only for evaluation.

## Important
- The existing CNN remains at `models/Plant_Leaf_Disease_CNN.keras`.
- MobileNetV2 is saved at `models/Plant_Leaf_Disease_MobileNetV2.keras`.
- MobileNetV2 class order is saved separately at
  `models/class_names_mobilenet.json`.
- The Streamlit app is not switched to MobileNetV2 automatically. First compare
  the test metrics. If MobileNetV2 is better, update prediction/app integration.
- A higher training accuracy is not enough; use held-out test accuracy and
  macro F1 to compare models.
