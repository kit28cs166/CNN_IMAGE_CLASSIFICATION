# CNN Image Classification: Cats vs Dogs

A TensorFlow/Keras project that trains a convolutional neural network to classify
images of cats and dogs. The training script downloads the dataset, creates a
training/validation split, evaluates on the dataset's separate validation set,
and saves the trained model.

## Requirements

- Python 3.10 or later
- A working internet connection for the first dataset download

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

From the repository directory:

```bash
python train.py
```

To choose a different number of training epochs:

```bash
python train.py --epochs 20
```

The script downloads the [Cats and Dogs Filtered dataset](https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip) into `data/` when needed. It uses the dataset's `train` images for training and validation, and evaluates against the separate `validation` images. The trained model is written to `artifacts/dog_cat_cnn.keras`.

## Model and evaluation

The model uses three convolution/max-pooling blocks, global average pooling,
a dense classification layer, and dropout. Images are resized to 128 × 128 and
normalized to the [0, 1] range. Early stopping monitors validation loss and
restores the best weights.

At the end of training, the script prints accuracy, precision, recall, F1-score,
and ROC-AUC for the held-out evaluation images. Results depend on the runtime,
TensorFlow version, and training configuration; no benchmark score is assumed.

## Repository contents

- `train.py` — dataset download, model training, evaluation, and model saving
- `requirements.txt` — Python dependencies
- `.gitignore` — excludes downloaded data, model artifacts, and local environments

The high-level cats-vs-dogs classification topic was inspired by
[this project](https://github.com/Harshithamb25/ai-coe-projects/tree/main/projects/03-cnn-dog-cat).
This repository contains a separately written implementation and README; it
does not redistribute that project's notebook.
