# Playing card classification

A Texas Tech University CS 5388 team project comparing a custom convolutional neural network with an ImageNet-pretrained EfficientNet-B0. Both models predict one of 53 card classes from a single image.

## Results from the course report

| Model | Training accuracy | Validation accuracy | Test accuracy |
| --- | ---: | ---: | ---: |
| Baseline CNN | 93.0% | 73.2% | 69.1% |
| EfficientNet-B0 | 97.5% | 95.9% | 95.5% |

Table 1 of the original report in `docs/` gives these figures for a dataset of 8,154 images. The test split contained 265 images. The repository excludes the dataset and trained weights. The smoke tests below check the pipeline independently of those historical results. See [experiment notes](PROJECT_SUMMARY.md) for differences that affect replication.

## Run the smoke tests

Use Python 3.12. Run all commands from the repository root after cloning.

```sh
git clone https://github.com/sahelmain/card-classification-cnn.git
cd card-classification-cnn
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
```

The tests generate tiny images, load a batch through Keras and save and reload a small model. No Kaggle account, GPU or pretrained weights are needed. The larger `requirements.txt` also includes dependencies for the experimental web, visualization and development tools.

## Train and evaluate

Download the [Cards Image Dataset](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification) and extract the three splits directly under `data/`. Each split must contain the same 53 class folders with at least one JPG or PNG per folder.

```text
data/
├── train/<class name>/<image>.jpg
├── valid/<class name>/<image>.jpg
└── test/<class name>/<image>.jpg
```

```sh
python src/verify_dataset.py
python src/custom_cnn.py
python src/efficientnet_model.py
python src/evaluate.py
```

The training scripts create `results/` and write `custom_cnn.h5` and `efficientnet_b0.h5` respectively. Evaluation requires both files. The first EfficientNet run downloads ImageNet weights.

For a separate experiment, `python src/quick_demo.py` trains a smaller CNN and MobileNetV2 on the same data. It saves `results/lightweight_cnn.h5` and `results/mobilenet_v2.h5`. MobileNetV2 also downloads pretrained weights on first use.

## Team

Baris Ozcan, Nameera Khan, Namra Khan and Sahel Azzam.
