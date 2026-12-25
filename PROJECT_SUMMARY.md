# Experiment notes

The [course project](README.md) asks how much ImageNet pretraining helps with 53-way playing card classification. The reported test accuracy difference was 26.4 percentage points. The architectures and training schedules also differ, so this comparison cannot isolate the effect of pretraining.

## Current training scripts

- [Baseline CNN](src/custom_cnn.py) stacks three convolution and pooling blocks, then uses a dense layer and dropout. Training runs for up to 20 epochs.
- [EfficientNet-B0](src/efficientnet_model.py) trains a classification head on a frozen backbone for up to 10 epochs. It then unfreezes the final 20 backbone layers and fine-tunes for up to 10 more epochs at a lower learning rate.
- [Evaluation](src/evaluate.py) loads both saved models and evaluates them on the test split. The [separate demo](src/quick_demo.py) uses a different model pair.

## Reproducibility limits

The report describes 7,624 training, 265 validation and 265 test images. The [directory check](src/verify_dataset.py) verifies split names, matching classes and image extensions. It does not establish that a download contains the original images or that every image decodes correctly.

The [current generator](src/data_preprocessing.py) resizes images to 200 × 200 and scales pixels to [0, 1]. Keras EfficientNet-B0 also applies its own rescaling layer. Review this double scaling before interpreting a new run. Record dataset version, random seeds and preprocessing choices alongside any new measurements. The historical report used different input sizes in parts of its description.
