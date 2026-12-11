<<<<<<< HEAD
# Mango Leaf Disease Detection

Image classification of mango leaf diseases with pretrained models from [timm](https://github.com/huggingface/pytorch-image-models), plus a Gradio app that returns the top-3 predicted diseases with confidence.

**Author:** Rafeeq Shah

## Dataset
MangoLeafBD (Mendeley Data, id `hxsnvwty3r`): 4,000 images, 8 classes: Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould.
Split 70/15/15 (train/val/test), stratified, seed 42. The exact split is in `results/data_splits.csv`.

## Method
1. Baseline: small CNN trained from scratch.
2. Feature extraction: freeze each pretrained model, train only a new classification head (each model's own input size and preprocessing).
3. Fine-tuning: best two models (chosen on the validation set), top blocks unfrozen, backbone learning rate 1e-05.
4. Models were selected on the validation set; the test set was used once at the end.

Models: ResNet-50, EfficientNetV2-S, ConvNeXt V2-Tiny, ViT-B/16, DINOv2 ViT-S/14, MobileNetV4 Conv-Medium.

## Results (test set)
| Model                | Strategy                       |   Test Acc (%) |   Test F1 macro (%) |   Train time (s) |   GPU ms/img |   CPU ms/img |   Params (M) |
|:---------------------|:-------------------------------|---------------:|--------------------:|-----------------:|-------------:|-------------:|-------------:|
| ResNet-50            | Feature extraction (head only) |          99.83 |               99.83 |               15 |          7   |        118.9 |         23.5 |
| EfficientNetV2-S     | Feature extraction (head only) |          99.83 |               99.83 |               23 |         18.8 |        182.2 |         20.2 |
| ViT-B/16             | Feature extraction (head only) |          99.83 |               99.83 |               16 |         18.9 |        369.5 |         85.8 |
| MobileNetV4          | Fine-tune top-2 blocks         |          99.5  |               99.5  |              182 |         11.7 |         63.6 |          8.4 |
| EfficientNetV2-S     | Fine-tune last block           |         100    |              100    |              255 |         18.8 |        182.2 |         20.2 |
| EfficientNetV2-S     | Fine-tune all layers           |         100    |              100    |              331 |         18.8 |        182.2 |         20.2 |
| Small CNN (baseline) | Trained from scratch           |          99.83 |               99.83 |              277 |          0.7 |         14   |          0.4 |
| ConvNeXt V2-Tiny     | Feature extraction (head only) |          99.67 |               99.67 |               19 |          9.1 |        161.4 |         27.9 |
| DINOv2 ViT-S/14      | Feature extraction (head only) |         100    |              100    |               51 |         36.4 |       1036.1 |         22.1 |
| EfficientNetV2-S     | Fine-tune top-2 blocks         |          99.67 |               99.67 |              263 |         18.8 |        182.2 |         20.2 |
| MobileNetV4          | Feature extraction (head only) |          98.83 |               98.83 |               16 |         11.7 |         63.6 |          8.4 |
| ResNet-50            | Fine-tune top-2 blocks         |          99.17 |               99.16 |              151 |          7   |        118.9 |         23.5 |

Speed = batch size 1, fp32, model only. Full table with validation scores: `results/results_table.md`.

**Best model:** ResNet-50 (Feature extraction (head only)): 99.83% test accuracy, 99.83% macro-F1.

![training curves](results/training_curves.png)
![confusion matrix](results/confusion_matrix.png)

## Explore
**1. Unfreeze none vs last block vs all layers (EfficientNetV2-S)**

| Strategy                  |   Trainable params (M) |   Val Acc (%) |   Val F1 (%) |   Train time (s) |
|:--------------------------|-----------------------:|--------------:|-------------:|-----------------:|
| Unfreeze none (head only) |                   0.01 |        100    |       100    |               23 |
| Last block                |                  14.9  |        100    |       100    |              255 |
| Top blocks                |                  18.37 |         99.83 |        99.83 |              263 |
| All layers                |                  20.19 |        100    |       100    |              331 |

On EfficientNetV2-S, validation macro-F1 was 100.00% for unfreeze none (head only), 100.00% for last block, 99.83% for top blocks, 100.00% for all layers. The best choice on the validation set was 'Feature extraction (head only)'. Unfreezing more layers lets the network adapt to leaf textures, but it trains slower and can overfit a training set of only 2,800 images, so the extra accuracy should be weighed against the extra training time.

**2. Which model on a phone?**

Deploy MobileNetV4 (fine-tune top-2 blocks). It reaches 99.50% test macro-F1, within 1 point of the best validation score, and runs at about 64 ms/image on CPU with only 8.4 M parameters. Bigger models such as ViT-B/16 give little or no extra accuracy here but are much slower and larger, which matters on a phone.

![accuracy vs speed](results/accuracy_vs_speed.png)

## Run the app
```bash
pip install -r requirements.txt
python app.py
```
Then open the local link shown in the terminal and upload a leaf photo.

## Reproduce
Open the Colab notebook in `notebooks/` (T4 GPU) and run all cells from top to bottom.

## Credits
Dataset: MangoLeafBD on Mendeley Data. Models and training tools: timm, PyTorch. App: Gradio.
=======
# mango_leaf_disease_detection
>>>>>>> 0e5d2e55b5c6ce3152dd8f326db4f057e241b0d7
