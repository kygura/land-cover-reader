# Land cover reader

Classifies Sentinel-2 satellite photos into ten land types. The model is a 4 MB MobileNetV3-Small and runs in the browser. The page replays its training on 5,400 validation photos in 3D. Selecting a photo shows the prediction, the confidence, a heatmap and the correct label.

**Live page: [land-cover-reader.vercel.app](https://land-cover-reader.vercel.app)**

[![5,400 satellite photos in 3D, grouped by land type](docs/scene.png)](https://land-cover-reader.vercel.app)

## Results

**94.4%** on the test set: 5,100 of 5,400 photos, all from a region outside the training data.

| Model | Test accuracy | Balanced accuracy |
|---|---|---|
| Logistic regression on colour statistics | 63.4% | 62.3% |
| Small CNN from scratch | 87.6% | 86.7% |
| **MobileNetV3-Small, fine-tuned (4 MB, used here)** | **94.4%** | **91.2%** |
| MobileNetV3-Large, fine-tuned (12 MB) | 95.9% | 94.2% |

Percentages are rounded down. Balanced accuracy is the mean recall over the ten land types. The 95% interval for 94.4% is 93.8% to 95.0%; it covers sampling of the test photos only.

The model used here scored 97.3% on validation. The validation photos were used to choose it, and they lie closer to the training region than the test photos do.

Three runs of the same recipe with different random seeds:

| Run | Validation | Test |
|---|---|---|
| 1 (used here) | 97.3% | 94.4% |
| 2 | 97.2% | 95.3% |
| 3 | 96.9% | 94.9% |

Run 1 was chosen before runs 2 and 3 existed. It stayed after the test, because choosing a model by its test score would bias that score.

MobileNetV3-Large was 22 photos ahead on validation and 81 ahead on the test. It was trained once, so there is no estimate of how much its score varies between runs.

The same recipe scores 98.7% on a random split, where 23% of test photos touch or overlap a training photo.

## Method

### Training loop

Each step scores a batch of 64 photos against the ten land types. Cross-entropy loss compares the scores with the labels, backpropagation computes the gradient of the loss for every weight, and AdamW updates the weights. One epoch is a pass over the 16,200 training photos. Training runs for ten epochs and keeps the one with the best balanced accuracy on validation, here epoch 8.

The learning rate rises over the first 5% of steps, then follows a cosine curve down to zero. Photos are randomly flipped, turned by quarter turns and shifted in colour. Code: [`ml/train.py`](ml/train.py).

### Fine-tuning

The network starts from ImageNet weights. Its last layer is replaced with a new one for ten classes, and all layers are trained. The new layer has random weights, so its learning rate is four times higher.

The fine-tuned model scores 94.4% on the test and the CNN trained from scratch 87.6%. They also differ in design and input size, so the gap isn't due to pretraining alone. Resizing the photos from 64 to 224 pixels raised validation accuracy from 93.7% to 97.2%, measured without the colour shifts.

### Evaluation

The photos are split by longitude: training in the west, validation in the middle, test in the east. No test photo overlaps a training photo, and every one is more than 5 km from the nearest.

Models were chosen on validation scores. [`ml/evaluate.py`](ml/evaluate.py) is the only file that loads the test photos. It ran once and refuses to run again.

Confidence is adjusted with temperature scaling, fitted on the validation photos. This lowered the calibration error on the test from 2.7% to 2.0%, both rounded up. The model is still overconfident there: predictions with a mean confidence of 85% were correct 74% of the time.

### Heatmap

The network averages its feature map over the photo and applies one linear layer, so a class score equals the average of the scores of the individual regions. The heatmap shows those region scores on a 7 × 7 grid.

### 3D view

Features of the 5,400 validation photos were saved at nine points in training and reduced to three dimensions with UMAP. Photos with similar features sit close together. Axes and distances between separate groups carry little meaning.

## Known errors

- Orchards and vineyards: 69.0% recall. 91 of 307 were classified as wild grass.
- Pasture: 67.8% recall on 115 photos. 35 were classified as wild grass.
- An earlier version, run on a full Sentinel-2 scene of Vienna, classified much of the Vienna Woods as pasture.
- Every input gets one of the ten types, including clouds and desert.
- The model uses red, green and blue only. Sentinel-2 records 13 bands.

## Run it

```bash
pip install -r requirements.txt
# put EuroSAT_RGB (from zenodo.org/records/7711810) in data/
python -m ml.baseline
python -m ml.train --run s2_small224_colour --model mobilenet_v3_small --size 224 --colour 0.2
python -m ml.replay --run s2_small224_colour && python -m ml.layout
python -m ml.export --ship s2_small224_colour
python -m http.server -d web
```

Training takes about 18 minutes on four CPU cores.

## Who did what

Claude Code wrote the code, ran the training and drafted this README. I set the goal, the rules (an untouched test set, a simple baseline, real numbers) and the design direction.

## Data and licences

- [EuroSAT](https://github.com/phelber/EuroSAT) by Helber, Bischke, Dengel and Borth, MIT licence. Contains modified Copernicus Sentinel data.
- Longitude split from [TorchGeo](https://github.com/torchgeo/torchgeo).
- [Geist](https://github.com/vercel/geist-font) typeface, SIL Open Font License.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT licence.
