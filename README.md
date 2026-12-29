# Land cover reader

A small neural network looks at a satellite photo and says what the land is: forest, river, motorway, vineyard and so on, ten types in all. The page replays its training in 3D. You can open any photo to see its answer, how sure it is, which part of the photo led there, and where it gets things wrong. The model runs in your browser, so nothing is sent to a server.

**Status: draft.** The scores below come from validation photos. The final test has not been run yet.

## Results so far

| Model | Validation photos right | Balanced accuracy |
|---|---|---|
| Colour only (logistic regression on colour statistics) | 61.8% | 64.9% |
| Small network trained from scratch | 90.5% | 88.5% |
| **MobileNetV3-Small, fine-tuned (this one, 4 MB)** | **97.3%** | **96.6%** |
| MobileNetV3-Large, fine-tuned (12 MB) | 97.7% | 97.0% |

There are 5,400 validation photos. Percentages are rounded down. Balanced accuracy is the average over the ten land types, so common types don't dominate it. The validation photos also helped me choose the model, so I expect the final test to come out a little lower.

I trained the small model three times from different random starts: 97.3%, 97.2% and 96.9%. The page uses the first run, which I picked before the other two existed. It turned out to be the best of the three, so read 97.3% as the top of that range.

I chose the small model because the large one got only 22 more photos right and is three times the download.

## How it works

### The training loop

The network sees 64 photos at a time and scores all ten land types for each. Cross-entropy loss measures how far those scores are from the right labels. PyTorch works out how each weight contributed to the loss, and the AdamW optimiser nudges the weights to reduce it. One pass over the 16,200 training photos is an epoch, and training runs for ten.

The learning rate climbs briefly at the start, then falls smoothly towards zero, so the steps are large early on and careful at the end. Photos are flipped and turned at random, because land has no "up" from space. Their colours shift a little too, to imitate haze and season. See [`ml/train.py`](ml/train.py).

### Fine-tuning

The network starts from weights trained on ImageNet, a large set of everyday photos. It already knows edges, textures and shapes. I replaced its last layer with a new one for ten land types and kept training the whole network. The new layer learns four times faster than the rest, because it starts from nothing.

This is the biggest gain in the project: 97.3%, against 90.5% for the network trained from scratch. The two also differ in design and input size, so not all of that gap comes from the head start. Enlarging the photos from 64 to 224 pixels, the size the original weights were trained on, also helped: without the colour shifts, the same model went from 93.7% to 97.2%.

### Evaluation

The photos are split by longitude: training in the west, validation in the middle, testing in the east. In a random split, 23% of test photos touch or overlap a training photo, so the model is partly tested on places it has already seen. In this split none do, and every test photo is more than 5 km from the nearest training photo.

All choices use training and validation photos only. [`ml/evaluate.py`](ml/evaluate.py) is the only file that loads the test photos, and it is meant to run once.

Confidence is checked too: when the model says 80%, it should be right about 80% of the time. One number, fitted on validation photos, softens the scores before they are shown.

### The highlighted area

The network ends by averaging over the photo and applying one linear layer. That means its score for a land type is the average of the scores of each region, and the highlight shows those region scores. It is coarse, a 7 × 7 grid, and it shows what raised the score, which doesn't prove why.

### The 3D view

Nine times during training, I saved what the network makes of all 5,400 validation photos. UMAP turns each set into 3D positions, so photos the network finds alike sit close together. Only closeness matters: directions, and gaps between distant groups, mean little.

## Where it fails

- **Annual crops** are the hardest: it finds 87.0% of them. The most common mix-up is with orchard or vineyard.
- **Woods near Vienna.** I tried an earlier version on a full Sentinel-2 scene of Vienna, and it called much of the Vienna Woods pasture. A good score on EuroSAT doesn't carry over to every scene.
- **Anything outside the ten types.** It has no way to say "none of these", so a cloud or a desert still gets one of the ten answers.
- **Colour only.** It sees red, green and blue. Sentinel-2 records 13 bands, and some of the others separate plants better.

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

Claude Code wrote the code, ran the training and drafted this README. I set the goal and the rules: an untouched test set, a simple baseline, real numbers only. I also chose the design direction.

## Data and licences

- [EuroSAT](https://github.com/phelber/EuroSAT) by Helber, Bischke, Dengel and Borth, MIT licence. Contains modified Copernicus Sentinel data.
- Regional split as published with [TorchGeo](https://github.com/torchgeo/torchgeo).
- [Geist](https://github.com/vercel/geist-font) typeface, SIL Open Font License.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime), MIT licence.
