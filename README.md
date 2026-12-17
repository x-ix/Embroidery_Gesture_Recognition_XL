### Introduction

Transformer-XL-based temporal encoder for binary gesture classification within the context of a real-time intelligent coaching system. Google’s MediaPipe was used to extract frame-wise hand landmarks from two fixed camera angles (top-down and bottom-up) capturing tambour embroidery sequences. These landmarks—21 keypoints per hand per view—were flattened, concatenated, and assembled into temporal matrices of shape (T, 126), where T denotes the sequence length and 126 results from stacking both camera perspectives.

The dataset consists of expert-performed embroidery gestures, split into perfect executions and intentional errors following predefined criteria. These were segmented and labelled to isolate target gestures as positive instances and unrelated motion as negative. The model architecture employs stacked Transformer-XL layers with relative positional encoding and a memory module to preserve long-range temporal dependencies. A feedforward classifier maps sequence encodings to gesture classes.

Inference is structured to simulate dual-camera video streams and can be adapted to live input with minimal modification. Training and evaluation were conducted using CUDA 11.8 and Python 3.11.11.


### Installation

1. Clone this repo:
```bash
git clone https://github.com/x-ix/Embroidery_Gesture_Recognition_XL.git
```
2. Install dependencies (please refer to [requirements.txt](requirements.txt)):
```bash
pip install -r requirements.txt
```

### Usage
```
Usage:
        inference.py - You can run this straight away to see performance with the included
                       pre-trained model, this file has been configured to assist with
                       integration into a larger application thus has not been optimised
                       for individual execution, that being said if testing model performance
                       on other video data is desired, simply change the input paths and
                       execute.



        Dataset has already been included but if you would like to recreate it anyway follow
        the execution order below:

                constructor.py - Downloads and upacks required video data (2.4gb)


                landmarks.py - Extracting Hand Landmarks, also provides annotated output
                               for visual clarity which can be toggled off in the switches


                dataset.py - Manipulates data and constructs into final dataset, also
                             conducts some basic exploration


                dataset_analysis.py - Optional, exploratory data analysis, go back and
                                      forth between this and altering dataset.py if
                                      applying your own changes to the dataset's constructors
                                      or just to see what the data is like.



        train.py - Training script, hyperparameters can be changed at the top, remember to
                   reflect hyperparameter changes in inference.py. If seeking to tune
                   hyperparameters set HPTUNING to True which will activate k-fold cross
                   validation and disable model output. Optimiser testing can also be
                   activated by setting both HPTUNING and OTUNING to True. If these are
                   False, regular training and saving will occur.

```


### Important Notes

- Run commands from within the project's root directory (Embroidery_Gesture_Recognition_XL)

- During inference the model recieves and analyses matrices of the form (1,126), this has been implemented in inference.py already.

- norm_stats.pt contains the mean and std used during training and has been applied to input matrices just prior to inference, if adapting the algorithm please retain this normalisation for accurate model performance.

- The video files "Top-Down" and "Bottom-up" are used to simulate dual channel streaming and can be swapped out with either a live feed or video files of upward stitches with similar perspectives.

- I haven't tested this using cuda nor python versions outside of 11.8 and 3.11.11 respectively, thus cannot comment on the programs functionality outside of those environments.



### Evaluation update (December 2026)

An earlier version augmented the dataset before splitting it, so an augmented copy of a clip could land in training while the clip itself, or another copy of it, sat in validation. Validation was partly scoring near-duplicates of training data, and 95 of the 150 rows it scored were augmented copies, not real recordings.

The fix: `dataset.py` now records which real clip each row comes from (`source` and `augmented` columns in `Augmented_Dataset.parquet`), `train.py` splits by clip so a clip and its copies always stay on the same side, and validation scores real clips only. `test_split.py` checks this.

| Evaluation | Mean 5-fold accuracy | Mean F1 |
|---|---|---|
| Before: rows split regardless of clip | 0.94 to 0.95 | 0.94 to 0.95 |
| After: split by clip, 55 real clips | 0.91 to 0.93 | 0.92 to 0.93 |

The leak inflated accuracy by about two points, so the model was not simply memorising copies. With 55 real clips each clip is worth about 1.8 points, so treat these figures as approximate: the after range is the same code under PyTorch 2.0.1 and a newer build, one clip apart.

The version submitted for assessment is commit [`2a57544`](https://github.com/x-ix/Embroidery_Gesture_Recognition_XL/tree/2a57544e316becd29890db81fd9b8b05d43e19b9). `best_model.pt` and `normalisation_stats.pt` were retrained on the clip-level split (Python 3.11.11, PyTorch 2.0.1, CPU): 9 of its 11 held-out clips were classified correctly, and on the bundled test case it agreed with the previous model on 51 of 52 frames.

### Training matches live inference (December 2026)

`inference.py` classifies one frame at a time and carries the previous 40 frames as memory. Training did something different, so the model never learnt what it runs live:

- Training read each clip's prediction from the last position of the padded batch, which for most clips is padding rather than the clip's last frame.
- Training passed each whole clip at once with a memory of zeros, and every frame could see every other frame, later ones included. Live, a frame sees itself and the 40 before it.
- Memory kept each layer's output instead of its input, so live, each layer attended over states from the layer above.
- The relative position table was laid out transposed. One frame at a time (live) this changes nothing; with whole clips (training) it scrambled positions.

The fix, identical in `train.py` and `inference.py`: training passes each clip through a causal 40-frame window, so every frame sees exactly what streaming with a 40-frame memory gives it; the prediction is read at each clip's own last frame; memory keeps each layer's input; and the position table is the right way round. Hyperparameters are unchanged. `test_stream.py` checks that a padded training batch gives the same probabilities, to within 1e-5, as `inference.py` streaming each clip frame by frame (clips of 1, 5, 41 and 130 frames).

Scored the way `inference.py` runs (each held-out real clip streamed frame by frame, prediction read at its last frame), 5-fold split by clip, mean of five repeats with different seeds:

| Evaluation | Before | After |
|---|---|---|
| Strict | 0.873 | 0.895 |
| Optimistic | 0.880 | 0.909 |

Strict trains on three folds, stops early on a fourth and scores the fifth, so the scored clips play no part in training. Optimistic stops early on the scored fold, as `train.py` does. The previous section's figures scored padded batches rather than the live stream, which is why they are higher.

These five repeats were held back while choosing the change. On three earlier repeats the fix was compared with longer patience, keeping the best epoch, a higher learning rate, training on each clip's last ten frames, frame-to-frame velocity as extra input, a summary token, and a two-layer GRU. Only velocity with longer patience scored higher than the fix on both measures; on the held-back repeats it finished one clip behind the fix under strict, the measure the choice rested on, so the fix ships alone. The GRU scored lowest of everything tried: 0.848 strict and 0.867 optimistic, against 0.885 and 0.909 for the unchanged Transformer-XL. Read the strict gain with care: it is about one clip in 55, and on the three earlier repeats the fix was 1.2 points below before under strict. The optimistic score, which is how `train.py` picks its model, rose on both sets of repeats.

`best_model.pt` is retrained with the fix (`python train.py`, same seed and split, Python 3.11.11, PyTorch 2.0.1, CPU); `normalisation_stats.pt` is unchanged because the split is. Streamed, it classifies 9 of its 11 held-out clips correctly, as the previous weights do. On the bundled test case it reports the gesture from the first frame, the previous weights from the sixth. The classifier still takes about 1 ms per frame on its own, and `inference.py` averages about 40 ms per frame on a 4-core cloud CPU.



### Miscellaneous
Contents of [requirements.txt](requirements.txt):
```
--index-url https://download.pytorch.org/whl/cu118
torch==2.0.1
torchvision==0.15.2
torchaudio==2.0.2


--extra-index-url https://pypi.org/simple
mediapipe==0.10.21
pytorch-lamb==1.0.0
transformers==4.31.0
wandb==0.20.1
numpy==1.26.4
scipy==1.15.3
scikit-learn==1.7.0
pandas==2.1.4
matplotlib==3.10.3
seaborn==0.13.2
tqdm==4.67.1
opencv-python==4.11.0.86
pyarrow==20.0.0
```


### Closing Notes
Performance is okay but still needs improvement.
