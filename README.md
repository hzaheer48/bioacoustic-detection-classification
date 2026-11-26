# Two-Stage Killer Whale Call Detection and Classification

Inference code and trained models for a two-stage pipeline that finds killer whale calls in long recordings and assigns each call a call type.

1. **Detection (YOLO26).** The recording is split into 5 s windows with a 2.5 s hop. Each window is converted into an RGB image (log-Mel spectrogram, MFCCs, and the delta of the log-Mel spectrogram), and YOLO marks the start and end of each call. Overlapping detections from neighbouring windows are merged by temporal non-maximum suppression (IoU 0.3). Boxes are placed in time only; the detector does not estimate the frequency range of a call.
2. **Classification (ElasticAST).** Each detected segment is resampled to 24 kHz, band-pass filtered (300–11,000 Hz), and classified by ElasticAST, which accepts segments of any length. A segment is only labelled when the most likely class has a probability of at least 0.5.

The output is one [Audacity](https://www.audacityteam.org/) label file per recording, with the start time, end time, and call type of each detected call. The files can also be opened in Avisoft.

Call types: K1, K4, K5, K7, K10, K12, K13, K14, K17, K21, K27, and a noise class.

## Models

| File | Detector training data (name in the paper) |
|---|---|
| `models/yolo/dataset_A_synthetic.pt` | Dataset A: synthetic recordings |
| `models/yolo/dataset_B_target_domain.pt` | Dataset B: target-domain real recordings |
| `models/yolo/dataset_AB.pt` | Dataset A + Dataset B |
| `models/yolo/dataset_C_independent.pt` | Dataset C: independent real recordings (default) |
| `models/elasticast/elasticast_24k_ssast.pth` | ElasticAST classifier, 24 kHz, SSAST pretraining |

The ElasticAST weights (351 MB) are too large for the repository. Download `elasticast_24k_ssast.pth` from the [Releases](../../releases) page and place it in `models/elasticast/`.

## Installation

```bash
git clone https://github.com/hzaheer48/bioacoustic-detection-classification.git
cd bioacoustic-detection-classification
pip install -r requirements.txt

# ElasticAST model code from the original authors (Feng et al., 2024)
git clone https://github.com/JiuFengSC/ElasticAST.git
cd ElasticAST && git checkout da75493 && cd ..
```

## Usage

```bash
python run_pipeline.py --input path/to/recordings --output predictions --elasticast-src ElasticAST/src
```

Options:

- `--input`: a `.wav` file or a folder of `.wav` files
- `--detector`: `A`, `B`, `AB`, or `C` (default `C`)
- `--device`: `cuda` or `cpu` (default: GPU if available)
- `--keep-rejected`: also write segments below the classifier threshold, labelled `Garbage`, with their confidence

On a laptop with an NVIDIA GeForce RTX 4060 GPU, one hour of audio takes about 2 minutes. Without a GPU, it takes about 5 minutes.

## Data

The recordings and annotations used to train and evaluate the models are not included, because the recording locations are sensitive. Requests for data access can be directed to the authors.

## Third-party code and licences

- Detection uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- Classification uses the ElasticAST model code of [Feng et al. (2024)](https://github.com/JiuFengSC/ElasticAST), which is not redistributed here.

## Citation

If you use this code or the models, please cite the associated publication (details will be added upon publication).
