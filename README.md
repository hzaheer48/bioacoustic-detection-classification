# Deep Learning Architecture for Bioacoustic Detection and Classification

This repository provides a deep learning pipeline for **bioacoustic detection and classification** from audio recordings.
The architecture combines **YOLO-based detection** for detecting acoustic events in spectrograms with **ElasticAST** for classification of the detected events.

## Overview

The pipeline consists of two main deep learning components:

- **YOLO** — detects acoustic events in spectrograms and provides their temporal and frequency boundaries.
- **ElasticAST** — classifies the detected acoustic events into predefined classes.

This two-stage approach enables automated processing of long-duration bioacoustic recordings while separating the tasks of **event detection** and **event classification**.

## Pipeline

```text
Audio recordings
       ↓
Audio preprocessing
       ↓
Spectrogram generation
       ↓
YOLO-based detection
       ↓
Detected acoustic events
       ↓
ElasticAST classification
       ↓
Classified bioacoustic events
```

### Detection

The detection stage uses YOLO (You Only Look Once) to identify acoustic events represented in spectrograms. The model produces bounding boxes corresponding to detected events in the time-frequency domain.

### Classification

Detected events are subsequently passed to ElasticAST for acoustic event classification.
The two-stage architecture allows the detection and classification components to be trained and optimized independently.

## Applications

The pipeline is intended for applications including:

- Bioacoustic monitoring
- Animal sound detection
- Acoustic event classification
- Ecological monitoring
- Automated analysis of long-term audio recordings

## Repository Status

This repository is currently under development.
Source code, trained models, documentation, and example configurations will be added progressively.
The availability of trained models and example datasets depends on the applicable data-sharing permissions.

## Citation

If you use this software in your research, please cite the associated publication:

> Citation will be added upon publication.
