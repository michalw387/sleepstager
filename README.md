# SleepStager

A web app that detects sleep stages from overnight EEG recordings.

**Status:** early development. Nothing below is ready to use yet.

## Planned features

- Upload an EDF recording or pick a sample one
- Classify every 30-second epoch as W, N1, N2, N3 or REM
- Show a hypnogram and sleep statistics (total sleep time, efficiency, share of each stage)
- Export the results to CSV and JSON

## Planned stack

- **Model:** PyTorch, scikit-learn, MNE-Python, ONNX Runtime
- **Backend:** FastAPI, PostgreSQL, SQLAlchemy
- **Frontend:** React, TypeScript
- **Deployment:** Docker Compose, GitHub Actions

## Data

The model will be trained on the Sleep Cassette part of the
[Sleep-EDF Database Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) from PhysioNet
(Open Data Commons Attribution License v1.0). The dataset is not included in this repository.

> B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L. Oberyé. Analysis of a sleep-dependent
> neuronal feedback loop: the slow-wave microcontinuity of the EEG. IEEE-BME 47(9):1185-1194 (2000).

## Disclaimer

This is an educational project, not a medical device. Do not use it for diagnosis.
