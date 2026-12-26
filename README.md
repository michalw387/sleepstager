# sleepstager

A web app that detects sleep stages from overnight EEG recordings. Work in progress.

**[Open the demo](https://michalw387.github.io/sleepstager/)** - sample nights compared with a human expert.

![Sleep stages of one night: the model above, the expert below](docs/desktop.png)

<img src="docs/phone.png" alt="The same night on a phone" width="300">

This is an educational project, not a medical device.

## Run the full version

The demo shows results calculated in advance. To analyse your own recordings you need Python 3.14,
Node.js 22 and Docker.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -e .
docker compose up -d --wait
.venv/bin/alembic upgrade head

# Download the recordings of 20 people (1.9 GB) and train the model
.venv/bin/python -m sleepstager.dataset
.venv/bin/python -m sleepstager.baseline --save models/baseline.joblib
```

Then start each of these in its own terminal and open http://localhost:5173:

```bash
.venv/bin/python -m sleepstager.worker
.venv/bin/uvicorn --factory sleepstager.api:create_app
cd frontend && npm ci && npm run dev
```

## Data

The recordings come from [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) on
PhysioNet, available under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
