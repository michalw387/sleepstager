# sleepstager

A web app that detects sleep stages from overnight EEG recordings. Work in progress.

**[Open the demo](https://michalw387.github.io/sleepstager/)** - sample nights compared with a human expert.

![Sleep stages of one night: the model above, the expert below](docs/desktop.png)

<img src="docs/phone.png" alt="The same night on a phone" width="300">

This is an educational project, not a medical device.

## Run the full version

The demo shows results calculated in advance. To analyse your own recordings you need Docker, and
Python 3.14 to train the model.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -e . --constraint constraints.txt

# Download the recordings of 20 people (1.9 GB) and train the model
.venv/bin/python -m sleepstager.dataset
.venv/bin/python -m sleepstager.baseline --save models/baseline.joblib

docker compose up -d --wait
```

Then open http://localhost:8080.

On a server, set these in `.env` before the first start. Caddy gets the HTTPS certificate by itself.

```bash
SITE_ADDRESS=sleep.example.com
HTTP_PORT=80
HTTPS_PORT=443
POSTGRES_PASSWORD=letters-and-digits-only
```

## Development

Start only the database in Docker, and each of the other parts in its own terminal. The page is at
http://localhost:5173 and needs Node.js 22.

```bash
docker compose up -d --wait db
.venv/bin/alembic upgrade head

.venv/bin/python -m sleepstager.worker
.venv/bin/uvicorn --factory sleepstager.api:create_app
cd frontend && npm ci && npm run dev
```

## Data

The recordings come from [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) on
PhysioNet, available under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).

- B. Kemp, A. H. Zwinderman, B. Tuk, H. A. C. Kamphuisen, J. J. L. Oberyé. Analysis of a
  sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.
  *IEEE-BME* 47(9):1185-1194 (2000). https://ieeexplore.ieee.org/document/867928/
- T. Pollard, B. E. Moody, L. Lehman, B. Gow, C. Fernandes, C. Xie, A. Johnson, R. G. Mark, T. Heldt.
  PhysioNet as a global platform for biomedical research. *Nature Health* (2026).
  https://doi.org/10.1038/s44360-026-00096-z
- Dataset: https://doi.org/10.13026/C2X676

## License

The code is available under the [MIT License](LICENSE). The recordings have their own license, given above.
