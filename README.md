# sleepstager

A web app that detects sleep stages from overnight EEG recordings.

**[Open the demo](https://michalw387.github.io/sleepstager/)** - sample nights compared with a human expert.

![Sleep stages of one night: the model above, the expert below](docs/desktop.png)

<img src="docs/phone.png" alt="The same night on a phone" width="300">

The app takes an EDF file with one night of EEG, gives every 30 seconds a sleep stage (wake, N1, N2,
N3 or REM) and shows a hypnogram, sleep statistics and how sure the model is.

This is an educational project, not a medical device.

## Results

Scores on full recordings, 22 nights of 11 people the models had never seen. This test set was used
once, after choosing the model:

| Model | Macro F1 | Kappa | Awakenings off by |
|---|---|---|---|
| Band powers with gradient boosting | 0.56 | 0.59 | 35 per night |
| **Convolutional network with context** | **0.79** | **0.84** | **9 per night** |

F1 of every stage:

| Model | Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| Band powers with gradient boosting | 0.92 | 0.33 | 0.70 | 0.44 | 0.39 |
| **Convolutional network with context** | **0.98** | **0.53** | **0.87** | **0.71** | **0.88** |

Macro F1 is the mean of these five values, so the rare N1 counts as much as wake. Accuracy would be
misleading: the recordings last about 20 hours and most of that is daytime wake.

All scores, with confusion matrices, are in [results/test.json](results/test.json) and
[results/validation.json](results/validation.json).

### Limitations

- N1 is the weakest stage. The network confuses it mostly with N2.
- The result depends on the person: macro F1 in the sleep period is between 0.58 and 0.82.
- The network misses short awakenings, so their number is only an estimate.
- It was trained on healthy people and one type of recorder. It needs the `EEG Fpz-Cz` channel at
  100 Hz. I have not tested it on recordings from other devices or on people with sleep disorders.

## How the model works

- **Data:** 153 nights of 78 people from Sleep-EDF, scored by experts. The split is by person: 56 for
  training, 11 for validation and 11 for the test. Both nights of a person are always in the same
  set. Otherwise the model would be tested on people it already knows.
- **Baseline:** gradient boosting on six numbers per epoch: the share of five frequency bands and the
  total power.
- **Network:** a 1D convolutional network turns the raw signal of each 30-second epoch into a vector.
  A bidirectional GRU then reads these vectors in order, because sleep stages follow each other in
  typical patterns.
- **Choosing the model:** ten configurations were written down before the first result, and the best
  macro F1 on the validation set won. Without context the best network got 0.76, with context 0.80,
  the baseline 0.63.

## Architecture

```mermaid
flowchart LR
    browser[Browser] --> caddy[Caddy<br>page, HTTPS, rate limit]
    caddy --> api[FastAPI]
    api --> db[(PostgreSQL<br>queue and results)]
    api --> files[/EDF files/]
    worker[Worker<br>ONNX Runtime] --> db
    worker --> files
```

The API saves the file, adds a job to the queue and answers at once. The worker takes jobs one at a
time, and the page asks for the status every second.

- **The queue is a PostgreSQL table** read with `FOR UPDATE SKIP LOCKED`. It needs no Redis or Celery,
  and a job whose worker died is taken again after a time limit.
- **Every analysis runs in its own process.** It can be stopped when it takes too long, and a crash or
  lack of memory fails one job, not the worker.
- **PyTorch is only for training.** The server runs the exported ONNX file, which gives the same stages
  on every validation epoch.
- **Privacy:** the file is deleted right after the analysis and the result after 24 hours. The server
  never receives the file name, which could identify a patient.
- **The demo is static.** It uses the same interface with saved results, so it is free and always works.

## Run the full version

The demo shows results calculated in advance. To analyse your own recordings you need Docker. The
trained model is in the repository.

```bash
mkdir -p data/sleep-edf
docker compose up -d --wait
```

Then open http://localhost:8080. The sample nights (240 MB) are optional and need Python 3.14:

```bash
python3.14 -m venv .venv
.venv/bin/pip install -e . --constraint constraints.txt
.venv/bin/python -m sleepstager.dataset --samples
```

On a server, set these in `.env` before the first start. Caddy gets the HTTPS certificate by itself.

```bash
SITE_ADDRESS=sleep.example.com
HTTP_PORT=80
HTTPS_PORT=443
POSTGRES_PASSWORD=letters-and-digits-only
```

To update, run `git pull` and `docker compose up -d --build --wait`.

## Troubleshooting

Start with these two commands. A healthy app shows `db`, `api`, `worker` and `web` as `Up`, and
`migrate` as `Exited (0)`.

```bash
docker compose ps -a
curl -i http://localhost:8080/health
```

| Symptom | Cause | What to do |
|---|---|---|
| `/health` returns 502 | The API is down | Read `docker compose logs --tail 50 api`, then `docker compose up -d --wait` |
| `/health` returns 503, "The database is unavailable" | PostgreSQL is down | Read `docker compose logs --tail 50 db`, then `docker compose up -d --wait` |
| `/health` returns 503, "The worker is not running", and analyses stay `queued` | The worker is down. `/health` notices it after 3 minutes, because a busy worker can be silent that long | Read `docker compose logs --tail 50 worker`, then `docker compose up -d --wait`. Waiting jobs are finished after the restart |
| `worker` keeps `Restarting` | It cannot start, for example the model file is missing | The reason is in its log. Restore the model with `git checkout models` |
| Uploads end with 507, "no space left" | The disk is full | Find what takes space with `df -h` and `docker system df`. Old build layers are usually the largest, `docker builder prune` removes them |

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

### Train the models

This needs all the recordings (7 GB). The chosen network trains in about 6 minutes on a laptop
RTX 4060, with slightly different scores every time.

```bash
.venv/bin/pip install -e . --group train --constraint constraints.txt
.venv/bin/python -m sleepstager.dataset
.venv/bin/python -m sleepstager.baseline
.venv/bin/python -m sleepstager.training context-5
.venv/bin/python -m sleepstager.export context-5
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
