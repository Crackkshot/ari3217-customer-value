# ARI3217 • Customer value at a gift wholesaler

Which 200 accounts deserve a call before Christmas? This project evaluates buyer propensity, future revenue and lapsed run-rate. Managers decide how to allocate one quarterly contact budget. Item-based product recommendations run separately.

[Entry 2 handover](docs/entry2_handover.md) · [Model card](docs/model_card.md) · [Gate](docs/decisions/001-gate.md) · [Monitoring](docs/monitoring.md) · [History](docs/provenance.md)

[Passing release](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51391151490) · [Intentional validation failure](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51391151467) · [Code-only image](docs/entry2_handover.md#container-release)

## Local reproduction

Use Linux, Python 3.14.4, Git, Make, curl, libgomp and a running Docker engine. In a clean checkout run the following in Bash.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
make install
python scripts/acquire.py
export CUSTOMER_PSEUDONYM_KEY=ari3217-task13-demo-key
make -j8 ci
python -m customer_value.train --output artifacts
python -m customer_value.study
python -m customer_value.intervals
```

The public demonstration key reproduces a teaching benchmark. Treat pseudonyms as linkable. Never use live customer data or publish inputs, outputs, fitted bundles, credentials or audit records. Results are written to ignored directories. The inference image requires read-only private inputs at runtime. To use the API locally, create an ignored .env from .env.example with two unique, URL-safe local passwords, then run `APP_VERSION=$(make -s version) docker compose up -d --build` after training. The service health route is http://127.0.0.1:8000/health.

## Isolated tracking and registry

Run in a fresh checkout after data acquisition. Keep Git clean. In another terminal at the project root start the local service. Keep the same working directory across restarts.

```bash
python3.14 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r requirements-tracking.txt
mkdir -p artifacts
mlflow server --backend-store-uri sqlite:///artifacts/tracking.db --artifacts-destination "$PWD/artifacts/store" --host 127.0.0.1 --port 5051 --workers 2
```

Then use the following commands in the first terminal. Use only a trusted, isolated registry. The demonstration creates versions and moves aliases. Use a fresh database for a new demonstration. The optional compose.tracking.yaml provides a separate PostgreSQL alternative on the same port.

```bash
source .venv-ml/bin/activate
export PYTHONPATH=src
export MLFLOW_TRACKING_URI=http://127.0.0.1:5051
python -m customer_value.tracking
python -m customer_value.registry
python -m customer_value.drift
```

Expect new timestamps, run IDs and Git provenance on each checkout. Compare the aggregate results in artifacts/study with evidence/entry2. The supplied notebook and assignment documents are excluded. [D. Chen, Online Retail II, UCI](https://doi.org/10.24432/C5CG6D) via [Kaggle CSV](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci). Downloaded bytes and customer-sorted CSV serialization must match the pinned hashes. Stop if the mirror changes or requires authentication. The benchmark was evaluated previously.
