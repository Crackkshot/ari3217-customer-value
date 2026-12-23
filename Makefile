.NOTPARALLEL:
.PHONY: install lint test validate gate build ci version
export APP_VERSION := $(shell python -c 'import tomllib;print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
version:
	@echo $(APP_VERSION)
install:
	python -m pip install -r requirements.txt -r requirements-production.txt
	python -m pip install --no-deps -e .
	python -m pip check
lint:
	python -m ruff check src tests scripts
test:
	python -m pytest -q
validate:
	python -c 'from customer_value.study import dataset; print(dataset()[-1])'
gate:
	python -c 'from customer_value.study import dataset,experiment; _,a,b,m=dataset(); experiment("ci",a,b,m)'
	python -m customer_value.gate artifacts/study/ci/scores.parquet
IMAGE ?= customer-value:$(APP_VERSION)
build:
	docker build -t $(IMAGE) .
	$(MAKE) smoke
.PHONY: smoke
smoke:
	docker run --rm $(IMAGE) python -c 'from pathlib import Path; import customer_value.inference; assert not Path("artifacts").exists(); assert not any(list(Path(".").rglob(p)) for p in ["*.joblib","*.parquet","*.csv",".env","*.ipynb"]);print("Clean application tree")'
ci: lint test validate gate build
