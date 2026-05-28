.PHONY: install data train eval test serve docker-up clean

PYTHONPATH := src
export PYTHONPATH
export KMP_DUPLICATE_LIB_OK := TRUE

install:
	pip install -r requirements.txt

data:
	python scripts/generate_sample_data.py --output data/processed

movielens:
	python scripts/prepare_movielens.py --output data/processed --config configs/movielens.yaml

train:
	python -m recsys.training.train --project-root .

train-movielens:
	python -m recsys.training.train --project-root . --config configs/movielens.yaml

finetune-movielens:
	python -m recsys.training.train --project-root . --config configs/movielens.yaml --finetune --finetune-epochs 8

tmdb-ids:
	python scripts/add_tmdb_to_items.py

eval:
	python -m recsys.training.evaluate --project-root . --config configs/movielens.yaml --save

eval-quick:
	python -m recsys.training.evaluate --project-root . --config configs/movielens.yaml --max-users 80 --save

posters:
	PYTHONPATH=src python scripts/cache_posters.py

posters-quick:
	PYTHONPATH=src python scripts/cache_posters.py --limit 200

register-model:
	python scripts/register_model.py --project-root .

index:
	python scripts/build_index.py --project-root .

test:
	pytest tests/ -v

serve:
	python -m recsys.serving.app --project-root . --config configs/movielens.yaml

redis-up:
	docker compose up redis -d

redis-down:
	docker compose stop redis

serve-with-redis: redis-up
	@echo "Waiting for Redis..."
	@sleep 2
	python -m recsys.serving.app --project-root . --config configs/movielens.yaml

docker-up:
	docker compose up --build

clean:
	rm -rf artifacts/*.pt artifacts/*.index artifacts/*.npy mlruns data/processed/*.parquet
