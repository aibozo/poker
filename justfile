set shell := ["bash", "-lc"]

ci:
	uv run pre-commit run --all-files
	uv run pytest
	uv run mypy src tests
	@if [ -d logs/latest ]; then \
		uv run python -m tools.ci.check_bucket_alerts logs/latest; \
	fi

format:
	uv run black src tests
	uv run isort src tests

lint:
	uv run flake8 src tests

unit:
	uv run pytest tests/unit

property:
	uv run pytest tests/property


eval-holdem:
	uv run python -m tools.eval_runner --config configs/eval/holdem6max.yaml --log-dir logs/eval_holdem --out logs/eval_holdem/event.json

eval-kuhn:
	uv run python -m tools.eval_runner --config configs/eval/kuhn_native_smoke.yaml --log-dir logs/eval_kuhn_native_smoke --out logs/eval_kuhn_native_smoke/event.json

eval-leduc:
	uv run python -m tools.eval_runner --config configs/eval/leduc_native_smoke.yaml --log-dir logs/eval_leduc_native_smoke --out logs/eval_leduc_native_smoke/event.json

eval-universal-dev:
	uv run python -m tools.eval_runner --config configs/eval/universal_dev_small_smoke.yaml --log-dir logs/eval_universal_dev_small_smoke --out logs/eval_universal_dev_small_smoke/event.json
