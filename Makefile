.PHONY: install install-embeddings test ingest ask eval ablate clean

install:
	python -m pip install -r requirements-dev.txt
	python -m pip install -e .

install-embeddings:
	python -m pip install -r requirements-embeddings.txt

test:
	python -m pytest

ingest:
	python -m arabic_rag.cli ingest --config configs/full.json

ask:
	python -m arabic_rag.cli ask "ما هي إدارة الجودة الشاملة؟" --config configs/full.json

eval:
	python -m arabic_rag.cli eval --config configs/full.json

ablate:
	python -m arabic_rag.cli ablate --presets configs/ablation.json

clean:
	rm -rf artifacts reports/tmp .pytest_cache
