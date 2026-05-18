.PHONY: test test-unit test-integration lint install

install:
	pip install -r requirements.txt --break-system-packages

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

lint:
	python -m py_compile src/agent/*.py src/data/*.py src/training/*.py src/evaluation/*.py src/utils/*.py

count-tests:
	grep -r "^def test_" tests/ | wc -l
