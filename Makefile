PY := .venv/bin/python
KAGGLE_USER ?= KAGGLE_USER

.PHONY: setup test lint selfcheck dry-run demo rehearsal-metal rehearsal-export serve-joint report report-mock report-metal report-export report-joint report-nvidia \
        kind-check observability-up observability-check observability-down kaggle-bundle kaggle-dry-run nvidia-run

setup:            ## environment and tokenizer files of the pinned model revision
	uv sync --frozen --python 3.12
	$(PY) -m vlab.fetch_tokenizer

test:             ## no GPU and no Docker needed
	.venv/bin/pytest

lint:
	.venv/bin/ruff check .

selfcheck:        ## delay added by the client at three times the highest planned rate
	$(PY) -m vlab.selfcheck --max-rate 20 --duration 30 --out results/selfcheck/selfcheck.json

dry-run:          ## the NVIDIA plan, short, on the local stub
	$(PY) -m vlab.runner plans/t4.yaml --dry-run --out .work/dry-run
	$(PY) -m vlab.report .work/dry-run

demo:             ## measure the stub, whose capacity is known in advance, and rebuild its report
	$(PY) -m vlab.runner plans/mock.yaml --out results/mock
	$(PY) -m vlab.report results/mock

rehearsal-metal:  ## the protocol on a real engine of this Mac, about half an hour, nothing else running
	$(PY) -m vlab.runner plans/metal.yaml --out results/metal

rehearsal-export:  ## the real requests of renewal-agent-n8n on this Mac, three runs, about 45 minutes
	$(PY) -m vlab.runner plans/metal-export-3b.yaml --out results/metal-export-3b
	$(PY) -m vlab.runner plans/metal-export.yaml --out results/metal-export
	$(PY) -m vlab.runner plans/metal-agent-3b.yaml --out results/metal-agent-3b

serve-joint:      ## vLLM for the n8n stand on port 8000, /metrics saved every second, Ctrl+C to stop; NAME=<run>
	$(PY) -m vlab.serve plans/metal-export-3b.yaml --out results/$(NAME)

report: report-mock report-metal report-export report-joint report-nvidia  ## every report, the picture and the numbers of the README, from saved results
	$(PY) -m vlab.pages README.md
	$(PY) -m vlab.pages STATUS.md

report-mock:
	$(PY) -m vlab.report results/mock

report-metal:
	$(PY) -m vlab.report results/metal
	$(PY) -m vlab.figure results/metal

report-export:
	$(PY) -m vlab.report results/metal-export-3b
	$(PY) -m vlab.report results/metal-export
	$(PY) -m vlab.report results/metal-agent-3b

report-joint:
	$(PY) -m vlab.joint results/joint

report-nvidia:    ## refuses to work without nvidia-smi output in the environment record
	$(PY) -m vlab.report results/nvidia-t4

kind-check:       ## the chart on a throwaway kind cluster, the stub in place of vLLM
	$(PY) scripts/kind_check.py

observability-up: ## Grafana on 127.0.0.1:13000, Prometheus on 127.0.0.1:19090
	docker compose -f compose.observability.yaml up -d --wait

observability-check:  ## every panel has data; needs observability-up and a loaded vLLM on port 8000
	$(PY) scripts/dashboard_check.py

observability-down:
	docker compose -f compose.observability.yaml down

kaggle-bundle:    ## one script for a Kaggle T4 and a notebook for Colab, nothing is sent
	$(PY) kaggle/build.py --user $(KAGGLE_USER)

kaggle-dry-run: kaggle-bundle  ## the built script itself, on the stub
	VLAB_DRY_RUN=1 VLAB_WORK=$(CURDIR)/.work/kaggle VLAB_OUT=$(CURDIR)/.work/kaggle-out $(PY) kaggle/build/vllm-serving-lab-t4.py

nvidia-run:       ## a rented Linux machine with one NVIDIA card and Docker
	mkdir -p results/nvidia-t4/bench
	$(PY) -m vlab.runner plans/t4.yaml --engine compose --out results/nvidia-t4
	$(PY) -m vlab.report results/nvidia-t4
