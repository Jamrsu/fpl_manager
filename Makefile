# --- Makefile for fpl_manager (script-based) ---

# Config
PY ?= python
PIP ?= pip
VENV ?= venv
LOGDIR ?= logs
HORIZON ?= 3
BUDGET ?= 100.0
FORMATION ?=
LOOKAHEAD ?= 6
MINUTES_WEIGHT ?= 0.25
METRIC ?= ep
TC ?=
BB ?=
SIM ?=
REOPT ?=
CHIPWEEK ?= 0


# Use venv if present
ifeq ("$(wildcard $(VENV)/bin/python)","")
PYTHON := $(PY)
PIPCMD := $(PIP)
else
PYTHON := $(VENV)/bin/python
PIPCMD := $(VENV)/bin/pip
endif

.PHONY: help venv install logs fetch fetch-force features preview top topall clean-logs

help:
	@echo "Targets:"
	@echo "  make venv              # create Python venv (./venv)"
	@echo "  make install           # install requirements into venv"
	@echo "  make fetch             # fetch today's snapshot (idempotent)"
	@echo "  make fetch-force       # fetch and overwrite today's snapshot"
	@echo "  make features          # export processed tables (HORIZON=$(HORIZON))"
	@echo "  make preview           # first 20 processed players"
	@echo "  make top POS=MID N=15  # top N by ep_next for a position"
	@echo "  make topall N=10       # top N by ep_next for all positions"
	@echo "Vars: PY, PIP, VENV, LOGDIR, HORIZON"

venv:
	@test -d $(VENV) || $(PY) -m venv $(VENV)
	@echo "✅ venv ready: $(VENV)"

install: venv
	$(PIPCMD) install -r requirements.txt
	@echo "✅ deps installed"

logs:
	@mkdir -p $(LOGDIR)

fetch: logs
	$(PYTHON) -m data.fetcher all >> $(LOGDIR)/fetch.log 2>&1
	@echo "✅ fetched (see $(LOGDIR)/fetch.log)"

fetch-force: logs
	$(PYTHON) -m data.fetcher all --force >> $(LOGDIR)/fetch.log 2>&1
	@echo "✅ fetched with --force (see $(LOGDIR)/fetch.log)"

features: logs
	$(PYTHON) -m data.make_features --horizon $(HORIZON) >> $(LOGDIR)/features.log 2>&1
	@echo "✅ features exported (horizon=$(HORIZON)) → see $(LOGDIR)/features.log)"

preview:
	PYTHONPATH=. $(PYTHON) scripts/preview.py --horizon $(HORIZON)

# Usage: make top POS=MID N=15
top:
	PYTHONPATH=. $(PYTHON) scripts/top.py --pos $(POS) --n $(N) --horizon $(HORIZON)

# Usage: make topall N=12
topall:
	PYTHONPATH=. $(PYTHON) scripts/topall.py --n $(N) --horizon $(HORIZON)

clean-logs:
	@rm -f $(LOGDIR)/*.log || true
	@echo "🧹 logs cleared"

# Optimize squad + XI (+ bench) with optional chips
optimize:
	PYTHONPATH=. $(PYTHON) scripts/optimize.py \
	  --budget $(BUDGET) --horizon $(HORIZON) --minutes-weight $(MINUTES_WEIGHT) \
	  --formation "$(FORMATION)" --metric $(METRIC) \
	  $(if $(SIM),--simulate-xi,) $(if $(REOPT),--reopt-squad,) \
	  $(if $(TC),--triple-captain,) $(if $(BB),--bench-boost,) \
	  --chip-week $(CHIPWEEK)
# Simulate chip scheduling across future GWs
chips:
	PYTHONPATH=. $(PYTHON) scripts/schedule_chips.py --lookahead $(LOOKAHEAD) --minutes-weight $(MINUTES_WEIGHT)

.PHONY: train predict

train:
	PYTHONPATH=. $(PYTHON) scripts/train_predictor.py --lookback 5

predict:
	PYTHONPATH=. $(PYTHON) scripts/predict_next.py


