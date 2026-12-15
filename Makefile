# Shortcuts for Linux / macOS / Jetson (run from the repository root). Windows: use the uv commands in practice.md.
RUN ?= topcam20_v5
STEPS ?= 1500000
THREADS ?= 4

.PHONY: setup lock inspect train evaluate visualize export smoke

setup:
	bash scripts/setup_sac.sh

lock:
	uv lock

inspect:
	uv run python -m week12_sac.inspect_environment --reset-only
	uv run python -m week12_sac.inspect_environment --pitch-probe

train:
	uv run python -X faulthandler -u -m week12_sac.train --run-name $(RUN) --steps $(STEPS) --device cpu --threads $(THREADS)

evaluate:
	uv run python -m week12_sac.evaluate --run $(RUN) --model best --official --video

visualize:
	uv run python -m week12_sac.visualize --run $(RUN) --model best --seed 12

export:
	uv run python TermProject_12_SAC/tools/export_actor.py TermProject_12_SAC/sac_lab/outputs/$(RUN)/policy_best.zip TermProject_12_SAC/policies/policy_best.npz

smoke:
	rm -rf TermProject_12_SAC/sac_lab/outputs/smoke
	uv run python scripts/check_sac_env.py
	uv run python -m week12_sac.train --run-name smoke --steps 1000 --device cpu --threads $(THREADS)
	uv run python TermProject_12_SAC/tools/export_actor.py TermProject_12_SAC/sac_lab/outputs/smoke/policy_final.zip TermProject_12_SAC/policies/smoke.npz
