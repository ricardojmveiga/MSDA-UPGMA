# One target per figure or table of the main text.
#
# Each target recomputes the item from the result files shipped in this repository
# (see scripts/reproduce.py). The step from the embeddings to those files is listed,
# script by script, in reproduction_manifest.json.

PYTHON ?= python3

.PHONY: all tab1 tab2 tab3 tab4 tab5 fig1 fig2 fig3 test

all: tab1 tab2 tab3 tab4 tab5 fig3

tab1:
	$(PYTHON) scripts/reproduce.py tab1

tab2:
	$(PYTHON) scripts/reproduce.py tab2

tab3:
	$(PYTHON) scripts/reproduce.py tab3

tab4:
	$(PYTHON) scripts/reproduce.py tab4

tab5:
	$(PYTHON) scripts/reproduce.py tab5

fig1:
	@echo "Fig. 1 shows example images of the dataset. The images are not redistributed, so the figure is not rebuilt here."

fig2:
	@echo "Fig. 2 is the diagram of the pipeline. It is a drawing, not the output of a script."

fig3:
	$(PYTHON) scripts/reproduce.py fig3 --out build/fig_backbone_scaling

test:
	$(PYTHON) -m pytest -q
