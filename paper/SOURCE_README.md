# Reproducing the manuscript

The source includes the complete paper, two vector figures, plotting code, the aggregate results used in the displays, and an independent synthetic example of two payment plans.

## Build the PDF

Use XeLaTeX with TeX Gyre Termes and TeX Gyre Heros. From this directory run the following commands.

    xelatex main.tex
    xelatex main.tex

## Recreate the figures and check the accounts

With Python, NumPy and Matplotlib installed, run the following command from this directory.

    python plots.py

Figure 1 uses the repeated draws from the two-million-household panel and the separate state-coverage series. Figure 2 uses group errors on the 1,060-household forecast task. The corresponding CSV files are in `data/`. `interaction_subsampling.csv` gives the recovery of the four-group closing-cash contrast at each panel size. Each row of `illustrative_replay.csv` gives the opening balance, income, spending, payment and closing balance for one period of an independent synthetic example.

## Recompute from retained experiment outputs

`recompute.py` accepts `--credit-pairs`, `--purchase-moments` and `--forecast-zip`. Each option takes a local input path and can be run independently. Specify an output directory with `--output`. The program requires Python, NumPy and PyArrow.

The released aggregates support checks of group means, interactions, and the stated accounting identities. Repeating the original household choices and the household-level bootstrap requires the corresponding controlled inputs. The GENESE/MAS engine is private.
