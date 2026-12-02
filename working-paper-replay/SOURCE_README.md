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

The purchase experiment compares two offers to the same 12 million households. `data/purchase_panel.csv` gives the two condition means, their paired difference and its reference interval. Monetary amounts use yuan per household. The default row gives percentages for the two levels and percentage points for their difference. `data/purchase_age65plus.csv` reports the number of older households that deferred under both conditions.

The four income and opening-debt groups in the purchase table can be reproduced with Python's standard library. The input contains household counts and the sums and squared sums of within-household spending and cash differences in cents. A fifth row accounts for all households with an unclassified income or debt band. Run this command to reproduce `purchase_cells.csv` and `purchase_interactions.csv`.

    python recompute.py --purchase-moments data/purchase_income_debt_moments.csv --output reproduced

`recompute.py` also accepts `--credit-pairs` and `--forecast-zip`. Each option takes a local input path and an output directory supplied with `--output`. The credit analysis requires NumPy and PyArrow. The forecast analysis requires NumPy.

The released aggregates support checks of group means, interactions, and the stated accounting identities. Repeating the original household choices and the household-level bootstrap requires the corresponding controlled inputs. The GENESE/MAS engine is private.
