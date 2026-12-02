# S²-MAS paper and reported resources

[Complete revised manuscript PDF](S2_MAS_Paper.pdf) · [Release and source ZIP](https://github.com/KataDavidXD/s2-mas/releases/tag/paper-2026-12-02-4090d) · [LaTeX](main.tex) · [Household experiment source](household_experiment.tex) · [Figures](figures/) · [Plotting scripts](figure_code/) · [Reported aggregates](source_data/) · [arXiv v6](https://arxiv.org/abs/2610.27746v6) · [21 November 2026 release](https://github.com/KataDavidXD/s2-mas/releases/tag/paper-2026-11-21)

Replay revision, 2 December 2026. The purchase-funding results combine the recorded outcomes for 4.26 million households with a rerun of the other 7.74 million household pairs on RTX 4090 D GPUs. The experiment uses the same household panel, choice menus and accounting rules. [Replay scope](source_data/scale12m_replay_scope.csv) identifies the inputs to the revised estimates. [Original execution measurements](source_data/scale12m_execution.csv) give the historical throughput.

The YN names identify the compact encoder and 4B/9B decoder decision policies; training suffixes distinguish fixed-budget variants. The household experiment uses the head-only 200k 4B variant, whereas the selected main benchmark 4B uses LoRA plus its decision head.

The paper separates the 500M persona resource, completed 12M-household one-shot application and controlled state-writeback benchmarks. Section 7 adds standalone household consumption forecasts, fully rational and advised policies, income/wealth group MAE, information-timing tests and paired policy responses. Figures 10–13 and Tables 7–10 present these results. The repeated-decision sandbox remains supplementary.

The source package contains main.tex, household_experiment.tex, 00README.json and 21 figure PDFs. Compile main.tex twice with XeLaTeX using TeX Gyre Termes and TeX Gyre Heros. Figure files contain only display content and required rendering resources.

The public scripts cover aggregate figure reproduction, decision-model training/evaluation interfaces and independent synthetic companion generation. Household records and individual trajectories remain restricted; the GENESE/MAS engine implementation remains private. Component terms are linked in the repository README.


To reproduce the revised figures from the aggregate data, run from the paper directory with Python and Matplotlib installed.

    python figure_code/financial_training.py --data-dir source_data --output-dir figures
    python figure_code/scale12m.py --data-dir source_data --output-dir figures
    python figure_code/scale12m_heterogeneity.py --data-dir source_data --output-dir figures
