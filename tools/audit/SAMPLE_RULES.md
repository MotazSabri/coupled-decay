# Audit sample (fixed before inspecting any repository, Nov 5 2026)
Group A: every unique GitHub repo linked as [code] in xialeiliu/Awesome-Incremental-Learning (README at clone time),
excluding survey/awesome-list repos. Year = venue year in the entry, else the section year.
Group B: 30 widely used baseline/method repos from 2017-2022 (task- and class-incremental), listed below.
Unit of analysis = repository. A repo "uses coupled Adam decay" if any training path constructs torch.optim.Adam
(or Adam from another framework with coupled L2) with a non-zero weight_decay, either as a literal, as a default
argument, or in a shipped config/script used for reported experiments. Verified manually for every flagged repo.
