# Lab 4 Part 2 report

`main.tex` uses the standard ACM `acmart` class with `sigconf`, without changing
font size, margins or spacing. `main.pdf` is the compiled report. The main text
and figures occupy at most four pages; references are separate.

`requirements.json` maps the handout's workload and reporting requirements to
the study. Missing energy/utilization/DRAM measurements are disclosed rather
than replaced by assumptions.

Regenerate numbers, stage tables and vector figures after recomputing summaries:

```bash
python workloads/6_super_resolution/summarize.py
python workloads/6_super_resolution/verify_results.py
python workloads/6_super_resolution/plot_results.py
tectonic --outdir reports/lab4_part2 reports/lab4_part2/main.tex
```

Matplotlib and NumPy are required for plots; an ACM-capable LaTeX installation
is required to compile the report. The source uses relative inputs so the
report folder is portable. PNG previews accompany the vector PDF figures.
