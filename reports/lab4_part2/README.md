# Lab 4 Part 2 report

This PDF describes the original 99-run exploratory study, with the CPU-affinity
interpretation corrected. It is not a final report integrating the additional
confirmation and reuse data; that evidence and its report-ready interpretation
are in `results/lab4_confirmation/FINDINGS.md`.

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

The CPU labels count QNN worker processes. A follow-up affinity audit showed
that backend compute helpers can expand to cores 0–7 despite the main thread's
requested mask; CPU1 is not a strict single-core result. The source and plots
include this correction. The numerical tables in this report describe the
original 99-run exploration; additional confirmation, graph reuse, natural-image
and real-text evidence is documented in `results/lab4_confirmation/FINDINGS.md`.
