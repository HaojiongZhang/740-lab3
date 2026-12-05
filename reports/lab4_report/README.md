# Combined Lab 4 report

Compile **lab4report.tex** as the main document. It uses template.tex,
references.bib, three included result-table sources, and figures/.
lab4report.pdf is the compiled copy.

The manuscript contains both workload studies, hypotheses, timing definitions,
complete coarse/fine LLM and original SR summary tables, independent
confirmation, graph reuse, thermal censoring, output diagnostics, natural-image
fidelity, measurement limits and deployment conclusions.

The current revision presents the experiment in past tense, with results and
their explanations kept together and shorter methods and captions. It explains
the role and limits of three exploratory runs, seven
additional confirmation runs, the 4/16/64-image reuse tests, and the three
photograph checks. These counts are practical checks of the stated hypotheses,
not a formal guarantee of statistical power or long-term reliability.

The layout uses standard ACM SIGCONF without reduced fonts, margins or spacing.
Part 1 occupies pages 1–3, Part 2 pages 4–7, and references page 8. The title and
abstract are included in Part 1's page count. Standard class metadata and helper
macros are in template.tex; the exact institutional logo asset was not supplied,
so the ecelogo macro is empty. Replace the author placeholder with actual team
names and emails before submission. No identities or measurements were invented.

Exploratory and confirmation cohorts are kept separate. QNN CPU worker counts
are not described as confined core counts. Stopped runs are censored rather than
treated as successful performance samples. Supplied CPU/GPU model estimates are
distinguished from total-board energy, which remains unmeasured.

Data sources are the retained lab4_llm_short, lab4_llm_fine,
lab4_super_resolution and lab4_confirmation measurement packets. Their audited
summaries and report-ready findings establish the numerical claims. The
manuscript is self-contained and does not require access to those directories.
