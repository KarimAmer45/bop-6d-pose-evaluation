# Result artifact policy

Only artifacts produced by a printed command may be added here. Use one directory per
measured machine/run and include the unedited `results.json`, CSV, plots, report, and
the exact command in a short README. Label fixture and real LM-O runs explicitly.

A measured real-data run is included under `lmo_cpu_windows_2026-08-12/`. Generate
a new CPU run with:

```bash
pose-eval eval --config configs/lmo_subset.yaml
```
