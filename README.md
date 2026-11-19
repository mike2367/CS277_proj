# CS277 project

- [CausalStock-TI proposal](docs/CausalStock_TI_Chinese_Proposal.pdf) defines structured event extraction and time-to-significant-abnormal-return prediction. The RFC-Bench runs below are a separate benchmark, not results for CausalStock-TI.
- [RFC-Bench protocol](docs/pipeline_design_26-11-06.md) documents reference-free manipulation detection and paired edit diagnosis.

## RFC-Bench layout

| Location | Role |
| --- | --- |
| [`src/tasks/rfc_bench/`](src/tasks/rfc_bench/) | Importable Python modules and batch entry points |
| [`src/notebooks/analysis/rfc_bench/surface_analysis.ipynb`](src/notebooks/analysis/rfc_bench/surface_analysis.ipynb) | Data inspection and surface-feature controls |
| [`src/notebooks/baselines/rfc_bench/detection_experiments.ipynb`](src/notebooks/baselines/rfc_bench/detection_experiments.ipynb) | Task 1: reference-free detection |
| [`src/notebooks/baselines/rfc_bench/comparative_diagnosis.ipynb`](src/notebooks/baselines/rfc_bench/comparative_diagnosis.ipynb) | Task 2: paired diagnosis |
| `data/` and `output/` | Local datasets and saved runs (not tracked by Git) |

Open the notebooks with a Python kernel from the repository or the notebook directory. They read retained local evidence; the detection notebook defaults to an evaluator dry run. Run batch modules from the repository root with `python -m src.tasks.rfc_bench.<module>`.
