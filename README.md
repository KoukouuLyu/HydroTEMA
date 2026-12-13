# HydroTEMA

**HydroTEMA** (*Hydrological Transfer of Experience via Multi-Agents*) is an open-source multi-agent framework for the automated construction and local structural revision of differentiable hybrid hydrological models via cross-basin experience transfer.

## Overview

HydroTEMA unifies conceptual process modules, recurrent neural backbones, and physical constraints within a typed, editable differentiable computational graph. Four specialised LLM agents—**Planner**, **Experimenter**, **Evaluator**, and **Navigator**—retrieve historical design, diagnostic, and revision cases from hydrologically similar source basins and iteratively refine basin-specific architectures under a verified differentiable module library and trajectory-aware progressive training.

### Repository layout

| Path | Description |
| --- | --- |
| [`src/hydroautoscientist/`](src/hydroautoscientist/) | Core framework: [agents](src/hydroautoscientist/agents/), [experience memory](src/hydroautoscientist/memory/), [graph search](src/hydroautoscientist/search/), and [experimentation](src/hydroautoscientist/experimentation/) |
| [`config/`](config/) | Registered [differentiable module library](config/module_library.yaml), action/process registries, and [example LLM configuration](config/project_config.yaml.example) |
| [`experiments/paper/`](experiments/paper/) | CAMELS-US benchmark configurations, reported result tables, and offline verification scripts |
| [`scripts/`](scripts/) | Data preparation, feature extraction, and study execution utilities |
| [`docs/`](docs/) | [Reproducibility guide](docs/REPRODUCIBILITY.md) and reference dependency list |
| [`tests/`](tests/) | Automated unit and contract test suite |
| [`vendor/`](vendor/) | Bundled NeuralHydrology components ([BSD 3-Clause](vendor/NEURALHYDROLOGY_LICENSE)) |

*Note: The Python distribution retains its internal package name `hydroautoscientist` (CLI entry point: `has`) for backward compatibility.*

## Installation

From the repository root on macOS or Linux (Python 3.10+):

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[study,dev,bohb]'
has --help
```

Run `python -m pytest -q` to verify the installation. See [`config/project_config.yaml.example`](config/project_config.yaml.example) for configuring LLM provider credentials via environment variables.

## Reproducing the paper summaries

All headline metrics reported in the CAMELS-US evaluation (100 target basins, 100 disjoint source basins, 8 compared methods, and 2,837 flood events) can be verified offline using only the Python standard library:

```sh
python3 -I experiments/paper/reproduce.py --check
```

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the full experimental protocol, native CAMELS-US data preparation, dry-run job inspection, and optional daily hydrograph verification.

## Citation

If you use HydroTEMA or the study materials in your research, please cite:

> Lv, Z., Feng, J., Li, X., Zhou, S., Lu, J., Shao, P., Ding, Y., Zhao, X. *Automated construction of differentiable hybrid hydrological models by transferring modelling experience across basins: A multi-agent approach* (manuscript submitted to *Journal of Hydrology*).

## License

Released under the [MIT License](LICENSE) © 2026 HydroTEMA contributors. Bundled NeuralHydrology components retain their [BSD 3-Clause License](vendor/NEURALHYDROLOGY_LICENSE). External datasets (e.g., CAMELS-US) remain subject to their respective providers' terms.
