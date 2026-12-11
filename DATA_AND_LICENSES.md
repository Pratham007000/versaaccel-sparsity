# Models, datasets and tools: sources and licences (checklist E6)

Licences are taken from each Hugging Face hub entry's metadata (checked 2026-12-04) or from the
project's own repository. Revisions are pinned in `requirements.txt`. No model weights or dataset
files are redistributed in this repository; scripts download them.

| Item | Used for | Source | Licence | Note for the paper |
|:--|:--|:--|:--|:--|
| ResNet-50 (IMAGENET1K_V2) | traces, §2–§2.9 | torchvision | torchvision code BSD-3-Clause; weights trained on ImageNet | cite He et al. 2016; ImageNet terms are non-commercial research |
| MobileNetV2 (IMAGENET1K_V2) | B9 | torchvision | as above | cite Sandler et al. 2018 |
| bert-base-uncased | traces, §2–§2.9 | HF `google-bert/bert-base-uncased` | Apache-2.0 | cite Devlin et al. 2019 |
| oBERT-12 90% unstructured, MNLI | §2.9h, paper Table I | HF `RedHatAI/oBERT-12-downstream-pruned-unstructured-90-mnli` (formerly Neural Magic) | none stated on the model card; used unchanged, weights not redistributed | cite Kurtic et al., EMNLP 2022 |
| OPT-125m | B9 | HF `facebook/opt-125m` | "other": OPT-175B licence agreement (non-commercial research) | cite Zhang et al. 2022; research use only |
| TinyLlama-1.1B (v1.1) | C4, §2.9c–d | HF `TinyLlama/TinyLlama_v1.1` | Apache-2.0 | cite Zhang et al. 2024 (TinyLlama) |
| Imagenette (val, 320 px) | ResNet/MobileNet inputs | torchvision `Imagenette` (fast.ai) | Apache-2.0 (images are an ImageNet subset) | cite the fast.ai Imagenette repository |
| SST-2 (GLUE) | BERT/OPT inputs | HF `nyu-mll/glue` | "other" (per-task terms; SST from Socher et al. 2013) | cite Wang et al. 2019 and Socher et al. 2013 |
| WikiText-2 (raw v1) | TinyLlama calibration, inputs, perplexity | HF `Salesforce/wikitext` | CC BY-SA 3.0 (and GFDL) | cite Merity et al. 2017 |
| GLUE MNLI (validation_matched) | §2.9h oBERT inputs and accuracy | HF `nyu-mll/glue` | mostly OANC licence (permissive); fiction portion under permissive licences incl. CC BY-SA 3.0 (per the dataset card) | cite Williams et al. 2018 |
| Wanda pruning | C4 | implemented here from the paper's formula; no code reused | n/a | cite Sun et al., ICLR 2024 |
| Magnitude / 2:4 pruning | C4, §2 | implemented here | n/a | cite Han et al. 2015; Mishra et al. 2021 (2:4) |
| Cadence Genus 21.10, gsclib045 (GPDK045) | syn/genus | institutional licence | proprietary | do NOT publish netlists, `.db` files or library-derived reports beyond summary numbers |
| Icarus Verilog 13 | RTL simulation | open source | GPL-2.0 | tool only |

Not redistributable and kept out of any public or anonymous artifact:
- `VersaAccel_A_Versatile_Configurable_Accelerator_for_Diverse_Sparse-Dense_Matrix_Operators.pdf`
  (copyrighted paper; the reason the local history is never pushed).
- Genus netlists and databases (`*_netlist.v`, `*.db`) and anything that contains library cell data.
