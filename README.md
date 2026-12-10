This repository provides the materials include code and supplemental material. 

The release is organized into three artifacts:

| Artifact | Contents |
| --- | --- |
| **`supplement`** | The written supplementary material, including additional experimental details and analysis. |
| **`data`** | Data |
| **[`pacer.zip`](pacer.zip)** | Core PACER implementation and binary checkpoint export. |


## Quick Start

Clone the repository and install the dependencies in your Python environment.

```bash
git clone https://github.com/wrtnew/PACER_vldb.git
cd PACER_vldb
python -m pip install -r requirements.txt
```

Download HAR from [Google Drive](https://drive.google.com/drive/folders/11scM82yXauzo0w2j7_IziRd2xjZYXtsQ?usp=sharing) and place its splits under `data/HAR/`. Evaluate the first HAR BPC 5 checkpoint from the repository root.

```bash
python checkpoint/evaluate_pacer_bin.py checkpoint/HAR/BPC_5/1.bin --data-root ./data --device cuda:0
```

To use the core algorithm, extract `pacer.zip` with `python -m zipfile -e pacer.zip .`. The module `pacer.core` provides `PacerParameterization` and `save_bin(model, path)`.

## Evaluate checkpoints

Each file under `checkpoint/<dataset>/BPC_<budget>/` stores a condensed training set as polynomial and Fourier coefficients. Each of the 27 dataset and budget settings in Table 2 has five checkpoints, named `1.bin` through `5.bin`.

Run the evaluator from the repository root after installing the dependencies in Quick Start. Set `--data-root` to the parent directory of the downloaded dataset folders. Pass one or more checkpoint paths. For example, to evaluate the first two HAR checkpoints at BPC 1 on a GPU, run

```bash
python checkpoint/evaluate_pacer_bin.py checkpoint/HAR/BPC_1/1.bin checkpoint/HAR/BPC_1/2.bin --data-root ./data --device cuda:0
```

For each checkpoint, the evaluator reconstructs the condensed training set, trains a fresh CNNBN classifier on it, and selects the classifier weights with the highest observed validation accuracy. It reports the test accuracy for each checkpoint as a percentage. To run on CPU, use `--device cpu`.

## Supplementary Material
Download the [clean supplement](supplement.pdf) or the [supplement with revisions marked in red](supplement_marked.pdf). It contains
the extended methodology, implementation details, dataset statistics,
hyperparameter settings, and additional empirical results referenced by the
paper.

## Data

The data download link is provided through https://drive.google.com/drive/folders/11scM82yXauzo0w2j7_IziRd2xjZYXtsQ?usp=sharing. 
Download the data archive and place the extracted `data/` directory in
the PACER project root. The final layout must be:


```
data/
pacer/
checkpoint/
supplement.pdf
supplement_marked.pdf
```

Each split contains one NumPy array per class, named `00000.npy`, `00001.npy`,
and so on. The release follows the terminology and dataset names used in the
paper: **HAR**, **Fault**, **Sleep**, **Electric**, **Insect**, **TP**,
**Tiselac**, **Opportunity**, **Pedestrian**, and **S2Agri17**.

The expected manuscript split sizes are shown below.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| HAR | 6,617 | 735 | 2,947 |
| Fault | 9,821 | 1,091 | 2,728 |
| Sleep | 30,058 | 3,340 | 8,910 |
| Electric | 8,034 | 892 | 7,711 |
| Insect | 22,500 | 2,500 | 25,000 |
| TP | 2,699 | 299 | 1,000 |
| Tiselac | 58,328 | 5,981 | 19,938 |
| Opportunity | 10,971 | 1,213 | 5,202 |
| Pedestrian | 136,529 | 15,167 | 37,925 |
| S2Agri17 | 4,193,557 | 468,301 | 1,189,023 |
