This repository provides the materials include code and supplemental material. 

The release is organized into three artifacts:

| Artifact | Contents |
| --- | --- |
| **`supplement`** | The written supplementary material, including additional experimental details and analysis. |
| **`data`** | Data |
| **[`pacer.zip`](pacer.zip)** | Source code, the reproducible software environment, and configuration files. |


## Quick Start

Clone the repository and install the dependencies in your Python environment.

```bash
git clone https://github.com/wrtnew/PACER_vldb.git
cd PACER_vldb
python -m pip install -r requirements.txt
python -m zipfile -e pacer.zip .
```

Download HAR or Opportunity from [Google Drive](https://drive.google.com/drive/folders/11scM82yXauzo0w2j7_IziRd2xjZYXtsQ?usp=sharing) and place the dataset under `data/` at the repository root. Run the corresponding BPC 5 example from the repository root.

**HAR**
```bash
python pacer/run_har_bpc5.py
```

**Opportunity**
```bash
python pacer/run_opportunity_bpc5.py
```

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
