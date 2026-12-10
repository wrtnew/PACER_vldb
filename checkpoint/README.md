# PACER checkpoints

Each `.bin` stores a condensed training set as polynomial and Fourier coefficients. The 27 dataset–budget settings from Table 2 each have five files, named `1.bin` through `5.bin`. For example, `HAR/BPC_1/1.bin` is the first released HAR checkpoint at a per-class storage budget of 1.

## Evaluate a checkpoint

Install NumPy and PyTorch, then download the dataset splits linked in the [repository README](../README.md#data). From the repository root, run the following command with `--data-root` pointing to the directory containing the dataset folders.

```bash
python checkpoint/evaluate_pacer_bin.py checkpoint/HAR/BPC_1/1.bin --data-root ./data --device cuda:0
```

The script decodes the synthetic training set, trains a fresh CNNBN classifier on it, and selects the student epoch with the highest validation accuracy. It then prints the accuracy on the test split. To evaluate several checkpoints in one run, pass their paths together.
