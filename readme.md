## Introduction

This repository contains the source code for the VLDB 2027 paper "Core Maintenance on Dynamic Multilayer Graphs". The baseline of decomposition used for computing MCVs (under the ``MlcDec/`` directory) can be found [here](https://github.com/MDCGraph/MlcDec/) [1]. 


*[1] Dandan Liu, Run-An Wang, Zhaonian Zou, and Xin Huang. 2024. Fast Multilayer  Core Decomposition and Indexing. In ICDE. 2695–2708.*

## Dataset

The processed datasets used in our experiments are available in the `MlcDec/datasets/layer` directory and on [Zenodo](https://zenodo.org/records/25557009). For the original sources of these datasets, please refer to the references in our paper.

## Usage

Compile the project:

```bash
cd src
```

Compile the project:

```bash
make
```

Run baseline and maintenance algorithm:


```bash
./run_baseline <dataset_path> <num_edges> [num_threads]
./run_test <dataset_path> [num_threads]
```


Example: run batch-edge maintenance algorithm with 100 updated edges, and compare against the baseline



```bash
./run_baseline ../MlcDec/datasets/layer/obamainisrael/ 100
./run_test ../MlcDec/datasets/layer/obamainisrael/
```

Example: run single-edge maintenance algorithm, and compare against the baseline




```bash
./run_baseline ../MlcDec/datasets/layer/obamainisrael/ 1
./run_test ../MlcDec/datasets/layer/obamainisrael/
```

Clean generated binaries and object files:

```bash
make clean
```

## Requirements

GCC with C++17

OpenMP

Linux
