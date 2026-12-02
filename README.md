# Advanced Visual AI Coursework

## Setup

Use Python 3.11 and install the dependencies:

```bash
pip install -r requirements.txt
```

Download the NTIRE 2018 DIV2K Track 1 bicubic x8 dataset:
https://data.vision.ee.ethz.ch/cvl/DIV2K/

Organise the dataset as follows:

```text
Coursework/
├── Code/
└── Data/
    ├── Train/
    │   ├── HR/
    │   └── LR_X8/
    └── Validation/
        ├── HR/
        └── LR_X8/
```

## Running the Code

Open the notebooks in `Code/notebooks/` and run the cells
in order. A CUDA-compatible GPU is recommended.

To repeat the experiments from scratch, back up and remove
the existing CSV files and checkpoints from `results/`.

Results are automatically saved to the `results/` folder.
