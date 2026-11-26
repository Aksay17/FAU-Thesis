# Thesis pipeline — stages 1 to 4


## Project structure

```
thesis/
├── config.py                # datasets, mechanisms, methods, rates, seeds
├── main.py                  # runs the four stages built so far
├── requirements.txt
├── data/
│   ├── loading.py           # fetch, cache, split off the outcome
│   └── data_file/           # downloaded datasets (gitignored)
├── preprocessing/
│   └── coercion.py          # type checks, coercion, categorical dropping
├── missingness/
│   └── simulation.py        # MCAR / MAR / MNAR, with verification
└── imputation/
    └── methods.py           # all methods, each tagged by uncertainty carried
```

work in progress......