# Experiment Configs

Training hyperparameters live in JSON files so report runs are reproducible.

Default quick run:

```powershell
python train.py
```

Monthly report run:

```powershell
python train.py --config configs/monthly_report.json
```

Command-line arguments override config values when provided:

```powershell
python train.py --config configs/monthly_report.json --steps 300 --plots
```

Keep `plots` and `demo_architecture` false for ordinary runs. Enable them only when preparing report figures.
