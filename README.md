# Road Traffic Accidents (Leeds)

Analysis of Leeds road traffic accident casualties (2017-2019), focused on
severity patterns across time, conditions, and demographics.

## Repository layout
- data/raw: source CSVs for 2017-2019 plus guidance codebook
- data/processed: cleaned dataset, accident-level aggregates, modeling splits
- data/metadata: QA summaries, mappings, EDA tables, and reports
- outputs/figures: charts exported as PNGs
- scripts: Python pipeline scripts
- PROJECT.md: project description and data source links

## Setup
- Python 3.10+
- Install dependencies: `pip install -r requirements.txt`

## Reproduce outputs
Run the pipeline in order:
1. `python scripts/clean_2017_2019.py`
2. `python scripts/aggregate_accident_level.py`
3. `python scripts/eda_2017_2019.py`
4. `python scripts/make_charts_2017_2019.py`
5. `python scripts/prepare_model_dataset.py`
6. `python scripts/train_model.py`

## Key outputs
- `data/processed/accidents_2017_2019_clean.csv`
- `data/processed/accidents_2017_2019_accident_level.csv`
- `data/processed/modeling_dataset.csv`
- `data/processed/modeling_train.csv`
- `data/processed/modeling_test.csv`
- `data/metadata/eda_2017_2019.md`
- `data/metadata/model_performance.md`
- `data/metadata/risk_factors_report.md`
- `outputs/figures/` (severity share charts)
