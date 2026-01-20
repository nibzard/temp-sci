# Modeling dataset summary (2017-2019)

- Source: data/processed/accidents_2017_2019_clean.csv
- Rows after dropping unknown severity: 6101
- Target: target_severe (1 = Fatal or Serious, 0 = Slight)
- Severe share: 1020 (16.7%)
- Dropped rows with unknown severity: 0
- Train/test split: 80%/20% stratified (seed=42)
- Train rows: 4881 (severe 816, 16.7%)
- Test rows: 1220 (severe 204, 16.7%)

## Feature notes
- Numeric: number_of_vehicles, casualty_number, age_of_casualty, hour, year
- Categorical (one-hot): road_class, road_surface_description, lighting_conditions, weather_conditions, casualty_class, sex_of_casualty, day_of_week, month
- Vehicle features: counts per vehicle_type across slots 1-10

## Missing numeric values filled (median)
- number_of_vehicles: 0 (median 2.0)
- casualty_number: 0 (median 1.0)
- age_of_casualty: 0 (median 33.0)
- hour: 0 (median 15.0)
- year: 0 (median 2018.0)

## Outputs
- Full dataset: data/processed/modeling_dataset.csv
- Train split: data/processed/modeling_train.csv
- Test split: data/processed/modeling_test.csv
