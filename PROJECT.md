# Road Traffic Accidents (Leeds) - Project Description

## Dataset
- Source catalog: data.gov.uk via data.europa.eu
- Dataset page (API): https://data.europa.eu/api/hub/search/datasets/road-traffic-accidents
- Example yearly CSV (2019): https://datamillnorth.org/download/road-traffic-accidents/8e6585f6-e627-4258-b16f-ca3858c0cc67/Traffic%2520accidents_2019_Leeds.csv
- Guidance (codebook): https://datamillnorth.org/download/road-traffic-accidents/ffc7c1f3-923e-457f-a014-5b3fa2d24f1c/accidentsguidance.csv

## Goal
Identify conditions associated with higher casualty severity and describe when severe outcomes are most likely to occur in Leeds road traffic accidents.

## Data Scope
- Use 2017 to 2019 CSVs for a consistent schema with coded fields.
- Optionally add 2009 to 2015 for location-based analysis (those years include Easting/Northing).

## Key Fields
- Date, Time (24-hour)
- Road class, Road surface, Lighting conditions, Weather conditions
- Number of vehicles
- Casualty class, sex, age
- Casualty severity
- Vehicle types

## Method
1. Load and clean yearly CSVs; parse date and time.
2. Map coded values to labels using the guidance CSV.
3. Decide analysis unit:
   - Casualty-level (rows as-is), or
   - Accident-level (aggregate by Reference Number).
4. Exploratory analysis:
   - Severity by hour/day/month
   - Severity by lighting, weather, and road surface
   - Severity by age/sex and vehicle type mix
5. Simple predictive model:
   - Binary target (severe vs slight)
   - Logistic regression or decision tree
   - Report F1 and ROC-AUC, with class weights if needed

## Deliverables
- 4 to 6 charts summarizing key patterns
- A short write-up of top risk factors and time patterns
- Optional: hotspot map for years with coordinates

## Assumptions and Risks
- Rows are casualty-level; Reference Number repeats within the same accident.
- Early years use text categories and include coordinates, while later years use coded categories.

## Next Steps
- Start with 2017 to 2019 for consistent coding and build a single merged dataset.
- Add older years if you want location analysis or longer time trends.
