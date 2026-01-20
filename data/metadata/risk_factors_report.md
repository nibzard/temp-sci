# Leeds road traffic accidents (2017-2019): risk factors and time patterns

## Overview
- Dataset: 6,101 casualties (2017-2019); severe share (Fatal+Serious) is 16.7%.
- Analysis unit: casualty-level records.
- Charts: outputs/figures/severity_share_by_hour.png, outputs/figures/severity_share_by_day.png,
  outputs/figures/severity_share_by_lighting.png, outputs/figures/severity_share_by_weather.png,
  outputs/figures/severity_share_by_age_band.png.

## Time patterns
- Early morning hours show the highest severe shares among hours with at least 50 casualties
  (05:00 ~26%, 06:00 ~24.6%, 01:00 ~24.5%).
- Weekend days are elevated: Sunday (~20%) and Saturday (~18.7%), followed by Friday (~17.4%).
- Seasonal peaks appear in June (~20.7%) and December (~19.1%); February is also higher (~18.9%).

## Conditions associated with higher severity
- Lighting: darkest conditions have higher severe shares, especially locations with no street
  lighting (~24.8%) and street lights present and lit (~20.2%).
- Weather: rain without high winds is higher severity (~19.0%) than fine conditions (~16.4%).
- Road surface: wet/damp roads have higher severe share (~18.5%) than dry (~16.2%).

## Demographics and vehicle mix
- Age is strongly associated with severity: 75+ (~32.5%) and 65-74 (~19.3%) are highest,
  with 16-24 also elevated (~19.0%).
- Male casualties show higher severe share (~20.2%) than female (~11.8%).
- Vehicle types with higher severe share include small motorcycles (50-125cc, ~44.8%) and
  pedal cycles (~22.7%).

## Model snapshot (logistic regression)
- Test performance: F1 0.426, ROC-AUC 0.737, precision 0.304, recall 0.711.
- The model detects severe cases reasonably (high recall) but produces many false positives,
  indicating limited predictive power with the available features.

## Caveats and risks
- Results are descriptive and not causal; exposure and traffic volume are not measured.
- Category-specific severe shares are based on minimum counts (n>=50 for hours, n>=100-200
  for categories) but smaller groups can still be volatile.
- Casualty-level records mean multiple rows per accident; severe shares reflect casualty
  outcomes rather than accident-level severity.
- Key risk drivers (speed, intoxication, road geometry, traffic mix) are not available,
  so model performance is likely bounded by missing factors.
