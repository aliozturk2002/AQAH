AQAH Online Resource
Station data, results, code, and reproducibility notes

Leakage-controlled multi-horizon forecasting of PM10 concentrations and
threshold exceedances at contrasting sites in Izmir, Türkiye
Ali Öztürk, KTO Karatay University and HAVELSAN
Corresponding author email: ali.ozturk@karatay.edu.tr
Air Quality, Atmosphere & Health

Archive contents

AQAH_PM10_Results.xlsx contains the results and diagnostics reported for
the revised analyses. Start with its Read_Me worksheet.

The three station-level input workbooks are in the archive root.
  Aliaga_Station_Data.xlsx
  Bornova_Station_Data.xlsx
  Menemen_Station_Data.xlsx

Each workbook combines hourly observations from Türkiye's National Air
Quality Monitoring Network with hourly meteorological predictors from
Open-Meteo. The Timestamp column identifies the observation hour.

reference_inputs/ contains the stored ML forecasts on the common issue-time
window, the convergence-controlled SARIMAX forecasts, and the original
score and trajectory extracts used to reproduce the figures.
original_configuration/ records the fitted model settings, imputation
search spaces, stacking coefficients, and SARIMAX diagnostics.
original_analysis/ contains the scripts for the original analysis.

source_workbooks.csv lists the workbooks used as inputs. File paths are
relative to the archive root. Original_SHA256 records the digest of the
workbook used in the reported analysis. Packaged_SHA256 refers to the copy
distributed here. The station copies use an English timestamp heading.

Reproduce the revision and figures

1. Extract the complete AQAH_Online_Resource folder. Keep the three station
   workbooks and the results workbook beside AQAH_Revision.py.
2. Use Python 3.10 or later with numpy, pandas, openpyxl, scikit-learn, xgboost,
   lightgbm, threadpoolctl, and filelock. The Run_Settings worksheet in
   AQAH_PM10_Results.xlsx records the software versions of the reported run.
3. Run python AQAH_Revision.py from the archive root, or open the script in
   Spyder and press F5. The script reads the two forecast workbooks directly
   from reference_inputs/. It evaluates the stored forecasts at all three
   stations and fits the Bornova imputation sensitivity experiments at 1 and
   24 hours. It writes AQAH_Revision_Results/AQAH_Revision_Results.xlsx.
   Rerunning with the same script and inputs reuses completed checkpoints.
4. Install matplotlib and run python render_revision_figures.py from the
   archive root. The script reads AQAH_PM10_Results.xlsx and reference_inputs/
   and writes the seven manuscript figures to figures/. To plot rerun results,
   pass --workbook AQAH_Revision_Results/AQAH_Revision_Results.xlsx.

The basemap files are from Natural Earth (public domain).
Natural Earth project and terms https://www.naturalearthdata.com/about/terms-of-use/

Original training and settings

To refit the original models, run original_analysis/Train_PM10_Stacking.py.
Then run original_analysis/Train_PM10_SARIMAX.py using the resulting ML
diagnostics workbook. Run original_analysis/Reevaluate_PM10_Common_Issue_Time.py
to reevaluate the stored ML forecasts on the common issue-time window.
The training scripts find the station workbooks in the archive root.
These workflows also require scikit-optimize and statsmodels.
Download_Hourly_Weather.py documents the original weather retrieval and uses
the requests package. The station workbooks supplied here contain the weather
series used in the analysis.

Results workbook guide

Hourly_Q95 and Daily_45_50 compare event metrics across the individual tree
models, stacking, both persistence baselines, and SARIMAX.
Daily_Paired_Means gives the daily means and the 18-hour coverage check.
Monthly_Missingness, Seasonal_Missingness, and Annual_Q95 report PM10
availability and exceedance frequencies.
Hourly_Errors, Persistence_Paired_Comparison, and Timestamp_Audit provide
concentration errors, paired comparisons, and the common forecast calendar.
Menemen_Peak_Event and Menemen_Peak_Window describe the Menemen episode
and concurrent measurements and weather. The Bornova worksheets provide
the imputation and timing audits, stacking coefficients, validation errors,
and holdout scores and predictions. Run_Settings and Input_Files document
the original run settings and input workbook identities.
Blank cells indicate unavailable or undefined results.
