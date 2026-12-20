# Fama-French 12 industry portfolios

Data for the ff12 suite (`protocol/problems.py`, `ff12_problem_data`), from Kenneth R. French's data library
(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). Put the two zip files here, unchanged:

- `12_Industry_Portfolios_daily_CSV.zip`: "12 Industry Portfolios [Daily]" (the first table, value-weighted returns,
  is used): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip
- `F-F_Research_Data_Factors_daily_CSV.zip`: "Fama/French 3 Factors [Daily]" (Mkt-RF and RF are used):
  https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip

The library revises past returns when CRSP data change, so the frozen config (`protocol/frozen_ff12.json`) records the
SHA-256 of both files, and a run refuses other versions: copy these exact files to every machine that runs the suite.
The files are not committed (see .gitignore). Cite: Kenneth R. French, Data Library, and Fama and French (1997),
"Industry costs of equity", Journal of Financial Economics 43, 153-193 (the industry classification).
