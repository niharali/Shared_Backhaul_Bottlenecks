# Demand profiles

Both CSV files contain `time_s,zone,departures`. `time_s` is the start of the represented bin on the local source clock, in seconds from midnight. `zone` is a zero-based index in a four-column, two-row grid, numbered from the southwest corner eastwards and then across the northern row. The files contain all bins and cells, including zeros. Each source has its own geographic frame. A given cell index has no shared physical location across cities.

## Luxembourg

`lust_mobility.csv` contains 215,526 distinct scheduled local vehicle trip departures over the first 24 hours of the Luxembourg SUMO Traffic scenario. The table comprises 288 five-minute intervals by eight cells. The three `DUARoutes/local.{0,1,2}.rou.xml` inputs specified in the upstream static DUA scenario supply 72,000, 72,000 and 71,526 scheduled vehicles respectively. Bus and transit files are excluded. We use each route's first road edge. The first lane's starting coordinate assigns the edge to a grid cell within the official network's projected bounds. Route departure position can be randomized in SUMO, so this point approximates the trip origin. The released activity-generated schedule supplies a demand proxy. We do not simulate those cars' routes, measure handovers, or derive individual server speeds from this file.

The extractor verifies upstream checksums and unique vehicle identifiers. With Python 3.9+ and internet access, run the following command from `coding` to regenerate the CSV and its manifest. The cache requires about 135 MB.

```bash
python data/prepare_lust.py --cache /tmp/ksii_lust_sources --out /tmp/ksii_regenerated
```

On Windows, replace `/tmp/ksii_lust_sources` and `/tmp/ksii_regenerated` with writable local directories. The experiment can use the bundled CSV without an internet connection. `lust_provenance.json` gives the upstream commit, each checksum, counts by cell and the profile checksum. `LuST_LICENSE.txt` reproduces the upstream MIT license.

Source repository: https://github.com/lcodeca/LuSTScenario/tree/5edb7ecb9ad196c39172b6eb95d19ed789f4b1a6

Project description: https://vehicularlab.uni.lu/software/lust/

Creator acknowledgment: L. Codecá, R. Frank, S. Faye, and T. Engel, “Luxembourg SUMO Traffic (LuST) Scenario: Traffic Demand Evaluation,” *IEEE Intelligent Transportation Systems Magazine*, 9(2), 52–63, 2017. https://doi.org/10.1109/MITS.2017.2666585

## Chicago

`chicago_mobility.csv` contains counts of reported taxi pickups with a public pickup centroid for Wednesday, 11 October 2023. The City of Chicago publishes pickup times rounded to the nearest 15 minutes. The coordinates identify a census-tract centroid or a community-area centroid when a tract is suppressed. The table comprises 96 reported quarter-hours by eight geographic cells over longitude −87.95 to −87.50 and latitude 41.64 to 42.03. Of 24,298 records, 632 lacked a pickup centroid. All 23,666 remaining records fell in the frame. Six cells contain pickups on this date. The city reports that its records omit some trips. Taxi pickup counts provide an observed demand pattern for one day and one transport mode. They provide no wireless measurements or records of edge tasks.

```bash
python data/prepare_chicago.py --out /tmp/ksii_regenerated
```

`chicago_provenance.json` records the Chicago portal's reproducible aggregation query, coordinate frame, exclusions, zone counts and profile checksum. The extractor requests only grouped counts, dates and public centroids. If the portal revises the source data, compare the output checksum with the bundled snapshot. Data attribution: City of Chicago, *Taxi Trips (2013–2023)*. See the source portal for terms of use. The bundled CSV contains zone-level aggregates only.

City of Chicago source: https://data.cityofchicago.org/Transportation/Taxi-Trips-2013-2023-/wrvz-psew
