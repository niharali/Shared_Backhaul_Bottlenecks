"""Regenerate the 11 October 2023 aggregate Chicago taxi pickup demand profile."""
from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

API = 'https://data.cityofchicago.org/resource/wrvz-psew.json'
SOURCE = 'https://data.cityofchicago.org/Transportation/Taxi-Trips-2013-2023-/wrvz-psew'
DAY = '2023-10-11'
TIME = 'trip_start_timestamp'
LAT = 'pickup_centroid_latitude'
LON = 'pickup_centroid_longitude'
MIN_LON, MAX_LON = -87.95, -87.50
MIN_LAT, MAX_LAT = 41.64, 42.03
LIMIT = 50000


def source_query():
    grouped = ','.join([TIME, LAT, LON])
    options = {
        '$select': grouped + ',count(*) as count',
        '$where': f"{TIME} >= '{DAY}T00:00:00' AND {TIME} < '2023-10-12T00:00:00'",
        '$group': grouped, '$order': grouped, '$limit': LIMIT,
    }
    return API + '?' + urlencode(options)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    url = source_query()
    with urlopen(url, timeout=120) as response:
        records = json.load(response)
    if len(records) >= LIMIT:
        raise ValueError('Query reached row limit; paginate before aggregation.')
    counts = Counter()
    excluded_null = excluded_outside = total = 0
    for record in records:
        count = int(record['count'])
        total += count
        if LAT not in record or LON not in record:
            excluded_null += count
            continue
        lat, lon = float(record[LAT]), float(record[LON])
        if not (MIN_LAT <= lat <= MAX_LAT and MIN_LON <= lon <= MAX_LON):
            excluded_outside += count
            continue
        time = datetime.fromisoformat(record[TIME]); t = time.hour*3600 + time.minute*60 + time.second
        if time.date().isoformat() != DAY or t % 900:
            raise ValueError(f'Unexpected timestamp {record[TIME]}')
        col = min(3, int(4 * (lon-MIN_LON)/(MAX_LON-MIN_LON)))
        row = min(1, int(2 * (lat-MIN_LAT)/(MAX_LAT-MIN_LAT)))
        counts[(t, row * 4 + col)] += count
    dest = args.out/'chicago_mobility.csv'
    with dest.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle,lineterminator='\n')
        writer.writerow(['time_s','zone','departures'])
        writer.writerows((t,zone,counts[(t,zone)]) for t in range(0,86400,900) for zone in range(8))
    kept = sum(counts.values())
    if kept + excluded_null + excluded_outside != total:
        raise ValueError('Trip count reconciliation failed')
    manifest = dict(source='City of Chicago, Taxi Trips (2013–2023)', dataset_url=SOURCE,
                    api_query=url,city_license='See Terms of Use', published_date_used=DAY,
                    time_bin_s=900, zones=8, total_reported_trip_starts=total,
                    missing_pickup_centroid=excluded_null,outside_frame=excluded_outside,
                    included_pickups=kept, bounding_frame_west_south_east_north=[MIN_LON,MIN_LAT,MAX_LON,MAX_LAT],
                    by_zone=[sum(n for (t, z), n in counts.items() if z == i) for i in range(8)],
                    profile_sha256=sha256(dest.read_bytes()).hexdigest())
    (args.out/'chicago_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
