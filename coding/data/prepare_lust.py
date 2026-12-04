"""Rebuild the LuST departure profile from checksum-pinned upstream SUMO input."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
import xml.etree.ElementTree as ET


REVISION = '5edb7ecb9ad196c39172b6eb95d19ed789f4b1a6'
BASE = f'https://raw.githubusercontent.com/lcodeca/LuSTScenario/{REVISION}/'
SOURCES = {
    'scenario/lust.net.xml': '6f5d76223cf14b797ae6267f13b23eb6c872d76adec1fb22a8569a806dc09341',
    'scenario/DUARoutes/local.0.rou.xml': 'd00d09ac2fca75a18ed5b07a570be5680a2df17e30bc7f31e44f434947ef4054',
    'scenario/DUARoutes/local.1.rou.xml': 'ed3a7d543d2b322a52904549771d1d21867b2cd744ecbdc457f1d68e1c5d512f',
    'scenario/DUARoutes/local.2.rou.xml': 'fa446f0bd1e6bf2e4755a91f82991116df9a9780bb69cbb5be9d18a44cdd3f99',
    'LICENSE.md': '9a16c8681095f730e72ad6efe2b56c30a924552d4b6b6326868309749d64837b',
}
BIN_SECONDS = 300
HORIZON = 86400


def digest(path):
    result = sha256()
    with path.open('rb') as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def obtain(root, relative):
    target = root / Path(relative).name
    if not target.exists():
        with urlopen(BASE + relative, timeout=120) as response, target.open('wb') as writer:
            copyfileobj(response, writer)
    if digest(target) != SOURCES[relative]:
        raise ValueError(f'Upstream checksum mismatch for {relative}. Check cache contents.')
    return target


def geographic_zones(path):
    network = ET.parse(path).getroot()
    min_x, min_y, max_x, max_y = map(float, network.find('location').attrib['convBoundary'].split(','))
    zones = {}
    for road in network.findall('edge'):
        lane = road.find('lane')
        if lane is None or road.get('function') == 'internal':
            continue
        x, y = map(float, lane.attrib['shape'].split()[0].split(',')[:2])
        column = max(0, min(3, int(4 * (x-min_x)/(max_x-min_x))))
        row = max(0, min(1, int(2 * (y-min_y)/(max_y-min_y))))
        zones[road.attrib['id']] = 4 * row + column
    return zones


def summarize(paths, zones):
    counts, by_file = Counter(), {}
    vehicle_ids = set()
    outside = 0
    for path in paths:
        retained = 0
        for _, vehicle in ET.iterparse(path, events=('end',)):
            if vehicle.tag != 'vehicle':
                continue
            departure = float(vehicle.attrib['depart'])
            identifier = vehicle.attrib['id']
            if identifier in vehicle_ids:
                raise ValueError(f'Duplicate departure identifier {identifier}')
            vehicle_ids.add(identifier)
            if 0 <= departure < HORIZON:
                origin = vehicle.find('route').attrib['edges'].split()[0]
                counts[(int(departure // BIN_SECONDS) * BIN_SECONDS, zones[origin])] += 1
                retained += 1
            else:
                outside += 1
            vehicle.clear()
        by_file[path.name] = retained
    return counts, by_file, outside


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True, help='Directory to keep verified upstream XML files')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {key: obtain(args.cache, key) for key in SOURCES}
    zones = geographic_zones(files['scenario/lust.net.xml'])
    counts, per_file, outside = summarize([p for k,p in files.items() if '/DUARoutes/' in k], zones)
    dest = args.out / 'lust_mobility.csv'
    with dest.open('w', newline='', encoding='utf-8') as writer:
        rows = csv.writer(writer, lineterminator='\n')
        rows.writerow(['time_s', 'zone', 'departures'])
        for time in range(0, HORIZON, BIN_SECONDS):
            for zone in range(8):
                rows.writerow([time, zone, counts[(time, zone)]])
    (args.out / 'LuST_LICENSE.txt').write_bytes(files['LICENSE.md'].read_bytes())
    report = dict(source='LuST local DUA departure schedule', upstream='https://github.com/lcodeca/LuSTScenario',
                  revision=REVISION, sha256_sources=SOURCES, time_bin_s=BIN_SECONDS, duration_s=HORIZON,
                  zones=8, included_local_departures=sum(counts.values()), outside_window=outside,
                  retained_per_file=per_file, by_zone=[sum(n for (t, z), n in counts.items() if z == i) for i in range(8)],
                  profile_sha256=digest(dest))
    (args.out / 'lust_provenance.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
