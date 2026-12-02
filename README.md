# Tonbridge & Sevenoaks for BeamNG.drive

A procedurally generated BeamNG.drive level covering **Tonbridge, Hildenborough and Sevenoaks (Kent, UK)**
— with Riverhead, Dunton Green, Seal, Kemsing, Otford and Sevenoaks Weald — a 16 x 16 km map built entirely from open data and vanilla BeamNG content. It is aimed at realistic UK driving,
including practising for the UK driving test: left-hand traffic, UK road markings, signs, signals and speed limits.

The repository contains the **generator** (Python), not the finished map. Running the pipeline downloads the data and
produces `tonbridge_sevenoaks.zip`, which you drop into your BeamNG `mods/` folder.

## What the generator builds

- **Terrain**: 8192² heightmap at 2 m from Environment Agency 1 m LIDAR, laid out on the British National Grid
  (EPSG:27700, OSTN15). Road surfaces are solved as one smooth network profile; rivers and lakes are carved and filled.
- **Roads**: full OpenStreetMap road network, smoothed centrelines, carriageway widths and centreline corrections
  **measured from LIDAR** (kerb channels), LIDAR-height bridges/viaducts, unified kerbs + pavements + junction kerb radii,
  pavements out to the building line in town centres (public land = not inside a Land Registry parcel).
- **AI traffic**: drives on the left, correct one-way directions, lane counts, speed limits (OSM + photographed signs),
  working **traffic lights** that the AI obeys (BeamNG `signals.json`), roads blocked by bollards/gates excluded.
- **UK markings and signs** (TSRGD 2016): centre/hazard/lane lines, give way lines + triangles, stop lines, zebras with
  zig-zags and Belisha beacons, signal crossings, lane arrows, SLOW / BUS / roundel text, **yellow box junctions**,
  speed humps/tables/cushions, mini roundabouts, kerbed roundabout islands; signs (speed limits, give way, stop,
  no entry, mandatory arrows, warnings...) placed from **Mapillary street-level detections** (denoised using camera
  poses) plus rule-based signs where nothing was photographed.
- **Buildings**: OSM footprints plus LIDAR-detected unmapped buildings, LIDAR heights, hipped/gabled roofs from the LIDAR
  roof profile, terraces/semis split into individual houses, chimneys, windows, shopfronts.
- **Streetscape**: real street-light positions, telegraph poles, cabinets, pillar boxes, benches, bins, manholes and
  gullies; road wear (patches, trench reinstatements, cracks, broken rural edges).
- **Land**: every tree LIDAR can see at its measured height, hedges checked against LIDAR, footpaths/steps/footbridges,
  and **property boundaries** (fences, walls, hedges) from HM Land Registry INSPIRE parcels.

## Requirements

- Python 3.11+ (developed on 3.13, Windows) and the packages in `requirements.txt`
  (`pip install -r requirements.txt`)
- BeamNG.drive (developed against v0.40) — only vanilla content is referenced
- ~8 GB free disk for the data cache, 16 GB RAM recommended
- A free **Mapillary client token** for signs/markings/street furniture (optional but strongly recommended):
  mapillary.com -> Dashboard -> Developers -> Register application -> copy the Client Token into
  `mapillary_token.txt` (see `mapillary_token.example.txt`). This file is git-ignored — never commit it.

## Map area

The level origin and size live in `region.py`: level (0, 0) is British National Grid E 555500, N 151500, and the
terrain covers E 547308–563692, N 143308–159692 (Tonbridge in the south-east quarter, Sevenoaks in the north-west).
Every cache in `cache3/` that holds level coordinates must be regenerated if the origin changes.

## Building the map

```bash
# 1. OpenStreetMap: put the Geofabrik extract kent-latest.osm.pbf in cache3/pbf/
python osm_extract.py

# 2. Environment Agency LIDAR (DTM + first/last-return DSM, 1 m) and resampling to the terrain grid
python fetch3.py lidar
python lidar.py

# 3. HM Land Registry INSPIRE parcels (see docs/DATA_SOURCES.md for the download), then
python inspire.py

# 4. Mapillary (needs mapillary_token.txt)
python fetch_mapillary.py
python fetch_mapillary_detail.py            # signs + markings with camera poses
python fetch_mapillary_detail.py --objects  # street furniture

# 5. LIDAR road widths (one-off preprocessing)
python road_widths.py
RW_PROD=lz RW_PCT=25 RW_OUT=rw_lz25.json python road_widths.py
python corridor_widths.py                   # needs the INSPIRE parcels (step 3)

# 6. Build the level (about 10 minutes for the whole map)
python build3.py tonbridge_sevenoaks.zip
# quick test build of a small area (central Tonbridge / central Sevenoaks):
python build3.py test.zip --clip 1500,-7000,5500,-3500
python build3.py test.zip --clip -4500,1500,-1000,5000
```

Install: copy `tonbridge_sevenoaks.zip` into `%LOCALAPPDATA%\BeamNG\BeamNG.drive\current\mods\` (any subfolder).
**Close BeamNG first** — replacing the zip while the game is running makes it hot-reload a half-written file and crash.

Yellow box junctions are listed in `data/box_junctions.json` (confirmed by looking at Mapillary photos; `find_boxes.py`
ranks candidate junctions). See `docs/DATA_SOURCES.md`.

## Quality checks

| Script | Checks |
|---|---|
| `bumps.py` | road surface roughness (kinks per 3 m) on the last build |
| `signs_qa.py` | sign posts standing on a carriageway |
| `render_top.py X Y HALF out.png` | top-down render of an area (roads, markings, signs with facing arrows, buildings, fences) |
| `sat_fetch.py`, `sat_qa.py` | compare the build with aerial photos (analysis only): ranked hotspots, and `crop` to draw the map over the photo |
| `nearest_way.py X Y` | OpenStreetMap roads and tags near a map point |

## Data sources and attribution

The map is generated from, and must credit:

- **OpenStreetMap** contributors — ODbL 1.0 (© OpenStreetMap contributors)
- **Environment Agency** LIDAR Composite DTM/DSM — Open Government Licence v3.0
- **HM Land Registry** INSPIRE Index Polygons — Open Government Licence v3.0 (© Crown copyright and database right)
- **Mapillary** street-level detections and imagery — CC BY-SA 4.0 (© Mapillary contributors)
- **Ordnance Survey** OSTN15 transformation (via PROJ)

Textures, meshes and materials are BeamNG.drive vanilla assets referenced by path; none are redistributed.

## Contributing

All work goes on branches and is merged into `main` only after review — see [CONTRIBUTING.md](CONTRIBUTING.md).
AI agents working on this repository should read [AGENTS.md](AGENTS.md) first.

## Licence

No licence has been chosen for the generator code yet. The generated map contains data under the licences above
(notably ODbL share-alike for OSM-derived content and CC BY-SA for Mapillary-derived content).
