# Data sources

| Source | What it gives the map | Licence | How to get it |
|---|---|---|---|
| OpenStreetMap (Geofabrik extracts) | roads, buildings, landuse, water, railways, paths, barriers, crossings, signals, traffic calming, post boxes | ODbL 1.0 — © OpenStreetMap contributors | Download `kent-latest.osm.pbf` (the whole map is in Kent) from download.geofabrik.de (Europe -> Great Britain -> England) into `cache3/pbf/`, then `python osm_extract.py` |
| Environment Agency LIDAR Composite (DTM, first & last return DSM, 1 m) | terrain, building heights/roofs, trees, hedges, bridge decks, road widths | Open Government Licence v3.0 | `python fetch3.py lidar` (WCS, 2 km tiles), then `python lidar.py` |
| HM Land Registry INSPIRE Index Polygons | property boundaries; public vs private land for pavements | Open Government Licence v3.0, © Crown copyright and database right | Per council zip from use-land-property-data.service.gov.uk/datasets/inspire (needs a cookie jar, see AGENTS.md): Sevenoaks, Tonbridge_and_Malling, Tunbridge_Wells (Bidborough / Southborough edge in the south) -> unzip to `cache3/inspire/<Council>/`, then `python inspire.py` |
| Mapillary map features + images | real positions of signs, road markings, street furniture; yellow box confirmation | CC BY-SA 4.0 — © Mapillary contributors | Free client token in `mapillary_token.txt`; `python fetch_mapillary.py`, `python fetch_mapillary_detail.py`, `python fetch_mapillary_detail.py --objects` |
| Esri World Imagery (aerial photos) | QA only: `sat_qa.py` compares the build with the photos. Nothing from it is copied into the map | Esri terms of use; analysis/viewing only, not redistributed | `python sat_fetch.py` (export endpoint, 500 m tiles at 0.3 m in EPSG:27700) into `cache3/sat/` |
| OSTN15 (Ordnance Survey) | exact WGS84 <-> British National Grid transformation | via PROJ (open) | fetched automatically by pyproj |

## Hand-curated data

All coordinates are level metres (BNG E − 555500, N − 151500, see `region.py`); way ids are OpenStreetMap ids.

| File | What | Entry |
|---|---|---|
| `data/box_junctions.json` | yellow box junctions | `x`, `y` (junction), optional `polygon` (outline, for boxes that cover only some lanes or run along the road), `label`, `source` |
| `data/hatched_centres.json` | hatched centre strips (TSRGD 1040) | `way`, `from_m`/`to_m` (metres along the OSM way), `width` |
| `data/centreline_offsets.json` | OSM centrelines known to be off | `way`, `shift` (m, + = real centre lies left of the way direction) |

Add an entry only for something seen in a photo (Mapillary, or the aerial check with `sat_qa.py crop`), say where
in `source`, rebuild, and mention it in the pull request. `find_boxes.py` ranks box candidates from Mapillary photos.
OSM errors are better fixed upstream at openstreetmap.org too; `centreline_offsets.json` entries can then be removed.
Outlines and extents measured on the Esri aerial photos are a small amount of hand-measured data; if the photo licence is
a concern, re-measure them from Mapillary or a survey.

## Attribution in the map

`info.json` credits OpenStreetMap contributors, the Environment Agency, HM Land Registry and Mapillary contributors.
Keep that line when changing `build3.py`.
