# AGENTS.md — handover notes for AI agents

Read this before touching the code. It is the accumulated working memory of the agents that built this generator:
what exists, how it fits together, what has been verified against the BeamNG engine, and what the maintainer expects.
Keep it current: when you learn something non-obvious (an engine fact, a data gotcha, a user preference), add it here
in the same pull request.

## Ground rules (from the maintainer)

1. **Never commit to `main`.** Work on a branch (`feature/…`, `fix/…`, `data/…`, `docs/…`) and open a pull request;
   the maintainer reviews and merges. See CONTRIBUTING.md.
2. **Vanilla BeamNG content only.** Reference textures/meshes/materials by their game paths; never copy game assets
   into the repo or the mod. Flat colours are made by tinting vanilla textures (`baseColorFactor`).
3. **Accuracy matters more than prettiness.** The maintainer uses the map to practise for the UK driving test: road
   markings, signs, signals and speed limits must match reality. Observed data > OSM tags > TSRGD rules. Never invent
   features you cannot verify (yellow boxes are only added where a photo shows one).
4. **Never replace the installed mod zip while BeamNG is running** — the game hot-reloads the half-copied zip and
   crashes. Check `tasklist | findstr BeamNG.drive.exe` first; copy to `*.zip.tmp`, then rename. If the game is open,
   wait for it to close (a background loop polling tasklist works).
5. **Secrets**: the Mapillary token lives in `mapillary_token.txt` (git-ignored). Never print it into code, logs, docs,
   commits or memory files.
6. User preferences learned so far: no unsurfaced ("dirt") roads anywhere — every road is paved; off-road land is not
   driven, so filling it with realistic clutter (houses at dead ends, fences, gates) is welcome; the maintainer prefers
   that work is done rather than discussed, and checked with measurements/renders before being reported.
7. You (the agent) have never driven the map. Say what you verified (scripts, renders) vs. what needs in-game testing.

## Project status (2026-12-02)

This repository was forked from the Tunbridge Wells & Tonbridge generator (github Henry-Frodsham/BeamNG-Tonbridge-TunbridgeWells-map)
and retargeted to **Tonbridge & Sevenoaks**: origin moved to BNG E 555500, N 151500 (`region.py`), level `tonbridge_sevenoaks`,
new town centres (Tonbridge, Sevenoaks) and spawn points, Kent PBF only, INSPIRE councils Sevenoaks + Tonbridge_and_Malling
+ Tunbridge_Wells. **Nothing has been fetched or built for the new area yet.** Before the first build, every step of the
README pipeline must run from scratch (LIDAR tiles are named by BNG and can be copied from an old cache; everything else in
`cache3/` is in level coordinates or clipped to the old area and must be regenerated).

Not yet checked for the new area: spawn coordinates (snapped to the nearest road at build time, but titles should be
confirmed), the `--clip` boxes in the README, Sevenoaks centre radius (700 m), and whether the builder's Tunbridge Wells
specific styling (stucco villas only for centre key `"tw"`, never used now) should get a Sevenoaks equivalent. Sevenoaks
sits on the Greensand Ridge (~150 m of relief down to the Darent and Medway valleys): expect steeper roads than before,
and check the road-profile smoother on the hills (Riverhead, Bat & Ball, River Hill on the A225/A21).
Yellow boxes, hatched centres and centreline offsets carried over are Tonbridge ones only; Sevenoaks has none yet.

## Layout

| File | Role |
|---|---|
| `region.py` | **Map region**: origin E0/N0, HALF, level name, title. Every script imports it — never hard-code the origin. |
| `build3.py` | **The level builder** (~4k lines, one big `main()`): terrain, roads, bridges, water, buildings, vegetation, writes the BeamNG level and zips it. `--clip x0,y0,x1,y1` for small test builds. |
| `osm_extract.py` | Geofabrik `kent` PBF (`cache3/pbf/`) -> Overpass-style JSON layers in `cache3/` |
| `fetch3.py lidar` / `lidar.py` | EA LIDAR 1 m tiles (DTM, first-return FZ, last-return LZ) -> `cache3/grid_{dtm,lz,fz,veg}.npy` on the 2 m terrain grid |
| `inspire.py` | HM Land Registry INSPIRE parcels -> `cache3/parcels.json` (level coords) |
| `fetch_mapillary.py` | Mapillary map features (all classes, positions) -> `cache3/mapillary.json` |
| `fetch_mapillary_detail.py [--objects]` | signs/markings (or street furniture) **with the camera poses of every image** -> `cache3/mapillary_detail.json` / `mapillary_objects.json` |
| `road_widths.py` | LIDAR kerb-to-kerb width + centreline offset per OSM way -> `cache3/road_widths.json` (DTM) and `rw_lz25.json` (LZ 25th percentile) |
| `corridor_widths.py` | public corridor width between Land Registry parcels per OSM way -> `cache3/corridor_widths.json` (town-street widths where LIDAR loses the kerb) |
| `find_boxes.py` | ranks junctions by yellow-pixel lattice in Mapillary photos -> `cache3/box_candidates.json` (a human/agent must look at the photos; confirmed boxes go in `data/box_junctions.json`) |
| `uk_signs.py` | pure geometry: stroke font, UK sign faces (TSRGD shapes), carriageway glyphs (arrows, give-way triangle, roundels, hump triangles) |
| `uk_road.py` | markings + signs + speed limits + traffic calming + Mapillary denoising (`refine_mapillary`) + yellow boxes |
| `streetscape.py` | Catmull-Rom centreline densification; unified carriageway/kerb/pavement surface (shapely, per 512 m tile) |
| `walkways.py` | footpaths, steps, footbridges, path barriers; property boundaries from INSPIRE parcels |
| `furniture.py` | street furniture at Mapillary/OSM positions; road wear decals; gullies/manholes |
| `bumps.py`, `signs_qa.py`, `render_top.py` | QA (see below) |
| `count_tags.py`, `scan_tags.py`, `kerbtest.py` | one-off data exploration helpers |
| `vendor/` | small JSON configs derived from vanilla levels (tree forest items + material defs, groundcover, waterblock template, tree heights) |
| `legacy/` | v1/v2 builder (`build.py`, `fetch.py`) and a v3 snapshot — not used |

Data lives in `cache3/` (~5 GB, git-ignored). Build output in `build/` and `*.zip` (git-ignored).

## Coordinates

- Level origin = British National Grid E 555500, N 151500 (`region.py`; OSTN15 via pyproj, network grids enabled). Level x = east,
  y = north, metres. `proj(lat, lon)` in build3 applies the OSM->LIDAR registration shift (measured, ~16 cm).
- Terrain: 8192² vertices, 2 m spacing, origin −8192 (so ±8192 m). Vertex (i, j) at x = −8192 + 2i, y = −8192 + 2j.
  `.ter` v9 heightmap is indexed `[y][x]` with y north (verified against vanilla). 8192 terrain loads fine in-game.
- `px_index(x, y)` -> (j, i) for the 2 m grids. INSPIRE parcels are already BNG: level = E − E0, N − N0.

## Build pipeline inside `build3.py main()` (order matters)

1. Load LIDAR grids, parcels; register OSM buildings against LIDAR roofs (shift).
2. `build_pieces` (roads split at shared nodes) -> `streetscape.densify_pieces` (smooth 3 m centrelines; `p.nids`
   stay aligned with `p.pts`, `None` for inserted vertices) -> LIDAR widths/centreline shifts -> Mapillary load +
   `refine_mapillary` -> `resolve_speeds` -> barriers close road pieces to AI.
3. Landuse/water parse, bridge decks (`make_deck` from LZ), **deck extension** where OSM bridge ways are too short,
   node heights, approach ramps that follow LZ until the DTM is trustworthy, `solve_road_profiles` (Whittaker smoother
   over the whole network), `flatten_corridors` (inverse-distance blending), deck cut-under, abutment pads, roundabout
   islands, lake/river carving (roads protected), water blocks (every channel pixel owned by one block).
4. Quantise terrain, `hs()` = final terrain height; `finish_deck`; layer painting; LIDAR building detection; dead-end
   houses/gates.
5. Road decals (with AI fields), traffic signals (`build_signals`), `uk_road.build` (markings/signs/boxes/humps),
   furniture + road wear, `streetscape.build` (pavements/kerbs), lamps, hedges/walls/fences, walkways + boundaries,
   railways, buildings, trees, then write terrain/meshes/materials/forest/scene/info.json and zip.

Full build ≈ 10 min (run it in the background); a `--clip` build of central Tonbridge ≈ 2–3 min.

## Verified BeamNG engine facts (don't re-derive; these cost real debugging)

- **rotationMatrix** (TSStatic, WaterBlock, SpawnSphere, forest items): the three ROWS are the object's x, y, z axes in
  world space. (Verified from west_coast_usa `trafficlight_city1.prefab` vs its `signals.json`.)
- **WaterBlock** surface = `position.z`; the box hangs below it.
- **Left-hand traffic**: `info.json` `"roadRules": {"rightHandDrive": true}`.
- **AI navgraph** (`lua/ge/map.lua`): DecalRoads with `drivability > 0`; default drivability of a decal is ≤ 0, so
  marking decals are not roads. With rightHandDrive the lane string is `'+'*lanesLeft .. '-'*lanesRight`, `'+'` = node
  order -> **one-way forward lanes go in `lanesLeft`**. Set `autoLanes: false` and `autoJunction: false` explicitly; road
  END nodes always merge with coincident ends, interior nodes never do. `speedLimit` is a string in m/s.
  `gatedRoad: true` for private roads.
- **Traffic signals**: the level's `signals.json` (instances at the stop line with `pos`/`dir`, controllers of type
  `lightsBasicEU`, sequences of phases) is what the AI obeys. Visible heads are TSStatics with the dynamic field
  `signalInstance: <instance name>`, `dynamic: true`, `useInstanceRenderData: true`; the vanilla head
  `/art/shapes/objects/trafficlight_city1.dae` has its lamps on object **+x** and needs a level material with
  `mapTo: "trafficlight"` (copied from west_coast_usa's definition).
- **Decals on meshes**: generated TSStatics use `decalType: "None"`; meshes that must show road decals (bridge decks,
  junction asphalt fills) go in the per-tile `*d.dae` shapes with `decalType: "Visible Mesh"`.
- Vanilla `/assets/meshes` foliage has no global materials; trees use east_coast_usa level copies with their material
  definitions copied into the level (`vendor/trees.json`).
- Renderer warns about >8192 material slots ("material cbv array exhausted"): it is a fallback, not a crash.
- Mapillary `aligned_direction` on signs = compass bearing the sign FACE points to (checked on no-entry signs).

## Data gotchas

- Public Overpass times out on this area -> use Geofabrik PBFs + pyosmium. The whole map is in Kent: the `kent`
  extract is enough.
- EA LIDAR WCS works in 2 km tiles; HTTP 429s are transient. The EA **DTM removes roads 10–25 m beyond mapped bridge
  ends** and interpolates under bridges — never trust DTM near decks; LZ (last return) sees the real road.
- OSM bridge ways are often shorter than the real span; decks are extended while LZ−DTM > 2 m with no vegetation.
  Decks never sag below the straight line between their ends (narrow bridges: the mapped line can miss the deck).
- Mid-air deck joints (deck pieces meeting over another road, e.g. A26 over A21 at Morleys) keep deck height: ground
  pads/pins only where an ordinary road continues.
- LIDAR building detector thresholds measured on this data: roof roughness < 4.6 and vegetation signal < 1.8 keep
  97.5 % of mapped buildings and pass 6 % of garden trees.
- Road widths from LIDAR: the kerb shows as the channel minimum either side of the camber (bare-earth DTM median
  stack; LZ 25th percentile stack where the DTM smoothed it). About 2.1k road sections measured.
- Mapillary: detections are noisy ±5–10 m; `refine_mapillary` uses the cameras that photographed each object for road
  + direction, drops < 2 images, stale (newer imagery facing it no longer shows it) and duplicates. "trash-can" includes
  wheelie bins put out on collection day. Pillar boxes are rarely detected -> OSM `amenity=post_box`.
  Speed-sign classes get misread (20/30/50): signs that match neither their road's limit nor an adjoining one are
  dropped; painted roundels always show the resolved limit.
- OSM in this area has no `area:highway`, no kerb lines and no yellow-box tagging. Yellow boxes come from looking at
  Mapillary photos (two confirmed in Tonbridge, listed in `data/box_junctions.json`).
- INSPIRE download needs a cookie jar: `curl -c jar -b jar -L https://use-land-property-data.service.gov.uk/datasets/inspire/download/<Council>.zip`
  (Sevenoaks, Tonbridge_and_Malling, Tunbridge_Wells). Only the 2023 snapshot is served.
- The road-profile smoother's lambda depends on sample spacing: solver and flatten both use `resample_uniform(…, 4.0)`.
- `bumps.py` results depend on the polylines walked; compare two builds along the SAME polylines.

## QA before reporting

- `python bumps.py [build/levels/tonbridge_sevenoaks] [x0,y0,x1,y1]` — kinks per 3 m along every drivable decal.
- `python signs_qa.py` — sign posts on a carriageway (should be ~0).
- Shared road-end height mismatch (all ends meeting at a node should agree < 5 cm) — see past PRs / inline snippets.
- `python render_top.py X Y HALF out.png` — top-down render (roads, paint, signs with facing arrows, buildings,
  fences/hedges). Look at it before claiming a visual fix.
- For data questions, look at actual Mapillary photos (images API, `thumb_1024_url`) rather than guessing.
- Aerial check: `python sat_fetch.py` (Esri World Imagery, 0.3 m, BNG, ~0.6 GB into `cache3/sat/`, ~25 min), then
  `python sat_qa.py index && python sat_qa.py scan && python sat_qa.py hotspots`, and
  `python sat_qa.py crop X Y HALF out.png` to look at a spot with the map drawn over the photo.
  `python nearest_way.py X Y [R]` prints the OSM ways (and tags) near a level point. The automatic flags are noisy;
  confirm by eye. Imagery is analysis-only — never trace or copy it into the map.

## Performance budget (last full build)

~16.4 M mesh vertices in 2,732 shapes, ~640 k forest items (incl. ~270 k hedge "tufts"), ~14.5 k road decals plus
~17.5 k road-wear decals. Maintainer reported FPS fine up to v3; later additions are untested for FPS. First things to
cut if performance drops: hedge tufts, road-wear decals, property-boundary hedges.

## Known gaps / ideas

- Aerial audit of v9 (2026-12-02) findings were fixed on branch fix/aerial-audit (v10):
  boxes from measured outlines (`polygon` in `data/box_junctions.json`); widths of town streets from the Land
  Registry corridor (`corridor_widths.py`, corridor minus 2 x 2 m footway, only urban two-way tertiary-and-below, corridor
  8-14.5 m, and only when wider than the LIDAR/default width); hatched centres from `data/hatched_centres.json`;
  chevrons auto-generated where a one-way splits/merges (>= 30 mph); bay lines along every aisle in surface car parks;
  double yellows now OSM `parking:*` tags first, then full length only on secondary+ roads in the centre, else only the
  10 m junction mouths; no default centre line in 20 mph zones / `lane_markings=no`; edge lines also on urban 40 mph+
  A/B roads; hand-checked OSM centreline errors in `data/centreline_offsets.json` (A21 near Tonbridge +3.5 m).
- Still open from the audit: on-street parking bays (no open data: OSM has < 20 parking-tagged ways here). 2+1 roads
  tagged only `lanes=3` (the old map's A228 Pembury bypass, now outside the area) need `lanes:forward/backward` in OSM.
- LIDAR (EA composite LZ) does NOT show parked cars, and the DTM smooths kerbs away under them, so neither can say
  where people park; the Land Registry corridor is the usable width signal on terraced streets.
- Yellow lines (parking restrictions) are still a town-centre heuristic — no open data.
- ~3,100 Mapillary signs are unclassified and not rendered; direction signs are not rendered.
- Ideas not yet done: parked cars, night lighting, land-use ground cover, LOD for distant buildings/boundaries.
