# Contributing

Thanks for helping improve the Tonbridge & Sevenoaks map. These rules apply to people **and** AI agents.

## The one hard rule: never commit to `main`

- `main` is the reviewed, releasable branch. **Do not commit or push to `main` directly — ever.**
- Every change, however small (including docs), goes on its own branch and reaches `main` only through a
  **pull request that the maintainer reviews and merges**. Contributors do not merge their own pull requests.
- Do not force-push to `main`, rewrite its history, or delete it.

## Workflow

1. Update your local `main`: `git checkout main && git pull`
2. Create a branch from it, named by type:
   - `feature/<short-name>` — new map content or generator capability (e.g. `feature/bus-lanes`)
   - `fix/<short-name>` — bug fixes (e.g. `fix/a26-bridge-clearance`)
   - `data/<short-name>` — data-source or config changes (e.g. `data/box-junctions-sevenoaks`)
   - `docs/<short-name>` — documentation only
3. Commit in small, focused commits with clear messages (what changed and why; mention the place in the map if it is
   a location-specific fix, e.g. "Quarry Hill Road, Tonbridge").
4. Push the branch and open a pull request against `main`. In the description include:
   - what you changed and why, and which areas of the map it affects;
   - how you checked it (test build area, QA script output, top-down render, in-game screenshots);
   - anything you could not verify (especially if you did not load it in BeamNG).
5. Wait for review. Address comments with new commits on the same branch.

## Before opening a pull request

- Run a test build of an affected area: `python build3.py test.zip --clip x0,y0,x1,y1`
- Run the checks that apply: `python bumps.py`, `python signs_qa.py`, and render the area with `render_top.py`.
- If you changed anything that affects the whole map, do a full build and report the stats line (vertex count,
  signs, markings) so performance changes are visible in review.
- Say whether you tested in-game. Don't install a new zip while BeamNG is running.

## What must never be committed

- `mapillary_token.txt` or any other credential (it is git-ignored — keep it that way).
- Downloaded data (`cache/`, `cache3/`), build output (`build/`, `*.zip`), logs.
- BeamNG game assets (textures, meshes, `.dae`, material files copied out of the game). Reference vanilla
  content by its path instead; the map must stay vanilla-content-only.

## Accuracy standards

The map is used for UK driving-test practice, so road markings, signs and speed limits must follow the real roads:

- Prefer observed data (Mapillary detections, LIDAR measurements, OpenStreetMap tags) over rules; use the UK rules
  (TSRGD 2016 / Traffic Signs Manual / Highway Code) only to fill gaps, and say so in the PR.
- Don't invent features that cannot be verified (e.g. yellow box junctions are only added where a photo shows one).
- Corrections to OpenStreetMap itself are welcome, upstream at openstreetmap.org, following OSM's own rules.

## Data licences

Contributions that add data must keep its licence and attribution (see README). Do not add data whose licence does not
allow redistribution in a derived map.
