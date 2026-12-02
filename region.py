"""The map's region: one place for the level origin, size and name. Every script imports these.

Level (0, 0) = British National Grid (EPSG:27700) E0, N0; x = east, y = north, metres; the terrain spans +-HALF.
The origin sits between Tonbridge (BNG ~559000, 146600) and Sevenoaks (~552900, 154800) so the 16 x 16 km square
covers E 547308..563692, N 143308..159692: Tonbridge, Hildenborough, Sevenoaks Weald, Sevenoaks, Riverhead,
Dunton Green, Seal, Kemsing, Otford and M25 J5. Changing E0/N0 invalidates every level-coordinate cache in cache3/
(grids, parcels, road widths, Mapillary) and every coordinate in data/*.json.
"""
E0, N0 = 555500.0, 151500.0
HALF = 8192.0

LEVEL = "tonbridge_sevenoaks"            # BeamNG level folder and default zip name
TITLE = "Tonbridge & Sevenoaks"
SUN_LAT, SUN_LON = 51.235, 0.225         # TimeOfDay latitude/longitude (map centre)
