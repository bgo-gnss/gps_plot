# gps_plot — the map lane (PyGMT)

Deep context for `maps.py`, routed out of `gps_plot/CLAUDE.md` when that file
passed its 150-line subdir budget a second time. **Moved verbatim** — the
conventions below are what keep four map functions from each inventing their
own coordinate source and colour vocabulary.

Read `../CLAUDE.md` first for the package summary and cross-references.

---

## Map lane (PyGMT, PLAN Phase 3 — deformation lane live)

`maps.py` — four map functions sharing the slice-1 conventions (coords from
`stations.cfg` via `gps_parser` or pre-resolved `StationCoordinate`s, zero
hardcoding — `DEFAULT_*` params, lazy pygmt guard, returns `pygmt.Figure`,
`outfile=` saves). All take `dem_grid=` for a hillshade background (slice 3).

- `station_map(stations, ...)` — coastline base + station markers/labels.
- `velocity_map(vectors, ...)` — `fig.velo` arrows + 1-σ error ellipses.
  Input: `VelocityVector` records from `velocity_vectors(stations, e, n, σe,
  σn)` (arrays, mm/yr) or `velocity_vectors_from_geojson()` (the `gps_api`
  `GET /velocities` product). WLS formal σ vs MLE honest σ flow through as-is
  (bigger ellipses); mixed `method` tags become color-coded layers
  (`DEFAULT_METHOD_COLORS`) + legend.
- `deformation_vectors(stations, obs_e, obs_n, models, ...)` — observed
  displacement field (mm, NaN = missing) vs N model `VectorField`s, with
  source stars, scale-reference arrow + color-keyed legend. Model fields via
  `mogi_model_field()` / `okada_model_field()` (lazy `gps_analysis` forwards;
  Mogi params match the `gps_api` `DeformationResult` product) or pass
  pre-computed mm arrays. `examples/mogi_vector_comparison.py` (Svartsengi
  observed vs two Mogi models + sample PNG) is now a thin caller of this.
  `scale_vertical=True` draws vertical displacements north (uplift up) with
  a north-pointing reference arrow; `value_labels={marker: text}` writes a
  text just past each named arrow's tip (`_draw_value_labels`, GMT step
  `values`). A reference arrow of 1000 mm or more is labelled in metres
  (`scale_text`: `2 m`, not `2000 mm`; rates keep mm/yr).
  `gpsplot map deformation` (BGÓ 2026-11-04, the Blue Lagoon maps):
  `--vertical`, `--values STA,…|all` (the total, `2.87 m`; signed with
  `--vertical`, `+1.32 m`) and `--late-start` (gpsprod
  `DisplacementSettings.late_start`: a station installed after `-s` is
  measured from its first days, drawn `STA*`); a station whose data ends
  before `-e` (`end_early` flag) is drawn `STA†`; both notes go in the title.
  `--with-vertical`: the Up as a second arrow (north = uplift) in
  `VERTICAL_COLOR` at the horizontal scale, its own legend entry, its
  `--values` in that colour (`field_values`).
  `--legend-at X,Y` (the vector legend's lower-left corner, map fractions from
  SW; velocity + deformation) and `--scale-bar-at CODE` (GMT justification,
  default BR) move them off the arrows, e.g. onto open sea.
- `slip_map(slip, ...)` — Okada distributed slip as colored fault patches +
  colorbar. Consumes the `gps_api` `SlipDistributionResult` mapping
  (`models/<region>_slip.json`; corners from per-patch lon/lat + plane
  geometry via `slip_patches_from_product()`, metric from
  `gps_analysis.local_coordinates`) or pre-built `SlipPatch` polygons.
  `view="map"` (surface projection) or `view="plane"` (along-strike ×
  down-dip km cross-section — the readable view for near-vertical dikes).

```python
from gps_plot.maps import station_map
station_map(["RHOF", "AKUR"], title="North Iceland", outfile="stations.png")
```

The dormant `gmtplot.py::velomap` recipe is now fully absorbed (velo layers,
DEM hillshade; its `fig.text` lon/lat swap fixed). Render tests are env-gated
on pygmt/GMT (`GMT_LIBRARY_PATH=$HOME/git/gmt/install/lib uv run pytest`).

## Command line: `gpsplot map`

`gpsplot map station|velocity|deformation|slip` (`map.py`) draws these
functions from stations.cfg patterns or a `--region` box: windowed velocity
fits (`--window`, `--last`, `--vertical`; plate removed by default), the stored secular rates, a
gps_api GeoJSON, displacements with Mogi fields, slip products. Design and
measured behaviour: `cli-subcommands-design.md`, step 7.

`--overlay FILE.geojson` (repeatable; `--overlay-pen`, `--overlay-fill`)
draws WGS84 outline layers over the background and under the symbols, e.g.
the LMÍ/NÍ Reykjanes lava flows (WFS `LMI_vektor:goslok_reykjaneselda` on
`gis.natt.is`, listed in the VÍ GIS registry `api.vedur.is/gis/layers`).

`--dem iceland` draws the spliced Iceland topo-bathymetry DEM
from the local GIS directory (`gis_dir` in postprocess.cfg `[PATHS]`,
default `~/gps-data/gis`, its README: `dem/` grids, `vector/` coast,
glaciers and lakes, `cpt/` your colour maps) at the level the map needs: the coarsest of 1″/3″/15″ that covers
the region and is no coarser than one 300-dpi output pixel
(`maps.iceland_dem`). An Iceland overview at 18 cm takes 15″ in ~2 s; the
3″ grid took 20 s and looked the same. It draws the IS 50V coast, not GSHHG:
the full one on local maps, and for overviews one without the islets under
0.2 km², which otherwise blot Breiðafjörður (`build_05_coast.sh`).
**2 m ArcticDEM on zooms (2026-10-31).** When the map's pixels are finer
than the 1″ level (a ~3 km box, or a zoom inset) and a 2 m area grid
covers the whole map, `--dem iceland` takes that grid instead: the
lon/lat copies in `dem/arcticdem_2m_ll/` (Svínafellsheiði, Seyðisfjörður,
the Reykjanes station clusters; built from `dem/arcticdem_2m/` by
`~/gps-data/gis/dem/build_08_arcticdem_ll.sh`, orthometric like the Iceland
DEM). A 2 m grid is shaded harder, from two directions
(`maps.FINE_DEM_SHADING`: `-A315/45 -Nt1.5`), so the slopes show. A zoom
inset picks its own grid the same way, so the overview keeps 1″ while the
inset gets 2 m, drawn as it is instead of the resampled, smoothed 1″. A map
the 2 m grid covers only partly keeps the Iceland DEM (no splicing).
Maps narrower than 0.1° in longitude get decimal minutes on the frame.

**Steep ground: `--steep [DEG[:COLOUR]]`** tints the land steeper than DEG
(default 30°, orange `#f0a050`) under the hillshade, on top of any
`--dem-zone`. The slope is taken over the DEM averaged 6 m wide, and
patches under 1000 m² are left out, otherwise single 2 m cells speckle.
Meant for landslide zooms (Svínafellsheiði, Seyðisfjörður). It works on
any DEM, but on the 1″ level it only catches long, steep slopes. With a
zoom inset it tints the inset only (BGÓ 2026-10-31: on the overview it
paints whole ice caps), and a track map's legend gets a line for it.

A track map's legend sits 0.5 cm above the bottom annotations
(`TRACK_LEGEND_GAP_CM`), so it no longer crowds the frame labels.

Glaciers and lakes follow BGÓ's GMT maps (`gogn/gmt_maps/*/volc-systems.gmt`):
- **Glaciers:** clipped to their outlines, coloured with an all-white CPT
  (`pol.cpt`) and their own gentle two-azimuth hillshade (`-A110/310 -Nt0.4`),
  with a thin outline. On local maps (pixels finer than 5″) they also get
  100 m contours annotated every 300 m.
- **Lakes and wide rivers:** filled as water.

The outlines are IMO's 2025 Sentinel-2 glacier polygons
(`glaciology:glacierpolygon_sent2_2025` on geo.vedur.is, "Útlínur jökla" in
the VÍ GIS registry). The lakes come from IS 50V `vatnafar_flakar`
(`fitjuflokkur` 701 with `yfirbordsvatn` 3 for lakes and 1 for rivers; 4 is
glaciers). IMO's GeoServer has no lake layer. Both are built by
`build_06_ice_water.sh`; `--glaciers` / `--lakes FILE|none` override them.

### Colours: land, sea floor, ice

Three options colour a `--dem` background, each with its own layer:

| Option | Layer | Default |
|---|---|---|
| `--dem-cmap` | land, z ≥ 0 | `lightgrey` |
| `--bathymetry-cmap` | sea floor, z < 0 | the `--dem-cmap`'s sea half when it has one (`geo`, `sealand`, a file reaching below 0), else gpsplot's `sea` blues; `none` = flat water without relief |
| `--glacier-cmap` | ice inside `--glaciers` | `white` |

A name is looked up in this order, first match wins (`palettes.py`):
1. an existing CPT file;
2. `NAME.cpt` in `cpt/` of the GIS directory (yours; it also overrides
   gpsplot's);
3. gpsplot's own `src/gps_plot/cpt/`: `lightgrey`, `slate` (the
   Bárðarbunga maps' blue-grey), `relief`, `sea`;
4. a GMT built-in CPT (`geo`, `sealand`, SCM `batlow`, cmocean `deep`, …);
5. a GMT colour (`white`, `200/200/200`) or colour list (`white,lightblue`).

`--dem-cmap list` prints every name. An unknown name stops before the map is
drawn and suggests close names.

A CPT **file** keeps its own z in metres, GMT's rule for files, and is cut
to the layer's range. To make one for the user directory, run
`gmt makecpt -Cbatlow -T0/2200 > ~/gps-data/gis/cpt/mine.cpt`. A GMT
built-in or a colour is stretched over the layer's range of the map. A
hinged GMT CPT splits at 0: `-T0/max` gives its land half and `-Tmin/0` its
sea half.

How it is drawn (`maps._dem_colours`):
- The three layers are stitched into **one** CPT, so land, sea and ice
  draw in one `grdimage`.
- Glacier cells move up by 100 000 m into the ice slices and take their
  own gentle hillshade.
- A second, NaN-transparent ice image came out red everywhere outside the
  ice: GMT `-Q` fails on such a grid here.
- **GMT rejects a CPT with a gap.** It then aborts `grdimage`, but the
  figure is still saved without its background. So `palettes.stitch`
  writes every boundary from one Python float and fills any gap. Before
  this, re-formatting the land top (2109.0035 as 2109) broke `sealand`
  and `solar`. `palettes.check_gaps` raises before drawing.
- `xarray.where` drops PyGMT's registration and geographic flags, so they
  are restored. It also refuses to align `grdgradient` output with its
  grid (the last digits of the coordinates differ), so the flat-sea
  shading uses numpy.

### Smoother relief: `--dem-smooth KM`

`--dem-smooth KM` runs a Gaussian filter KM wide (`grdfilter -Fg<KM> -D2`)
over the grid before the hillshade is computed. Only the shading is
smoothed: the colours, the coast and the glacier edges come from the
unfiltered grid and stay sharp. 2–4 km suits an Iceland overview, and the
filter costs about a second there. The filter is the `smooth` step, so
`--gmt smooth:filter=m3` gives a median filter instead.

### Smoother sea floor: `--sea-smooth KM` (2026-10-27)

On a local map the sea of `--dem iceland` is EMODnet's ~115 m cells (off
Reykjanes no multibeam survey covers the shelf), and the hillshade draws
them as blocks. `--sea-smooth KM` filters the sea floor alone, colours and
shading (`maps.smooth_sea`, Gaussian, step `sea-smooth`): land counts as
sea level inside the filter, so no land height spills offshore, and a
smoothed cell stays below −0.5 m, sea-coloured to the coast. Land, ice and
the coast are untouched. It hides the cells; it adds no detail. On a
lattice far finer than the filter (the `--dem arcticdem` maps) it
block-averages first, filters, and puts the result back cubically
(`SEA_SMOOTH_MAX_CELLS`): the full Gaussian on 7.5 m cells took ~2 min.

### ArcticDEM on a whole map: `--dem arcticdem` (BGÓ 2026-11-02)

`--dem iceland` takes a 2 m ArcticDEM area grid only when the output pixels
are finer than the 1″ level (zooms, insets). `--dem arcticdem` takes one for
a whole map too, when its box covers `AREA_DEM_MIN_SHARE` (75 %) of the map
(`maps.fine_on_map`): box-filtered onto a lattice of half an output pixel
(~7.5 m on the Svartsengi maps, not 124 M cells), land inside the IS 50V coast
from ArcticDEM where it has data, else the 1″ Iceland DEM (the strip south
of the Reykjanes grid), the sea from the Iceland depth (≤ −1 m; ArcticDEM
measures the water surface). Cached in `~/.cache/gps_plot/dem/`
(`<grid>-map-<hash>.nc`), with the fine-grid shading. The Svartsengi maps
use it with `--sea-smooth 2`: the harder 2 m hillshade otherwise draws the
shelf's ridges as bands; 2 km gives the calm sea of the Seyðisfjörður map.

### Scales: every symbol whose size means something has one (BGÓ 2026-11-01)

A map that draws a size in mm or mm/yr says, in its legend, how big a
given number is, drawn with the same pen and colour as the symbols:

- **arrows** (a rate): a reference arrow and `N mm/yr` (`velocity`,
  `deformation`, the track arrows);
- **lines** (a length, `--total`'s T lines): a sample T line and `N mm`;
- **dots** (a position, `--track`): the dot bar and `N mm (dots)`.

N is a 1-2-5 number at or below the size it stands for (the 90th
percentile arrow, the longest line, the farthest dot). A zoom inset with
its own scale draws its own. A map with no such symbol (a quiet week)
draws no scale. Numbers by the station names (`--total`) stay: the scale
reads the drawing, the label the station.

### File names: `map_{kind}_{area}_{selection}[_{extras}]`

A map is named after what it shows, not its first station
(`gps_plot.areas`). `--name` still overrides the name.

- **area:** the named box of `areas.AREAS` the map's region overlaps most
  (intersection over union ≥ 0.35): `iceland`, `reykjanes`, `hengill`,
  `katla`, `askja`, `krafla` and others. Otherwise it is the region's own
  coordinates, such as `22.8W-21.9W_63.75N-64.1N`. Add a box to the table
  and maps of that area take its name.
- **selection:** how the stations were chosen, joined by `+`:
  - `tos` for `--tos`;
  - `tos-<search>` for `--tos-search` (`--epos` → `tos-epos`);
  - the station patterns (`SEY?` → `SEY`);
  - the `--stations-file` labels.

  A plain `"*"` adds nothing.
- **extras:** the velocity windows and component, the deformation
  window and `mogi`.

| Map | File |
|---|---|
| `map station --tos-search "--epos" --dem iceland` | `map_station_iceland_tos-epos` |
| `map base` | `map_base_iceland` |
| `map station "*" --region -22.8/-21.9/63.75/64.1` | `map_station_reykjanes` |
| `map velocity --region … --last 7` | `map_velocity_reykjanes_20261009-20261016_horizontal` |

### GMT arguments: `--gmt STEP:KEY=VALUE`, `--gmt-config KEY=VALUE`

Every map is drawn in named steps. `--gmt STEP:KEY=VALUE` gives one GMT
argument to every PyGMT call of that step, or replaces gpsplot's own value.
The flag can be repeated. The steps are coast, smooth, gradient, glacier-gradient,
dem, contours, zones, glaciers, lakes, coastline, overlay, grid, stations, labels,
vectors, legend, frame and logo (`gmt_overrides.LAYERS`).

```bash
gpsplot map station --tos --dem iceland --region -17.9/-16.9/64.45/64.85 \
    --gmt glaciers:pen=1p,blue --gmt contours:W=0.5p,red \
    --gmt labels:F=+f9p,Helvetica-Bold,darkred+jTL --gmt stations:S=c0.3c \
    --gmt-config MAP_FRAME_TYPE=plain --gmt-config FONT_ANNOT_PRIMARY=8p
```

- **KEY** is a PyGMT long name of that call, such as `pen` or `area_thresh`,
  or one GMT letter, such as `W` or `A`; PyGMT's warning about letters is
  silenced. A bare `STEP:KEY` passes a flag. A KEY replaces gpsplot's value
  under either name: the table maps the long names gpsplot passes to their
  letters, and `test_alias_table_pairs_conflict_in_pygmt` proves each pair
  against PyGMT. `text` folds `font` and `justify` into one `-F` without
  complaint, so `labels:F=…` drops both.
- **Checked before drawing:** an unknown step or key stops with suggestions.
  So do the keys gpsplot sets itself: data, `region`/`projection`, and
  `dem:cmap`/`C`, because the glacier slices sit 100 000 m up in the
  stitched CPT. Use `--dem-cmap` and friends for colours.
- **Where a step applies:** `coast` applies to both coast calls, but the
  shoreline-only call over a DEM takes no fill (`land`/`water`). Neither
  coast call draws the frame: `--gmt frame:…` sets the frame and
  `--gmt grid:…` the graticule. `stations` applies to every station marker, including all four
  status symbols of a `--tos` map. `vectors` applies to the reference arrow
  of the vector legend too, so it keeps the scale.
- **`--gmt-config`** sets GMT defaults (`pygmt.config`) for the whole map,
  over gpsplot's title font and frame style. GMT rejects an unknown key or value when the
  config is entered, before anything is drawn.
- **Cost:** transparency (`dem:t=20`) is slow in GMT, about 40 s instead of
  9 s for a 1″ close-up.
- **Named options:** an option that keeps coming back becomes a named one,
  like `--glacier-cmap`.

### Frame, graticule and logo

The frame copies the iceland3 overview map (`gogn/gmt_maps/iceland3/iceland.gmt`
→ `icel-overv.pdf`), scaled from its 30 cm to the 12 cm default
(`maps.DEFAULT_GMT_DEFAULTS`):
- a plain 1.25p black frame;
- ticks and degree-minute annotations inside it, annotated on W and S only
  (`DEFAULT_FRAME = ("WSne", "af")`);
- a dashed grey graticule at the annotations.

The graticule (`grid` step) goes over the base layers, under the stations
and legends. The frame (`frame` step) is drawn last, since anything drawn
after it would hide the annotations inside the map. Both are `basemap` calls.
`+e` skips the annotations at the axis ends, which would pile up in the
corners. The slip plane view, a section rather than a map, keeps its ticks
and annotations outside (`PLANE_GMT_DEFAULTS`). A title rides on the axes
spec (`WSne+t…`): GMT refuses a separate `+t`
beside `WSne` when the title has spaces.

**Oblique maps: `--region LON/LAT/LON/LAT+r`.** The old map's tilted
graticule and upright longitude labels come from its oblique stereographic
projection with a corner region (`-JS-19/65 -R-25/63/-12.8/66.7r`):

```bash
gpsplot map base --dem iceland --dem-cmap icel --bathymetry-cmap lightblue \
    --projection S-19/65/12c --region -25/63/-12.8/66.7+r --save pdf
```

- A `+r` region (or GMT4's trailing `r`) is parsed into the map's
  lower-left and upper-right corners (`map.Corners`). Once the projection
  is known it becomes a `maps.CornerRegion`.
- That object is a tuple: GMT's lon/lat box around the rectangle
  (`mapproject -Wr`). So whatever needs a box takes it unchanged: the DEM
  level, `grdcut`, the scale-bar length.
- The coast call draws from its corner form (`gmt_region`).
- Station and vector filters use `maps.within`. It applies the box, then
  the rectangle itself (`contains`).
- The vector legend is placed by map fraction (`region_point`, `at`).
- `MAP_ANNOT_OBLIQUE=anywhere` writes the longitudes along their meridians,
  as the overview's `OBLIQUE_ANNOTATION = 0` did. East of the central
  meridian they read downwards, as in `icel-overv.pdf`. It has no effect on
  Mercator.
- On an oblique map, the scale bar and the vector legend sit higher, clear
  of the taller upright labels.
- A plain W/E/S/N region with `-JS` keeps GMT's meaning: a meridian and
  parallel boundary, which comes out fan-shaped.

**`--fissure-swarms`: the FutureVolc fissure swarms and central volcanoes**
on any map, as on the iceland3 overview.
- **Fill:** the land inside them is slate blue, from the closed polygons
  (`FISSURE_SWARM_ZONES`). With a DEM the colour sits under the hillshade.
  Without one it is a flat fill, and the sea is painted over it again.
- **Outline:** drawn from the FutureVolc GeoJSON as served
  (`FISSURE_SWARM_OUTLINES`), so no closing edge shows.
- **Building them:** both come from `vector/build_07_volcanic.sh`. If they
  are missing, the map stops with that hint.

```bash
gpsplot map station --tos --fissure-swarms --save pdf
```

**A full-Iceland map is an overview by default.** Neither `--region`
nor `--projection` given, and an extent of at least 8° × 2.5° (`map base`,
`--tos`, every station): the map takes the overview frame.
- **Frame:** `OVERVIEW_PROJECTION` `S-19/65/12c` over the corners
  `OVERVIEW_CORNERS` -25.2/62.9/-12.4/66.9+r, with the longitudes along their
  meridians.
- **Sea:** with a DEM and no `--bathymetry-cmap`, the light-blue sea of
  `OVERVIEW_SEA` under the sea-floor hillshade.
- **When not:** if a station falls outside the frame (Kolbeinsey), the map
  stays a Mercator box (`map._overview`). `--projection M12c` keeps the
  Mercator box too.
- **Logo, legend and scale bar over the sea.** `OVERVIEW_CORNERS`
  (-25.2/62.9/-12.4/66.9) widens the iceland3 frame just enough:
  - the logo, small (`OVERVIEW_LOGO_WIDTH` 1.6 cm), sits bottom left
    between the 24°W and 22°W annotations. The frame is drawn again over
    it, so an annotation stays on top should they meet;
  - the scale bar sits bottom right.
- **DEM by default:** a full-Iceland overview takes `--dem iceland` when
  it is built (`_iceland_dem_built`). `--dem none` keeps flat land.
- **The status legend finds its place** (`gps_plot.layout`): the free
  sea position nearest the top left, else the top right, the bottom left,
  the bottom right. The mask is 1 mm cells of the drawn DEM (z >= 0 is
  land), else of GSHHG land and lakes. The legend keeps clear of:
  - the station symbols;
  - the logo and the scale bar;
  - the degree annotations inside the frame.

  Without a free spot it keeps `jTR`. Mercator maps keep the fixed
  corners.

**Fissure swarms and central volcanoes: `--dem-zone POLYGONS[:CMAP]`.**
The overview recoloured them on the relief itself: `psclip
fisswarms_fil.xy` then `grdimage -Clightslategrey.cpt -Igrad.grd`, then
the outline. `maps.DemZone` does the same in the one DEM pass.
- **Colours:** the land cells inside each zone move up into their own
  slices of the stitched CPT (`ZONE_Z_OFFSET` per zone, above the glacier
  slices) and keep the land hillshade.
- **Overlaps:** sea cells stay sea. A later zone, and the glaciers, take
  the cells they overlap.
- **Outline:** each zone's outline is drawn over the DEM (`zones` step).
  `CMAP` `none` draws the outline alone. Without a DEM, a colour zone is a
  flat fill.
- **Files:** a path that does not exist is looked up under the GIS
  directory. The overview's own polygons are in `gis/vector/iceland3/`,
  copied from `/mnt_data/gps_gmt_data/isl`: 22 swarms, 33 volcanoes,
  `centralvolc2.xy` and the calderas.
- **FutureVolc:** `build_07_volcanic.sh` also writes its swarms and
  volcanoes closed, one polygon per outline, through
  `close_outlines.py`, as `vector/futurevolc_{fissure_swarms,central_volcanoes}_closed.gmt`
  (25 swarms, 28 volcanoes). The ÍSOR 2014 outlines are open and are
  closed explicitly:
  - a U open to the sea, or a nearly closed ring, gets its ends joined;
  - side lines (Krafla, Reykjanes-Svartsengi, Hrómundartindur) become a
    band along the swarm's axis. Where only one of a system's lines runs,
    the band reaches the nearest ÍSOR neighbour line, because a boundary
    two swarms share is drawn once (Hrómundartindur and Hengill).

  A closing edge across the sea is harmless, because a zone recolours only
  land. The raw GeoJSON stays for `--overlay`.

```bash
gpsplot map base --dem iceland --dem-cmap icel --bathymetry-cmap none \
    --projection S-19/65/12c --region -25/63/-12.8/66.7+r \
    --dem-zone vector/iceland3/fisswarms_fil.xy \
    --dem-zone vector/iceland3/centralvolc.xy \
    --dem-zone vector/iceland3/centralvolc2.xy:none --save pdf
```

The logo is the two-line Veðurstofa logo of the RTK plots
(`logos/vi_logos/VI_Two_Line_Blue.png`), 2.5 cm wide at the top left and
30 % transparent, as `rtk_gps` draws it with `alpha=0.7`. Its white ground
gives the faint box.

The old map's land colours are `icel.cpt` in the GIS `cpt/` directory:
- `--dem-cmap icel` gives the relief colours on land and its pale sea half;
- add `--bathymetry-cmap lightblue` for the old flat blue sea;
- `pol.cpt` is its all-white glacier palette (`--glacier-cmap pol`);
- `lightslategrey.cpt` is its blue-grey fill of the fissure swarms and
  central volcanoes, which also works as a land colour.

Any `--dem` grid is drawn with its NaN cells transparent and **no water
painted over it**, so a topo-bathymetry grid shows its sea floor. A
land-only grid still gets the flat water fill. `lightgrey` is 200, not
225, so white ice stands out. The hillshade is `-Ne0.6`; the old `-Nt1.5`
went near black on steep slopes.

`gpsplot map station --tos` plots the GPS stations of **TOS**, the station
register, instead of stations.cfg. That includes 13 stations stations.cfg
lacks, such as S001, SKA2 and DRA2. Each status gets its own symbol and a
legend with counts: continuous, external, campaign, discontinued
(`sources/tos.py`). The list is cached for a day; `--refresh-tos` refetches
it. TOS attributes are dated, and the current value is the open period
(`date_to` null):
- A `date_end` stored as an open period or as a zero-length one
  (HLFJ, GLER, KALT, STOR) means the station ended.
- A `date_end` period closed later revokes the end (GRVV, GRVM, GJAC).
- When two entities share a marker (SOHO), the running one wins.

Station maps label their stations only up to 60 stations; `--labels` and
`--no-labels` override this.

### Baselines on any map: `--baselines` (BGÓ 2026-11-05)

```bash
gpsplot map station --baselines reykjanes/yfirlit --dem arcticdem --layers reykjanes --save png
gpsplot map deformation --region reykjanes -s 20231109 --baselines SENG-KAST,GEVK-SUDV --save png
```

`--baselines` (repeatable, every map kind) draws straight lines between the
stations of pairs `A-B`, of an area of `station_areas.yaml` (its cdn slug: all
its baselines and `stacks:` pairs) or of `AREA/GROUP` (one `stacks:` group). A
reversed repeat B-A is the same baseline. The lines go over the background and
GIS layers, under the stations (step `baselines`; `--baseline-pen`, default
`1.5p,gray25`). With no station named a station map shows just the baselines'
stations (with `--margin` 0.03 unless given); the other kinds do so without
`--region`, and with one keep every station inside it.

### Which stations: `--tos-search`, `--stations-file`, `--no-stations`

- **`--tos-search "SEARCH"`** selects TOS stations with a `tos search`
  command line, in one quoted string: every expression and flag of
  `tos search` works (`--epos`, `--active-gps`, `--receiver polarx5`,
  `'name ~ *vík*'`, `contact.owner ~ …`, `--domain`, `--at`). gpsplot hands
  it to `tostools.tos.search_from_argv`, which parses it with the command's
  own parser, so the two never drift apart. The search is limited to
  `subtype = GPS stöð` unless it names a subtype; `'subtype = all'` lifts
  that. A search value may start with `--` (`cli/map.py` joins it to the
  option, as it does for west longitudes).
- **Legend groups** are the status for GPS stations and the subtype for a
  mix (a GPS station keeps the red triangle). `--group-by CODE` groups by
  any open TOS attribute. Groups other than the statuses take the symbols
  of `maps.GROUP_STYLES` in order.
- **`--stations-file FILE[:LABEL]`** (repeatable) reads stations from
  `MARKER LON LAT [NAME]` text, a CSV with marker/lon/lat columns, or
  GeoJSON points (`sources/station_files.py`). Each file is one legend
  group. Alone, the files are the whole map; beside stations, `--tos` or
  `--tos-search`, they are drawn with them, inside `--region`.
  A table in another frame (`--stations-frame isn93`, or a header that
  names one, e.g. `X (ISN93) [m]`) is read by `geofunc.points` — tab, `;`
  or space separated, decimal commas, any header — and converted to lon/lat.
- **`--nearest`** links each `--stations-file` point to the nearest
  station (stations.cfg, `--tos` …, the chosen ones, on the map or just
  off it): a thin arrow, its geodesic
  distance along it (white halo, upright), links shorter than the station
  symbol skipped. The list is printed and written to `--nearest-csv FILE`,
  else beside the saved map as `<name>-nearest.csv`
  (`maps.draw_links` / `maps.MapLink`; `geofunc nearest` does the same
  from the command line against any candidate table).
- **`--nearest-from FILE`** draws the links of a list made elsewhere
  instead (`gpscoord nearest`, e.g. `--data-before 20231110 --join
  LISK+LISF`: stations with data from before the dike, a moved station as
  one); a moved station `A+B` links to its last mark. `--nearest-ranks 1,2` draws the second
  nearest too (dashed grey, `maps.draw_ranked_links`), from a `gpscoord
  nearest -k 2` list.
- **`--no-stations`** draws no station symbols or names, on station,
  velocity and deformation maps; the stations still set the extent.
  `gpsplot map base` is a station map without stations, Iceland when no
  `--region` is given.

```bash
gpsplot map station --tos-search "--epos" --dem iceland --save pdf
gpsplot map station --tos-search "'subtype = [GPS stöð, SIL stöð]'" --save pdf
gpsplot map station --tos-search "--active-gps" --group-by continuity --save pdf
gpsplot map station --tos --stations-file planned.txt:Planned --save pdf
gpsplot map station "*" --region=-22.76/-22.07/63.80/63.975 --labels \
    --stations-file ~/gps-data/data/reykjanes-borholur/borholur.tsv:Borholur \
    --nearest --nearest-csv ~/gps-data/data/reykjanes-borholur/borholur-naesta-gnss.csv \
    --dem arcticdem -d ~/gps-data/fig/reykjanes-borholur --save pdf,png
gpsplot map base --dem iceland --dem-smooth 2 --save pdf
```

```bash
gpsplot map station --tos --dem iceland --region -24.8/-13.2/63.2/66.7 \
    --projection M18c --title "GPS stations in TOS" --save pdf
gpsplot map velocity --region -22.8/-21.9/63.75/64.1 \
    --window 20231027:20231109 --window 20231123:20231205 \
    --dem iceland --save pdf
```

## Regional maps: layers, insets, names (2026-10-16)

Prototyped on Reykjanes, after BGÓ's `gmt_maps/bb_grein/fig3b-overvlabel.pdf`:

```bash
gpsplot map station "*" --region reykjanes --fissure-swarms --dem iceland \
    --layers reykjanes --inset svartsengi --save pdf
gpsplot map velocity --region reykjanes --dem iceland --layers reykjanes \
    --inset svartsengi --window 20250801:20251001 --save pdf
```

- **`--region NAME`** takes an `areas.AREAS` box (`reykjanes`,
  `svartsengi`, …), as `--inset` does. `svartsengi` was narrowed to the
  dense cluster (-22.57/-22.35/63.825/63.91) for the inset.
- **`--layers NAME[,NAME…]`** (`gis_layers.py`): named GIS layers with
  their own look and their own `--gmt` step, drawn in preset order
  (roads under the lavas that cut them, barriers over the lavas). Layers:
  `roads` (IS 50V, vegflokkun 1/2/4), `towns` (IS 50V urban areas,
  named), `lavas` (LMÍ/NÍ 2021–2025), `graben` (Grindavík, Nov 2023 and
  Jan 2024), `fissures` (LMÍ/NÍ eruptive fissures), `barriers` (IMO lava
  barriers), `places` (authored `places.txt`: IS 50V names neither the
  Svartsengi plant nor the Blue Lagoon). Presets: `reykjanes` (all),
  `infrastructure`, `eruptions`; `--layers list`. Built by
  `vector/build_08_reykjanes.sh`; a missing file stops with that hint.
  `--overlay` stays for anything ad hoc.
- **Station names keep off each other** (`declutter.py`): for each name,
  crowded points first, the spots round its symbol and then rings further
  out with a leader line (`leaders` step); the first whose box overlaps no
  name, symbol, place name or the map edge. No free spot: the old default
  (up right). Applies to every station and velocity map with a known
  projection, so labels on uncluttered maps barely move.
- **Zoom inset `--inset BOX`** (`insets.py`, station and velocity maps):
  the box is outlined on the map and drawn again, 6 cm wide, with its
  stations named there and not on the map (their place names too).
  Vectors in it get their own scale (`ZOOM_ARROW_CM`) and reference arrow
  when the map's would leave the box.
- **Iceland locator**, default on unless the map is all Iceland
  (`--no-locator`): the small oblique Iceland of fig1b
  (`bb_grein/volc-systems.gmt` overview), drawn straight on the map with
  no frame and no sea: white land, black coast, slate fissure swarms
  with outlines, near-white glaciers (IMO 2025) with outlines, central
  volcano outlines (FutureVolc), the map's box in red. All outlines 0.2p
  (fig1b's `-W1`). Before 2026-10-26 it sat in a white framed box (fig3b).
- **Placement** (`layout.build_box` for Mercator, `SeaLayout.place(...,
  on_land=)`): logo, scale bar and vector legend reserved, symbols and
  their names blocked; an inset takes the nearest free sea spot, then
  land off the symbols; with no room inside it goes right of the map
  (the locator under the zoom inset). On Reykjanes both go beside: the
  peninsula fills the box.
- **Scale bar** `--scale-style fancy|plain`: fancy (checkered, `km`
  above, fig3b) by default, plain on the overview. The insets are drawn
  after logo and scale bar: an inset leaves GMT on its own -R/-J.

Known: place names may still overlap each other (Reykjanesvirkjun /
Reykjanesviti, Svartsengi / Bláa lónið); the vector legend has no box and
can sit on land labels. Lava colour per eruption is not done (one fill).

## Velocity maps read the velocity product (2026-10-16)

Fixed and running windows can share one map, e.g. Bárðarbunga:
`--window 20180301:20230228 --last 365 --last 91
--window-colors black,blue,red --no-short-tier`. Colours follow fixed
`--window` entries first, then running `--last` entries (default palette
unchanged). `plots.yaml` map `stations: area` and `ts_stations: area`
resolve membership from its `area:` in station_areas.yaml. The standard
associated series carry the same windows, `--rate-colors`, and
`--rate-no-short-tier` coverage policy; a missing station is skipped.
`--events 'YYYYMMDD,gray,approximate date'` adds a labelled display-only
vertical marker, without changing the scientific event/step catalogues.


Windowed velocity maps (`--window`, `--last`) no longer fit their own line:
they call `geo_dataread.velocity.estimate_velocities`, the estimator of
`gps-velocities`, so a map, a velocity file and a model input are the same
numbers (BGÓ 2026-10-16; design in memory `velocity-product`).

- `--ref plate-periodic` (default: the stored seasonal removed), `background`
  (`detrend`, the old name: secular + seasonal removed, the transient) or
  `plate`. A station without a stored record falls back to plate and is drawn
  in its window's colour, pale (`@55`), as its own legend line
  `… (plate only)`.
- `--view declared` is the default for velocity maps (the product's: raw
  less the declared blunder epochs, no detection); `cleaned` and `raw`
  remain.
- σ is honest: formal × the station's empirical k(T) (`sigma_method` in the
  product); `--min-snr` filters on it. Ellipses carry `corr_en`.
- Refused stations (too few epochs, window not covered, a declared step
  inside, …) are named on stderr with the reason; `--min-epochs` sets the
  product's `min_obs` (default 5; `min_cover` 0.8 keeps sparse windows out).
- `--velocities FILE` draws a product set (`.jsonl`/`.csv`/`.gmt`) instead of
  estimating; `--velocities-out DIR` writes the set a map draws. Measured:
  the map from the file is pixel-identical to the map that wrote it.
- `--tType TOT` and `--session 8h` are refused for windowed maps (the
  product reads the 24 h `.pos`; 8 h is deferred). The secular map (no
  window) still reads the detrend records (phase 2 of the product).

### Landslide slopes: relative arrows, short windows that only show when the ground moves (2026-11-01)

Made for the Seyðisfjörður slope stations (SEY?-SEYD). A line through one
week of daily solutions has a rate σ of a few hundred mm/yr, so a 7-day
arrow is noise most weeks. These options make it appear only when the
slope really moves:

- `--vector-ref STA`: every arrow relative to STA's rate in the same window
  (σ in quadrature); STA itself draws none.
- `--short-step`: a window of at most 31 days is the step of its days
  against the 14 before them (two medians,
  `gps_analysis.recent_step`), as a rate. With `--vector-ref` it is
  measured on the daily baseline STA-REF.
- `--short-snr R`: a short window draws an arrow only when |v|/|2σ| >= R.
- `--short-downslope [DEG]`: it must also point within DEG (default 45) of
  the DEM downslope at the station.
- `--short-coherent N`: and at least N stations must pass, or the window
  draws nothing.
- Stations without an arrow are drawn as a dot and their name. With
  `--short-snr` a map with no arrows is still made (a weekly series needs
  every frame).

- `--total`: each station's horizontal displacement since its first days
  (median of the first 14 days to the median of the last, on STA-REF with
  `--vector-ref`): a purple line the way it moved, ending in a T bar
  (length ~ displacement, not an arrow), and the number by its name. Antenna or equipment steps in the series
  count too.

With no `--scale` each map picks its own (the 90th-percentile arrow 2 cm):
in an event week the 7-day arrows set it, in a quiet week the long window's.
A map with no arrow has no legend arrow; a legend line says nothing moved
above the noise in its windows. plots.yaml's `seydisfjordur_velocity` was
the daily map until 2026-12-02 (now `seydisfjordur_track` with
`--track-recent-*`); `tools/event-series/` draws the weekly maps of an event.
`--locator-corner BL` puts the Iceland locator on top of the vector legend
(as on a track map's), at the map's left edge. The legend has a sample T
line with its length (`--total`'s scale) and, with `--total`, the "last
datapoint" line of the track maps (green: the map's day or the one
before). On a map taller than wide the legend keeps its size in cm.

**The sea under the 2 m ArcticDEM** (`maps.sea_spliced`): the 2 m area
grids measure the water surface (Seyðisfjörður's fjord is +17 to +42 m) and
drew the fjord as land. Cells off the IS 50V coast now take the 1″
topo-bathy depth (at most −1 m). The spliced grid is cached as
`~/.cache/gps_plot/dem/<grid>-sea.nc` and rebuilt when an input is newer.
`--steep` leaves out the cells next to the sea.

## Station tracks since an event: `map station --track` (2026-10-28)

BGÓ's design for the Svínafellsheiði landslide (after the time-coloured
GNSS dots of Sigmundsson et al. 2015). `gpsplot map station ... --track
EVENT|DATE` (`track.py`, numbers apart from drawing):

- **Dots:** each station's daily horizontal position (cleaned view, plate
  removed, network common mode off, screened on the horizontal σ only) with
  the line + annual + semiannual of a window before the event removed
  (`--track-pre`, default 3 years up to 7 days before the onset), zeroed on
  the 14 days before the onset; from `--track-before` (30) days before it.
  Coloured by days since the onset (`--track-cmap`, turbo: blue old, red
  newest), joined by a fine dotted path in time order. Before the onset the
  dots sit on the station; after it they walk away.
- **Arrows** (a station that moved: rate since the onset > 3σ): the rate
  since the onset (blue) and of the last `--track-recent` days (red, default
  14) with 1-σ ellipses; σ = white noise floored at the pre-onset daily
  scatter (a few days fit a line too well). `--no-track-arrows`.
- **Too few days for a rate** (< 5 after the onset, SVIN): its displacement
  (the mean of its two newest days) in the legend, black, no arrow.
- **Legend** lower left, just above the longitude labels: the arrow
  reference and the dot scale on top, a line per number in the arrow's
  colour; the Iceland locator sits on it (`--locator-corner BL` implied).
- The onset is an `events.yaml` id (or a unique part of it), so a
  plots.yaml product redraws itself with every new solution; or `Nd`, N
  days before today (`--track 365d`: a daily map whose window moves with
  it, plots.yaml `seydisfjordur_track`, with `--track-trend keep` because
  the slope's creep is the signal).
- 7 days was tried and dropped (2026-10-28): all of SE Iceland moved
  together over 21-27 Oct 2026 (~600 mm/yr at SKFC/SLEC, not in the
  network common mode), so a 7-day rate showed that, not the slope.

## Installing the lane

The `maps` extra is `pygmt>=0.19` (PyPI) on top of a **system GMT ≥ 6** C
library (OS package, conda-forge `gmt`, or from-source via
`GMT_LIBRARY_PATH`) — `uv sync --extra maps`. Import of `gps_plot` or the
matplotlib lane never needs it: `maps.py` guards the pygmt import lazily, so
a production install without GMT is unaffected. `--tos` needs tostools
(the `tos` extra, or the editable sibling in the gpslibrary env), imported
only when the station list is fetched.

## Cross-References

- `../CLAUDE.md` — package summary, layout, console scripts
- `../../gps_analysis/CLAUDE.md` — Mogi/Okada forward models behind the
  model fields
- `../../gps_api/CLAUDE.md` — the `/velocities` and slip-distribution
  products these consume
- `detrend-lane.md` — the other deep lane (cleaned view, workbench, pickers)

## Summary (moved verbatim from CLAUDE.md, 2026-10-31)

`maps.py` — four PyGMT functions sharing one set of slice-1 conventions
(coords from `stations.cfg` via `gps_parser`, zero hardcoding, lazy pygmt
guard, `dem_grid=` hillshade on all of them): `station_map`, `velocity_map`,
`deformation_vectors`, `slip_map`. They consume `gps_api` products directly,
and the dormant `gmtplot.py::velomap` recipe is fully absorbed into them.
`gpsplot map station --tos` plots every TOS GPS station by status
(`--tos-search "…"` takes any `tos search` line, `--stations-file` adds
sites from files, `map base`/`--no-stations` draws none), and
`--dem iceland` draws the spliced Iceland DEM at the level the map needs
(the TOS current-value rules are in the lane doc). Regional maps
(2026-10-16): `--region reykjanes`, `--layers reykjanes` (roads, towns,
lavas, graben, fissures, barriers, places), `--inset svartsengi` (zoom box),
the Iceland locator and decluttered station names. Windowed velocity maps
read the velocity product (`geo_dataread.velocity`; `--velocities FILE`,
`--velocities-out DIR`, `--ref plate-periodic|background|plate`). Signatures, inputs and
the install story are in **[`docs/map-lane.md`](docs/map-lane.md)**.

```python
from gps_plot.maps import station_map
station_map(["RHOF", "AKUR"], title="North Iceland", outfile="stations.png")
```
