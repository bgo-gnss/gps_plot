# RTK network quality: state and forecast (`gpsplot quality`)

**Status:** draft. BGÓ asked for it on 2026-12-14. It runs on the laptop: yang
has neither `psql` nor DB credentials. The file feeds a quality strip on the
Vöktun page and its own sub-page there (aflogun `voktun`).

**Rule:** the quality file **never changes a light.** A red quality flag
means "the measurement is uncertain, confirm it with another pair". It never
means "motion unlikely". Rain is also what can set the slope moving, so
weather is shown only as context.

## Command

```bash
gpsplot quality --area svinafellsheidi \
  --long SVIN-SKFC,SVIE-SKFC,SVHC-SKFC --short SVIN-SVIE,SVIN-SVHC,SVIE-SVHC \
  --triangle SVIN-SKFC,SVIE-SKFC,SVIN-SVIE --reference SKFC \
  --stations SVIN,SVIE,SVHC,SKFC --weather-station 6499 --weather-name Skaftafell \
  --out <area dir>/graphs/quality/svinafellsheidi.quality.json
```

### Options

- **`--voltage-floor STA:RED:YELLOW`**: a station's minimum receiver voltage.
  Without one, the station's voltage is shown but grey ("ekki kvarðað").
  SVIN's floors come from the receivers work: the receiver reads about
  1.38 V below the battery.
- **`--no-db`**: skips `gps_health` and `weather`.

### Cache

Past days' hourly aggregates are cached in `~/.cache/gps_plot/quality/<pair>/`.

## The file (`schema: 1`, `kind: "quality"`)

### `state`: the last complete hour

- **`pairs`** — per pair:
  - the fixed share, and the fixed share over the last 24 h;
  - the share of the hour's epochs received;
  - the oldest correction age.

  A **long** pair (to the reference) is also levelled on its fix share; a
  **short** one is not.
- **`triangles`** — the triangle closure.
- **`reference`** — the reference's common motion.
- **`space`** — Hp30 and Kp. These apply to the long pairs only.
- **`stations`** — `gps_health`: minimum voltage, tracked satellites,
  receiver temperature and the voltage trend over 4 days.
- **`weather`** — the nearest IMO station, hourly.
- **`level`** — the worst of the GNSS-internal levels (the long pairs, a red
  short pair, closure, reference, space). Voltage and weather are not counted.

### `forecast`

- **`kp`** — NOAA's 3-hourly Kp: observed, estimated and predicted. Each
  value comes with the share of a long pair's hours expected to be
  unreliable at that Kp.
- **`level_24h`**, **`level_72h`** — from the highest Kp in that window.
- **`weather`** — the newest run of `saga.fcs` (model 9 = dini) for the
  weather station: t and r, the sum of r over 24 and 48 h, and the hours
  with rain near 0 °C. Context only.

### `series`

Hourly over the last 7 days, for the sub-page's figures:
- fix share per pair;
- closure;
- common motion;
- Hp30;
- voltage;
- weather.

## Calibration (2026-12-14)

Hourly aggregates of the 1 Hz `.pos` files. Fix and float hours are
medianed together, as the products use them.

### 1. Triangle closure versus fix share

The closure is SVIN-SKFC − SVIE-SKFC − SVIN-SVIE. Real motion cancels in it,
so whatever remains is error. Data: 29 Oct – 14 Dec 2026, 952 h. "Bad"
means over 10 mm horizontal or over 20 mm Up.

| smaller fix share of the two SKFC pairs | hours | bad | median closure |
|---|---|---|---|
| < 0.1 | 67 | 96 % | 50 mm |
| 0.1–0.3 | 92 | 89 % | 26 mm |
| 0.3–0.5 | 197 | 79 % | 18 mm |
| 0.5–0.7 | 311 | 18 % | 5 mm |
| > 0.7 | 285 | ≤ 3 % | 1–2 mm |

Hence `FIX_LONG = (0.5, 0.7)`: red below 0.5 and yellow below 0.7.

The rule holds for long pairs only. On the short SVIN-SVIE in 2018–2025,
2601 hours fixed under 0.1, and only 1 % of them were bad. A low fix share
there is harmless.

**A real shift at the reference mostly cancels in the closure.** On 14 Dec
05–07 UTC the SKFC common motion was 10–18 mm while the closure was 3–11 mm.
Hence the separate `reference` series: each long pair's offset from its own
trailing 72 h median, averaged over the pairs.

### 2. Space weather

Kp is 3-hourly (GFZ), carried over the hours. Its bins:

| Kp | < 2 | 2–3 | 3–4 | ≥ 4 |
|---|---|---|---|---|
| SVIN-SKFC 2018-07 → 2025-01, bad (offset from the 72 h median) | 32 % | 39 % | 53 % | 58 % |
| SVIN-SKFC fix share | 0.77 | 0.70 | 0.64 | 0.59 |
| SKFC closure, autumn 2026, bad | 25 % | 51 % | 72 % | 89–100 % |
| SVIN-SVIE (short) 2018–2025, bad | 4 % | 4 % | 3 % | 5–6 % |

Hourly maximum Hp30 shows the same pattern: SVIN-SKFC goes from 29 % bad at
Hp30 ≤ 1 to 70 % at Hp30 > 5. The worst days of autumn 2026 (31 Oct, 7–8 Nov,
19 Nov) had Hp30 of 5–6.7.

**So this is the ionosphere, on the long baselines only.** The short pair
does not react. Hence `KP_LEVELS = (3, 4)` for the long pairs, and the
`UNRELIABLE_BY_KP` table: archive / autumn 2026 as a range.

### 3. Weather is not a quality driver

In autumn 2026, warm and wet hours at Skaftafell (6499) looked 10–15
percentage points worse at the same Kp. The archive (2018–2025) did not
repeat this. Weather therefore stays context only.

Icing and snow on the antenna are **untested**. That would need SNR:
- the IMO PolaRx5 RINEX has no S observables (`sbf2rin` runs without `-s`);
- SKFC's Leica RINEX has S1/S2.

### 4. Receiver voltage

From `gps_health` `block_power_status`:
- **SVIN:** the minimum voltage fell from 10.5 V (Oct) to 9.5 V (9 Dec). It
  has been 11.2 V since 10 Dec. While under 10.2 V, SVIN-SVIE fixed 0.73 of
  the time against 0.89.
- **SVIE:** the minimum is drifting slowly downward, 12.85 V → 11.8 V
  (Apr → Dec).

## Sources

| What | Where |
|---|---|
| RTK 1 Hz | `/mnt_data/rtgpsdata/<pair>`. Older files in `/mnt_data/gps/rtk-timeseries`. The live directory holds 0-byte files for 2025-01 → 2026-10. |
| Receiver health | `pgdev.vedur.is` `gps_health` `block_power_status`, `block_satellite_tracking`, `block_receiver_status`. About 1 min, from Feb–Mar 2026. Query only short windows per `sid`; a full-history `GROUP BY` times out. |
| Weather | `pgread.vedur.is` `weather`: `obs.aws_hour` (Skaftafell 6499, Öræfi 35305, Kvísker 5316; no snow depth) and `saga.fcs`/`saga.par` (`ftime` = run, `otime` = valid time; 3 ECMWF, 8 ig, 9 dini) |
| Hp30 / Kp | `https://kp.gfz.de/app/json/?start=…&end=…&index=Hp30\|Kp&status=all` |
| Kp forecast | `https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json` |
| Not yet used | CODE GIM TEC (timed out from the laptop); Campbell `gagnauga.loggernet` (no access); SBF `status_1hr`; GAMIT autcln Good/Gap/BF (daily only) |
