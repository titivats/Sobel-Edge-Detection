# AVTR — Automatic Vision Tab Router

Windows desktop workflow for reviewing AUROTEK AUO6000 PCB images, tuning Sobel edges,
and training a DINOv2-based GOOD / NG classifier. The production UI is in English.

## Current release — 2026-10-03

- **SPEC** on the Production screen opens recipe-specific **Max Inner / Max Outer (mm)**
  settings. **SAVE SPEC** saves edited recipes to the app configuration; switching recipes
  keeps pending edits, and **CANCEL** discards them. Values must be finite and non-negative.
  The button displays the most recently saved recipe and its limits, and opens that recipe.
  The Production toolbar uses **SETTING** to access the three workflow tabs.
  Production first requires a complete, confident GOOD model result, then measures the
  saved A/B side on each new original image and applies the inspected route's SPEC.
  A known exceeded limit is NG; unavailable or incomplete measurement is FAULT/HOLD.
  The latest SPEC displayed on the button is informational; inspection always selects
  the limits belonging to the actual board route.
- **START AUTO** polls for new stable Result files and their complete image sets. It waits
  for the next board instead of stopping at the end of the loaded queue. SQLite claims
  prevent duplicate processing across restarts. Results and images are stored in the app's
  `production_results.sqlite` and `production_evidence` folder, outside machine data.
  Live image assignment uses capture SN/cut identities instead of acquisition-gap guesses.
  Unchanged Result/capture files are indexed without repeated parsing. Missing or unstable
  images time out; interrupted claims still block when their source files have disappeared.
  Source hashes are checked again when evidence is recorded. A result arriving after HOLD
  is recorded as FAULT, and only one app instance can use a runtime configuration.
  FAULT is displayed as **FAULT / HOLD**, separately from a measured/classified NG.
- Full HD (1920×1080) layout, maximized on launch, with previews fitted to the available space.
- Stable Sobel preview scale when navigating images or resizing the workspace.
- Shared image labels and preparation settings between **2 SOBEL TUNING** and **3 TRAIN IMAGES**.
- Training button: **START TRAIN THE MODEL**.
- Run **TEST ALL … IMAGES**, review the predictions, then press **SAVE TESTED SETTINGS**.
- **SELECT PCB EDGE A/B** is available on **2 SOBEL TUNING** for its selected image, with Original / Sobel views
  and A / B / NOT SURE choices stored separately from GOOD / NG labels.
- Select A/B or click near a detected edge in the Sobel view to highlight that side
  in cyan and immediately fit a blue straight reference from its observed side strips.
  Blue is a visual guide only. Measurement zero comes from normal PCB Sobel samples
  outside the recorded cut span and appears green when measuring. Red/yellow mark
  **INNER LINE MAX / OUTER LINE MAX**. Review and press **SAVE EDGE**;
  there is no confirmation checkbox. Each image needs its own save confirmation.
  **EDGE_ONLY** can be saved without mm values if normal PCB samples are insufficient.
  **MACHINE REFERENCE** optionally shows the selected side's recorded tangent.
  NOT SURE clears the measurement and revokes this image's confirmation when saved.
- **MEASUREMENT EDGE** shows **Inner Cut (MAX) / Outer Cut (MAX)** in mm for the
  selected side. Clicking rechecks source data; changing sides refreshes the result.
  Maxima are restricted to recorded Start–End travel including the bit radius at both ends.
  Partial results cover accepted samples only. Missing normal PCB support displays N/A;
  the old blue-guide straightness checks no longer gate measurements.
- Zoom the Sobel view with the mouse wheel or **+ / −**; right-drag pans and **FIT**
  resets the view. Original follows the same crop. **MAX INNER / MAX OUTER** focus
  the measured extrema, with red/yellow mm labels on the Sobel image. Display zoom
  does not change measurements or saved source coordinates. Zero/unavailable extrema
  have no focus target. Click selection requires a detected edge within 20 source pixels.
- Edge selection reuses each side's analysis within the current image dialog while
  rechecking source provenance before showing requested measurements. Reloading references
  clears cached analysis. Navigation consumes pending Sobel redraws, and entering training
  refreshes the preview once. Measurement values appear in one result panel.
- The model-status message is above the training controls on the right, leaving more room for images.

This is a development application, not a certified production inspection system.
The conveyor adapter is simulation-only; no real PLC control is provided.

## Install and launch

For the packaged Windows release, open `AVTR.exe` from the application folder.
Keep `_internal` beside the executable when copying the release to another PC.
This folder contains the libraries that AVTR loads directly at startup.

For single-file distribution, copy `dist/portable/AVTR.exe` to a writable
folder on the destination PC. This edition extracts its bundled libraries to a
temporary folder at each launch. AVTR stores runtime files such as settings and
inspection history beside the executable, just as in the folder-based release.

To rebuild the folder from the repository root in a development environment with
the application requirements and PyInstaller installed:

```powershell
$icon = (Resolve-Path RouterVisionStudio/assets/avtr.ico).Path
.\venv\Scripts\python.exe -m PyInstaller --onedir --windowed --noupx --name AVTR --icon $icon --add-data "${icon}:assets" --distpath build/release --workpath build/work --specpath build RouterVisionStudio/production_app.py
```

The resulting application is `build/release/AVTR/AVTR.exe`.
To build the single-file edition, use `--onefile` and a separate
`--distpath build/portable` in the same command.

From the repository root in Windows PowerShell, using Python 3.10 or newer:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\RouterVisionStudio\run.bat
```

Open **SETTING** to create and confirm a password on first use. AVTR stores the
salted password hash in the current Windows user's local application data.
If `AVTR_SETTINGS_PASSWORD` is set before launch, AVTR uses that password instead.
The first model-training/inference run may need internet access to download the DINOv2 backbone.

On a new checkout, choose a data source through **SETTING → 1 DATA SOURCE**.
Do not copy `config.example.json` unchanged: its machine paths are examples.

## Image workflow

1. **DATA SOURCE:** choose `SepData`, `Picture`, the corresponding `Sep.Net`, or their parent.
   Selecting a source with images opens **2 SOBEL TUNING** automatically.
   Multiple exports require an explicit choice; a single ProductId and unambiguous panel assignments
   are required for the completed Settings workflow.
2. **SOBEL TUNING:** review Original / Sobel, adjust parameters, and save images as GOOD or NG.
3. **TRAIN IMAGES:** review the shared examples and press **START TRAIN THE MODEL**.
   At least five eligible saved examples of each class are required to start.
   This minimum alone does not establish model quality.
4. **TEST ALL … IMAGES:** test the matching model against the selected image set.
5. **SAVE TESTED SETTINGS:** save only after successful testing with unchanged inputs.

Checkpoints must match the ProductId and `sobel-magnitude-v1` preprocessing contract.
Missing identity is rejected. The model quality gate requires validation accuracy of at least
80%, recall of at least 50% for each class, and consistent validation counts.
Missing images, changed source data, invalid model output, or low-confidence GOOD predictions
prevent release in the simulated production gate.

## Router references and measurement limits

### Live board workflow

1. Save tested Settings for the inspected ProductId / route and expected cut count.
2. Save the trainer's A/B choices for each cut in **2 SOBEL TUNING**. The template binds
   ProductId, recipe content hash, table, program, layer and cut point. A matching
   **SAVE EDGE** confirmation is required. The next board reuses only the side;
   its contour, normal PCB zero and geometry are read again.
3. Set the inspected recipe's **SPEC**. Use **CAPTURE DATA** on **1 DATA SOURCE** to
   select the folder containing per-capture JSON records. An empty configuration can
   use the reference manifest selected in edge review for historical replay.
4. Close **SETTING**, press **ACK / RESET**, then **START AUTO**. New files must remain
   unchanged for the configured stability interval (default 2 seconds). A Result plus
   every expected cut and matching capture geometry is required. Missing data is allowed
   a settling interval (default 30 seconds) before being recorded as FAULT/HOLD.
5. A board advances only after model and SPEC both pass. NG/FAULT stops AUTO.
   **RETRY HELD BOARD** on DATA SOURCE permits an explicit retry of the latest held or
   interrupted board; close Settings, ACK, then START AUTO. Prior attempts are retained.

The capture reader accepts the existing `nominal-router-reference-v1` manifests and
`recorded-router-captures-v1`. The latter has `source_files` with immutable path/SHA256
records, `scale_mm_per_px_xy`, and an `images` list. Each image supplies:

```json
{
  "name": "20261002_120010.bmp",
  "sha256": "<image SHA256>",
  "size_px": [1440, 1080],
  "csv_sn": "<CSV SN>",
  "result_file": "_20261002_120030.csv",
  "result_path": "C:/AUO6000/Router/Result/_20261002_120030.csv",
  "cut_point": 1,
  "reference_context": {
    "product_id": "PRODUCT-A",
    "recipe_name": "PRODUCT-A.rcp",
    "recipe_sha256": "<recipe SHA256>",
    "table": "LeftTable",
    "program_key": 1,
    "layer": "Cut",
    "cut_point": 1
  },
  "motion": {
    "alignment_applied": true,
    "start_end_xy_mm": [[0.0, 0.0], [4.0, 0.0]],
    "camera_xy_mm": [2.0, 0.0],
    "diameter_mm": 1.3,
    "offset_xy_mm": [0.0, 0.0],
    "rotation_rad": 0.0
  }
}
```

These values must come from the capture's machine records; example numbers are not
calibration or actual machine coordinates. Start/End already include alignment, so
offsets are not applied a second time. The reader checks OffsetX/Y and available
BitDiameter/RotateAngle against the hashed Result row. Recipe and Result must be hashed
sources. Reversed horizontal and vertical travel retain the A/B material-side convention.
Do not point manifests at continually changing whole logs/databases: export an immutable
capture snapshot instead. Duplicate matching records are rejected rather than picking one.

The supplied historical logs do not contain per-image segment IDs or actual camera XY.
This implementation reads live capture records; it does not invent those missing fields
or claim to export them from an unsupported proprietary machine format. Physical accuracy
validation and real PLC integration remain deferred at the user's request.

The A/B selector needs an image-bound reference manifest and its original source files.
Use **LOAD REFERENCE DATA** in the selector. Hash, recipe, ProductId, panel and cut-point
checks must pass. A clean checkout does not include the local machine data or audit manifest.

For horizontal travel A selects the upper PCB and B the lower PCB. For vertical travel
A selects the left PCB and B the right PCB. Reversing travel does not swap these sides.
A saved choice reuses the selected side for
the same recipe/program/cut-point context. Recorded router tangents are optional comparison
overlays; cyan highlights the detected contour and blue shows the fitted straight reference.
The blue visual estimate is separate from the measurement zero and does not set mm results.

`fiducial_projection.py` and `measurement_trial.py` are experimental utilities.
The A/B dialog uses Sobel gradients on original pixels and material connectivity, with
the manifest's X/Y scale. The longitudinal measurement interval is the projection of
recorded center travel plus the bit radius at each end; points displaced inward/outward
are not removed just because they lie outside the nominal cutter width. Normal PCB zero
is robustly fitted from observed samples outside that interval, within one diameter
(at least 32 pixels), with at least 12 samples on each side. This remains an estimate;
normal-edge residual and support are recorded. Vertical processing swaps axes and scales,
then restores original pixel coordinates. The blue guide never gates or defines this zero.
If normal PCB support is missing, EDGE_ONLY saves the readable contour without mm values.
Use NOT SURE when the edge cannot be identified. PARTIAL confirmations cover
only highlighted accepted samples and never fill missing columns. Read coverage is not
accuracy. Confirmed contours, normal PCB samples, cut geometry, baseline,
measurements and preview settings are stored with image/context hashes and algorithm version.
Changing the image, sources, result or preview settings requires a new confirmation. These
annotations do not train the GOOD/NG classifier or an edge model, and do not decide GOOD/NG.

Physical camera calibration, actual encoder position at capture and general PCB-edge
discrimination remain unfinished. Texture or copper can still be confused with the PCB edge.
Reference provenance retains `production_reference_verified=false`.

## Validation

The 2026-10-03 resilience revision adds interrupted/late results, malformed configuration,
changing source files, duplicate identities, Unicode paths and a 100-board synthetic soak.
All **277 tests** passed, along with repository-wide Ruff lint and formatting checks.
The soak runs real Sobel measurements and SQLite recording with a classifier stub,
including 90 GOOD and 10 SPEC NG results, without duplicate attempts.
An intake-only benchmark with 2,001 synthetic Result files reduced median polling time
from 803 ms to 153 ms; this is not real-machine throughput or neural inference performance.
Runtime configuration, trained models, production SQLite files and evidence images
remain excluded from Git.

```powershell
.\scripts\test.bat
.\venv\Scripts\ruff.exe check .
.\venv\Scripts\ruff.exe format --check .
```

The 2026-09-30 audit passed **177 tests**, Ruff lint, and Ruff formatting checks.
The subsequent A/B measurement integration passed 105 relevant tests, including known
inner/outer offsets, missing/partial edges, stale references and per-panel offset changes.
Those results refer to the earlier machine-tangent measurement. The earlier fixed 32-image
baseline trial had B: 15 complete / 7 partial / 10 rejected and A: 1 complete / 4 partial /
27 rejected cases. Baseline failures with readable contours can now appear as EDGE_ONLY.
The previous UI cleanup passed 100 relevant tests. The latest cut-path/normal-PCB-zero
revision passed 62 edge, UI and machine-reference tests, including reversed horizontal/
vertical travel, unequal X/Y scales, exclusion of defects outside travel, and blue-guide
independence. Real 32-image A/B checks returned 25 complete estimates, 37 partial results,
one contour-only result and one unreadable edge. Vertical behavior was checked using
synthetic data; actual vertical machine captures are not present in this dataset.
Tests use standard unittest execution with real PyTorch imports for library checks.
Live production fixtures use a classifier stub with actual Sobel measurements and Qt
workers to check new-board polling, model-to-SPEC decisions and history restoration.
They also reject changing capture data and prevent PASS when result recording fails.
The earlier host Application Control import failure did not recur. These checks do not
execute model training. Click selection, blue overlays,
save confirmation and EDGE_ONLY persistence are covered; real CUT 13 previews were checked
at 960×640, 1250×820 and 1920×1040.
Layout checks cover 1920×1080, 1920×1040, 1536×864 and smaller-window behavior.
Qt tests use offscreen rendering; they do not certify physical measurement accuracy or model
performance on unseen production boards.

The earlier local dataset audit found 32 images across two panels of 16 cuts and rejected
an old checkpoint without identity. The 2026-10-03 local checkpoint check passed identity
and report quality gates, with 80% accuracy on five validation images. This small validation
set does not establish performance on unseen production boards. Stored training flags alone
do not establish a valid trained model.
All 64 A/B reference checks passed, without changing the unverified calibration status.
These local data and model files are not included in this repository.

## Repository map

- `RouterVisionStudio/production_app.py`: desktop application and workflow.
- `router_vision/workers.py`: intake, inspection, trial and training workers.
- `router_vision/capture_index.py`, `capture_records.py`: indexed capture identities and geometry validation.
- `router_vision/live_source.py`: stable-file intake and recovery checks.
- `router_vision/production_measurement.py`, `spec.py`: classifier/Sobel/SPEC decision stages.
- `router_vision/production_store.py`, `production_evidence.py`: claims, durable history and evidence.
- `router_vision/images.py`: common image loading, including Windows Unicode paths.
- `RouterVisionStudio/router_vision/`: source import, preprocessing, model, reference and UI modules.
- `RouterVisionStudio/tests/`: automated tests using temporary/synthetic data.
- `RouterVisionStudio/config.example.json`: configuration fields and example paths.
- `src/aurotek_edge_detection/`: separate experimental command-line intrusion analysis.

Machine exports, images, recipes, checkpoints, local labels and workflow JSON remain local.
This README replaces the older separate project/operations/measurement documents.
The obsolete `app.py` dashboard and its exclusive baseline/green-mask modules were removed.
The documented offline CLI remains separate from the AVTR production gate. Importing the
package no longer initializes PyTorch or the UI until those components are requested.

## Sep.Net and SepData inputs

The 2026-10-03 check of the supplied AUO6000 export confirmed folder discovery and
Sobel decoding for all 32 images. None matched its Result records: images were captured
on 2026-09-03, while Result filenames ended on 2026-05-16. Its Result archive contained
nine ProductIds and no supported capture JSON was found in SepData. This export needs
matching Result records, an unambiguous product and per-cut capture data before use in
the complete training/AUTO workflow. Its Eqp.cfg pixel scale also differs from the local
app configuration; this check did not verify physical calibration or change either value.

| Location | Required by AVTR |
| --- | --- |
| `SepData/Picture` | Original camera images. |
| `SepData/Result` | Matching panel CSV with SN, recipe and offsets; timestamps must correspond to the images. |
| `SepData/Recipe` | Captured `*.rcp` version, bound by content hash. |
| `SepData/Config/Eqp.cfg` | Source setup: camera pixel scales and picture-save flags. |
| `SepData/Database/ProcessReport.db` | Current historical reference and cross-checks; not queried by fresh capture records. |
| `SepData/Log` | Logs pinned by the current historical manifest; acquisition/alignment audits. |
| `SepData/Temp` | Historical Eqp snapshots pinned by the current manifest. |
| `Sep.Net/MC88X_Log` | Optional historical controller-motion audit. |

The supplied manifest currently pins `Sep_Debug_20260903.log` and
`Temp/20260903/TempEqp20260903T110944.0391436.cfg` as well as the database and local
recipe/Result files. Removing them invalidates that reference. New-board inspection
also requires immutable capture JSON with the geometry described above; current Eqp.cfg
or changing whole logs/databases do not provide a per-image camera position by themselves.

AVTR does not import the Sep.Net executable/DLL/language resources or SepData's EcoSmart,
LayoutScan, Sep_CMD and WorkSataeFolder data. Other database/config/license files belong
to the machine. Absence of an AVTR dependency is not permission to delete machine files.
Keep historical originals separate from the active daily export so an unlimited archive
does not have to be listed on each poll. Config, models, SQLite and evidence belong outside
machine-owned folders; the write guard protects the complete selected SepData export.
