# Label Studio: login and box workflow

Runs locally in Docker, started by `scripts/labelstudio.sh`. The port is published on `127.0.0.1` only, so the
instance is not reachable from other machines.

## Login

| | |
|---|---|
| URL | http://127.0.0.1:8080 |
| Login | `annotator@localhost` |
| Password | `local-annotator` |
| API token | `localannotatortoken00000000000000000000` |

- These are the defaults in `scripts/labelstudio.sh` lines 41-43 (`LS_USER`, `LS_PASSWORD`, `LS_TOKEN`), port on line 38 (`LS_PORT`).
- The account is created on the container's **first** start and then lives in
  `img_processing/label-studio/data/label_studio.sqlite3`. Changing the variables later does not change an
  existing account.
- `scripts/labelstudio.sh status` prints the URL and login again, plus the projects.
- They are throwaway values for a localhost-only instance. Change them before publishing the port anywhere else.

## Commands

```
scripts/labelstudio.sh up                                  start the container
scripts/labelstudio.sh status                              state, URL, login, projects
scripts/labelstudio.sh project TITLE CONFIG.xml TASKS.json SUBDIR
scripts/labelstudio.sh export ID [FORMAT] [OUT]            default format JSON_MIN
scripts/labelstudio.sh logs
scripts/labelstudio.sh down                                stop; annotations stay in data/
```

## Workflow

1. `util/make_label_tasks.py` writes `img_processing/label-studio/leaf_config.xml`, `leaf_tasks.json` and the
   annotation copies under `img_processing/label-studio/files/leaf/<area>/`.
2. `scripts/labelstudio.sh up`, then `project` with those files and `SUBDIR` = `leaf`.
3. Draw boxes in the browser.
4. Export the boxes: `scripts/labelstudio.sh export ID`, or Export in the browser (JSON_MIN). Dated copies are kept in
   `img_processing/label-studio/exports/`; `scripts/sync_helena.sh` pushes that folder to helena as `data/boxes/`.
5. Crops are made on helena: `venv/bin/python util/make_crops.py data/boxes/<export>.json --src data/labeled -n`
   for a dry run, then without `-n`. They land in `data/crops/<area>/`.

State on 2026-12-13: all 826 mixed photos boxed, 2,702 boxes, 2,692 crops written.

## Where things live

| Path | Holds |
|---|---|
| `img_processing/label-studio/data/` | Label Studio's database and exports. Holds the annotations: back it up, never delete. |
| `img_processing/label-studio/files/leaf/` | Images shown for annotation, mounted read-only. Can be rebuilt. |
