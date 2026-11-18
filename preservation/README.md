# Repository preservation record

This record documents the local-machine state imported into the private GitHub
repository before continuing the research on another machine.

## Preserved snapshot

- Source snapshot commit: `a71657022d2a5af2c0b918c66227e59f9f45ec3a`
- Branch: `phase-b-pubtables-structure`
- Canonical private repository: `aditisanjay24/lightweight-tsrModel`
- Tracked files in source snapshot: 2,772
- Approximate tracked working-tree size: 212 MB
- Difference from `main`: 2,729 files, 92,651 insertions, 3 deletions

The snapshot includes the local enhancement code, configuration changes, public
dataset import utilities, and the following dataset samples:

| Path | Tracked files | Approximate size |
| --- | ---: | ---: |
| `data/ctdar/` | 2 | 80 KB |
| `data/pubtables/` | 3 | 56 KB |
| `data/roboflow/` | 2,554 | 199 MB |
| `data/voc/` | 150 | 12 MB |
| `data/preprocessed/` | 1 | 888 KB |

No API key or private-key pattern was found by the preservation scan. The
Gemini files contain placeholder environment-variable examples only.

## Intentionally excluded from Git

The following paths are ignored and were not present in the cloud checkout:

- `models/*.pt`
- `data/raw/`
- `data/table_detection/images/` and `labels/`
- `data/cell_detection/images/`, `labels/`, and `to_label/`
- `data/cell_full/`
- `runs/`
- `outputs/`
- `papers/`
- `.env*`

These assets must be copied separately from the original machine to encrypted
private storage. Do not add proprietary invoices, API keys, or unpublished
paper files to Git.

Recommended private backup layout:

```text
TSR_PRIVATE_BACKUP/
  models/
  data_private/
  training_runs/
  selected_outputs/
  papers/
  split_manifests/
```

## Restore on another machine

```powershell
git clone https://github.com/aditisanjay24/lightweight-tsrModel.git
cd lightweight-tsrModel
git switch phase-b-pubtables-structure
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-cuda.txt
```

After cloning, restore ignored assets from the private backup into their
original paths. Keep the Git repository private.

## Known preservation caveat

`ICDAR2019_cTDaR_dataset_supplement` is recorded as a Git link, but the
repository has no `.gitmodules` entry. Use the source URL/license for that
dataset rather than relying on this link during restoration.
