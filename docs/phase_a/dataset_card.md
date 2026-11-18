# Dataset card: PubTables-1M structure subset (Phase A freeze)

## Source

| Item | Value |
| --- | --- |
| Dataset | PubTables-1M, structure recognition part |
| Version | v1.0 (original release; crops have about 30 px padding) |
| Download | https://huggingface.co/datasets/bsmock/pubtables-1m |
| Paper | Smock, Pesala, Abraham. *PubTables-1M: Towards comprehensive table extraction from unstructured documents.* CVPR 2022 |
| License | As stated on the Hugging Face dataset page (CDLA-Permissive-2.0) |
| Archive checksums | [`archives_sha256.csv`](archives_sha256.csv), SHA256 of every downloaded archive |

The v1.1 validation and test sets (2 px padding) are not used. All three
splits come from v1.0, so training and evaluation crops have the same padding.

## Splits

Only the official document-level splits are used. Each frozen subset is drawn
from its own official split, so no PMC document can appear in two subsets.

| Official split | Tables |
| --- | ---: |
| Train | 758,849 |
| Validation | 94,959 |
| Test | 93,834 |

## Frozen subset

Manifests: `data/pubtables/manifests/`. One table ID per line, sorted.
They were written once on 2026-11-16 and must not be edited.

| Manifest | Tables | Simple | Complex | Sampling |
| --- | ---: | ---: | ---: | --- |
| `structure_train.txt` | 4,000 | 1,867 | 2,133 | random from official train |
| `structure_val.txt` | 500 | 238 | 262 | random from official val |
| `structure_test.txt` | 1,000 | 409 | 591 | random from official test, see note |
| `structure_test_smoke50.txt` | 50 | 22 | 28 | random 50 of the test manifest |

Sampling used PowerShell `Get-Random -SetSeed 20261114`. The committed
manifest files, not the seed, define the subset.

Checks run on 2026-11-16:

- Every manifest ID has its image, XML, and word file. All 5,500 word files load.
- No table ID is shared between train, validation, and test.
- No PMC document in validation or test also appears in train.

### Complex definition

A table is **complex** when its XML has at least one `table spanning cell` or
`table projected row header`. Projected row headers are never also annotated
as spanning cells, but they span the full table width. With this rule, 53% of
the train subset is complex, matching the 52.7% reported in the PubTables-1M
paper.

Flags: `structure_{split}_flags.csv`, with columns `complex`,
`has_spanning_cell`, and `has_projected_row_header`.

**Note on the test sampling.** The test manifest was stratified 500/500 on an
earlier flag that counted only `table spanning cell`. 91 of the 500 tables
drawn as "simple" have only projected row headers, so with the corrected rule
the test set is 409 simple and 591 complex. The IDs were not redrawn, because
no model or result had used them; only the flag files were regenerated
(`scripts/pubtables_flags.py`).

## Annotation convention

Five classes are used as annotated, in crop pixel coordinates:

| YOLO id | Class | Train | Val | Test |
| ---: | --- | ---: | ---: | ---: |
| 0 | `table row` | 54,680 | 6,363 | 13,711 |
| 1 | `table column` | 21,965 | 2,755 | 5,735 |
| 2 | `table spanning cell` | 9,158 | 1,061 | 2,702 |
| 3 | `table column header` | 3,706 | 477 | 935 |
| 4 | `table projected row header` | 3,048 | 339 | 731 |

The whole-table `table` box (one per crop) is not a label. No cTDaR, VOC,
Roboflow, or in-house data is mixed into this set.

Cell text comes from the official `PubTables-1M-Structure_Table_Words` files.
Because v1.0 crops include padding and captions, some words lie outside every
row: in the smoke set, 5,922 of 7,362 words fall inside a cell.

## Local layout (not in Git)

| What | Path under `D:\sambasadashiv\PubTables-1M dataset` |
| --- | --- |
| XML | `PubTables-1M-Structure\{train,val,test}\` |
| Words | `PubTables-1M-Structure\words\` |
| Train and val images | `PubTables-1M-Structure\images\` |
| Train and val labels | `PubTables-1M-Structure\labels\` |
| Test images | `images\PubTables-1M-Structure_Images_Test\` |
| Test labels | `labels\PubTables-1M-Structure_Images_Test\` |

Paths are set in `config.yaml` under `pubtables`; set `PUBTABLES_ROOT` to
move the dataset. Rebuild labels and image lists with
`python scripts/pubtables_to_yolo.py`.
