# Plan of the release assets (release r3)

Nothing is uploaded, tagged or published by this file. It records the layout decided by the author for the two archive records of release `CQ_LO_full_F1F2F3_seeds42_43_44_5subgroups_r3`.

| Item | Code record (S) | Data record (D) |
|---|---|---|
| Title | `TEMPO-MDS: code of the temporal meta-dataset and of the meta-level analysis` | `TEMPO-MDS: meta-dataset of data-intervention effects for early multi-class prediction (release r3) and analysis tables` |
| DOI (version DOI, reserved on a draft record; resolves after publication) | `10.5281/zenodo.25481356` | `10.5281/zenodo.25480978` |
| Files | one: the zip file of the source code of the tag | eight (see below) |
| Licence | Apache-2.0 | `GPL-3.0-only` for the tables |
| Version | `1.0.0-rc.1` | `r3` |
| Creator, copyright | Thu Nguyen (ORCID in `CITATION.cff`); `Copyright 2026 Thu Nguyen` | same |
| Tag | `v1.0.0-rc.1` for the submitted version, `v1.0.0` when the article is accepted | none |

The two records are linked to each other.

## Files of the data record (D)

| File | Content |
|---|---|
| `meta_dataset_r3_CQ.zip` | rows of the task CQ of the two tables (36,720 rows of the seed-level table, 12,240 rows of the seed-aggregated table), column dictionary, release manifest, table of check outcomes, per-column statistics, part manifest, README, checksums |
| `meta_dataset_r3_LO.zip` | the same for the task LO |
| `results_r3.zip` | the `results/` folder read by the tables and figures of the article (content fixed when the final package of the writing side is delivered) |
| `README_DATA.md` | description of the record |
| `DATA-LICENSE.md` | licence of the tables and table of the content of the record |
| `GPL-3.0.txt` | full text of the licence |
| `SHA256SUMS_RECORD.txt` | sha256 of every file of the record |
| `CHANGES_FROM_ACCEPTED.json` | files that differ from the accepted release r3 (the four task tables are derived by filtering rows; sha256 of the source tables) |

Source tables of the two archives (accepted folder `release_r3_final_20261218`): seed-level table 73,440 rows, 561 columns, sha256 `407ec66b0305a7cbbb7126bbf583663e8698db6ae66b6507168f70c64d75f915`; seed-aggregated table 24,480 rows, 1,797 columns, sha256 `49bbaebbc86096d4b7903f9e4899464783d9018836e253a38e0861b00a27760e`. Sizes and hashes of the files of the record are listed in `SHA256SUMS_RECORD.txt` when the files are built.

## Rules

- No file of the two records and of this repository holds data at the level of individual learners.
- The code that produces the tables and figures of the article and the scripts of the writing side are in neither record.
- Every file of the two records is first attached to a draft GitHub Release (target branch `release-prep`, not published), checked there (sha256 of the downloaded files, the checks of the archives), and only a file that passed is uploaded to Zenodo, Sandbox included. The draft Release must not create a tag.
- This work does not merge pull request 1, does not create a tag and does not publish a Release or a Zenodo record.
