# MuData files (issues 58, 59)

Checked on files `mudata` 0.3.10 and 0.4.2 wrote; its specification leaves most of this out.

- The root's `encoding-type` is `mudata` from 0.4 and `MuData` before; `encoding-version` is `0.1.0`.
  The 512 bytes before the HDF5 part start with `MuData`.
- `obsmap/<name>` holds positions from 1, and 0 for a cell the modality lacks. `obsm/<name>` and
  `varm/<name>` hold the same as true/false, `n x 1`.
- 0.3 copies `var` columns all modalities have into the global `var` under their plain name;
  `pull_obs()` and `pull_var()` copy others as `rna:x`. A copy has another type than its original: a column
  with cells the modality lacks becomes nullable or float. Compare values, not types.
- `read_h5mu` keeps the modality's column where a copy differs, says nothing, and drops global cells that
  no modality has. So compare an import with the file (`h5py`) where they matter.
- `cellestial` caps `mudata` below 0.4, whose 0.3 versions cannot write with anndata 0.13. The cap is
  lifted by `override-dependencies` in `pyproject.toml`, for the development environment only.
- `InputFile::at_group` reads a group of a file as if it were a file of its own; use it for any other
  container of AnnData.
- A modality whose `X` is `None` has an `X` array of encoding `null`, where `anndata` writes none: ask
  `has_x`, not `exists("X")`.

Writing (issue 59):

- With repeated feature names `read_h5mu` matches by `varmap` and still warns that `var_names` are not
  unique. Nothing written to the file stops that, so the global `var` needs only the names.
- `mudata` replaces `obsm/<name>` with its own true/false array when it reads, without a word.
- To compare with `mudata`'s own output, build a `MuData` of the `to_anndata()` parts and pass `obs=` with
  the order wanted: by itself it orders the cells differently.
- `H5Out::part` writes into `mod/<name>` as if that were a file. Give any new member of an `.h5ad` a path
  through `H5Out`, never through its `file`, or it lands in the root of an `.h5mu`.
- The IDs that link the parts are read back from the file, so they count towards the limit
  (`LINK_ID_BYTES`), not the matrices.
