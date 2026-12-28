# MuData files (issue 58)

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
