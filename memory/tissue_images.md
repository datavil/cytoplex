# Tissue images (issue #97)

**Works:** an image counts as stored only if every chunk is there. Zarr's rule that a missing chunk
is all fill would turn a lost file into black pixels, and a made-up shape of petabytes would be
allocated before anything fails. Look for the chunks and read the size each zstd frame states
(18 bytes) first, then take the memory.

**Works:** image readers give 8-bit pictures as `float32` divided by 255. Stored as `uint8` with
`divisor` 255 they come back bit for bit and take a quarter of the space; check every value, NaN and
`-0.0` included, before choosing it.

**Watch:**
- A store is format 0.4 only if it holds images. Anything that writes images has to go through
  `StoreWriter::add_images`, which picks the version; a store without them keeps the bytes of 0.3.
- `squidpy` users call `concat(..., label="library_id")`. The label column then holds the keys, so the
  libraries have to be named by the keys too, or no cell finds its image.
- An image belongs to no cell, so a plan step never touches it: read it from `plan.images_scan()`, not by
  running the plan. A replayed `collect()` has a scan of a store that does not exist yet.
