//! cytoplex-store tests that start other programs (Python, and this binary itself), in a
//! test binary of their own: cargo runs test binaries one after the other.
//!
//! On Windows a child inherits every open HDF5 file of the process that starts it, and a
//! file another process has open cannot be renamed. Beside the tests in `tests/it`, a
//! Python started here kept their finished `.h5ad` files from getting their name.

/// Fixed seed and case count of the property tests (task 10.1), shared by every crate.
#[path = "../../../../tests/property_cases.rs"]
mod property_cases;

mod import_parity;
mod store_writer_kill;
mod table_round_trip;
