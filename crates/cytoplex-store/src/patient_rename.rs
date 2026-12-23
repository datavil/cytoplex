//! `std::fs::rename` that waits out another program's short hold on a file (Windows).
//!
//! Does: on Windows, try a rename again for about two seconds while it fails because
//! another process has the file open: virus scanners and indexers open new files for a
//! moment, a program started during the write may inherit it, and a finished result
//! should not be lost to that.
//! Does not: retry any other error, or anything on other systems, where an open file can
//! be renamed.

use std::io;
use std::path::Path;
use std::time::Duration;

/// Waits between tries, doubling from the first: 10 ms to 1.28 s, 2.55 s in all.
const TRIES: u32 = 8;
const FIRST_WAIT: Duration = Duration::from_millis(10);

/// `ERROR_ACCESS_DENIED` and `ERROR_SHARING_VIOLATION`: what Windows answers for a file that
/// is open elsewhere, depending on which of the two names it is.
const HELD: [i32; 2] = [5, 32];

/// Rename `from` to `to`, as `std::fs::rename`.
///
/// # Errors
/// The error of the last try.
pub(crate) fn rename(from: &Path, to: &Path) -> io::Result<()> {
    retry(
        || std::fs::rename(from, to),
        |error| {
            cfg!(windows)
                && error
                    .raw_os_error()
                    .is_some_and(|code| HELD.contains(&code))
        },
        FIRST_WAIT,
    )
}

/// Run `action` until it succeeds, fails with an error that is not `passing`, or has been
/// tried again [`TRIES`] times.
fn retry(
    mut action: impl FnMut() -> io::Result<()>,
    passing: impl Fn(&io::Error) -> bool,
    first_wait: Duration,
) -> io::Result<()> {
    let mut wait = first_wait;
    for _ in 0..TRIES {
        match action() {
            Err(error) if passing(&error) => std::thread::sleep(wait),
            done => return done,
        }
        wait *= 2;
    }
    action()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often `retry` runs an action that fails `failures` times with `code`.
    fn runs(failures: u32, code: i32) -> (u32, io::Result<()>) {
        let mut count = 0;
        let result = retry(
            || {
                count += 1;
                if count <= failures {
                    Err(io::Error::from_raw_os_error(code))
                } else {
                    Ok(())
                }
            },
            |error| error.raw_os_error() == Some(32),
            Duration::ZERO,
        );
        (count, result)
    }

    #[test]
    fn a_passing_error_is_tried_again_and_others_are_not() {
        assert!(matches!(runs(0, 32), (1, Ok(()))));
        assert!(matches!(runs(3, 32), (4, Ok(()))));
        assert!(matches!(runs(TRIES, 32), (9, Ok(()))));
        assert!(matches!(runs(u32::MAX, 32), (9, Err(_))));
        assert!(matches!(runs(1, 2), (1, Err(_))));
    }
}
