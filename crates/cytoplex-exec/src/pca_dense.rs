//! The small dense steps of the streamed PCA (task 6.5), with faer on one thread per
//! product.
//!
//! Does: hold row-major `f64` matrices ([`Dense`]: features x columns, as the passes fold
//! them); grow the PCA's Krylov basis by one block ([`Krylov::grow`]: project the block's
//! product off the basis twice, orthonormalise it by a QR and a thin SVD and drop the directions
//! it no longer adds), with the covariance on the basis (`T = Q^T C Q`) grown beside it,
//! so the products themselves are not kept; compress it to its leading Ritz vectors
//! ([`Krylov::restart`], a thick restart: issue #29); find the leading eigenpairs of `T`
//! ([`Krylov::ritz`], Rayleigh-Ritz) and how far they are from eigenpairs of `C`
//! ([`Ritz::residual`], issue #1: from the last block alone, no pass over the data); and
//! turn them into loadings ([`Krylov::loadings`]), completed by orthonormal directions of
//! zero variance when the data has fewer than `n_components` directions, with
//! scikit-learn's sign rule (`svd_flip(u_based_decision=False)`: the largest absolute
//! loading of each component is positive). faer runs without its `rayon` feature, so
//! every faer call is sequential; the products with the basis and the QR are cut into a fixed
//! number of parts run in parallel on the current pool ([`PRODUCT_PARTS`], task 5.15), a cut that
//! does not depend on the threads, so every step gives the same bits on any thread count
//! (R11).
//! Does not: read the data or decide when to stop (see `pca.rs`).

use cytoplex_error::CytoplexError;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};
use rayon::prelude::*;

/// Parts a product with the basis or a QR is cut into: fixed, so the bits do not depend on the
/// thread count. Few, because every thread whose gemm runs keeps its own packing buffers
/// (32-wide groups on 10 threads cost ~20 MB more at the peak); four cost no more than two
/// and took 10% off a small PCA (issue #29).
const PRODUCT_PARTS: usize = 4;

/// The threads the dense steps run on, one per part, for a run of more `threads`; `None`
/// otherwise, for the run's own pool. A thread keeps gemm's packing buffers once it ran a
/// part, and in a wide pool every thread runs one in time: 10 MB more at the peak of
/// a small PCA on 10 threads (issue #29).
///
/// # Errors
/// `CP-E502` if a thread cannot be started.
pub(crate) fn dense_pool(threads: usize) -> Result<Option<rayon::ThreadPool>, CytoplexError> {
    if threads <= PRODUCT_PARTS {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(PRODUCT_PARTS)
        .thread_name(|index| format!("cytoplex-pca-{index}"))
        .build()
        .map(Some)
        .map_err(|error| CytoplexError::ThreadStart {
            threads: PRODUCT_PARTS as u64,
            problem: error.to_string(),
        })
}

/// A singular value of a new block at most this times the block's norm is a direction
/// the basis already holds (rounding), and is dropped.
const DROP_TOLERANCE: f64 = 1e-10;

/// A component's residual is taken relative to its eigenvalue, or to this times the
/// largest one if that is more: below it an eigenvalue is close to the rounding of the
/// `f64` products (about 1e-15 of the largest), and no number of products settles it.
const SMALLEST_EIGENVALUE: f64 = 1e-10;

/// A row-major `rows x columns` matrix of `f64`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dense {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) values: Vec<f64>,
}

impl Dense {
    /// A `rows x columns` matrix of zeros.
    pub(crate) fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            values: vec![0.0; rows * columns],
        }
    }

    /// Row `row`.
    pub(crate) fn row(&self, row: usize) -> &[f64] {
        &self.values[row * self.columns..(row + 1) * self.columns]
    }

    /// Row `row`, to change.
    pub(crate) fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.values[row * self.columns..(row + 1) * self.columns]
    }

    /// `self` beside `right` (the same rows): `[self | right]`.
    pub(crate) fn beside(&self, right: &Self) -> Self {
        debug_assert_eq!(self.rows, right.rows);
        let columns = self.columns + right.columns;
        let mut values = Vec::with_capacity(self.rows * columns);
        for row in 0..self.rows {
            values.extend_from_slice(self.row(row));
            values.extend_from_slice(right.row(row));
        }
        Self {
            rows: self.rows,
            columns,
            values,
        }
    }

    fn view(&self) -> MatRef<'_, f64> {
        MatRef::from_row_major_slice(&self.values, self.rows, self.columns)
    }

    fn from_faer(matrix: faer::MatRef<'_, f64>) -> Self {
        let mut values = Vec::with_capacity(matrix.nrows() * matrix.ncols());
        for row in 0..matrix.nrows() {
            for column in 0..matrix.ncols() {
                values.push(matrix[(row, column)]);
            }
        }
        Self {
            rows: matrix.nrows(),
            columns: matrix.ncols(),
            values,
        }
    }
}

/// The PCA's Krylov basis `Q` (orthonormal columns, features x columns, block by block) and
/// the centred covariance `C` on it.
#[derive(Debug, Clone)]
pub(crate) struct Krylov {
    /// The basis's blocks `Q_0, Q_1, ...`, in order.
    blocks: Vec<Dense>,
    /// `T = Q^T C Q`.
    projected: Mat<f64>,
}

/// What [`Krylov::grow`] found beyond the basis.
#[derive(Debug)]
pub(crate) struct Growth {
    /// The orthonormal directions the product adds to the basis: the next block. No
    /// columns when the basis already spans the product (it then holds every direction
    /// of the data).
    pub(crate) next: Dense,
    /// `R`, with `C Q_j = Q T_j + (next) R` for the last block `Q_j`.
    coupling: Mat<f64>,
}

/// The leading eigenpairs of `T` (the Ritz pairs of `C` on the basis).
#[derive(Debug)]
pub(crate) struct Ritz {
    /// The eigenvalues, largest first.
    values: Vec<f64>,
    /// Their eigenvectors, on the basis's columns.
    vectors: Mat<f64>,
}

impl Krylov {
    /// An empty basis.
    pub(crate) fn new() -> Self {
        Self {
            blocks: Vec::new(),
            projected: Mat::zeros(0, 0),
        }
    }

    /// The columns of the basis.
    pub(crate) fn columns(&self) -> usize {
        self.projected.nrows()
    }

    /// Add `block` (orthonormal, orthogonal to the basis: the sketch's, or the last
    /// [`Growth::next`]) to the basis, with `product`, `C` times it: `product` with the
    /// basis projected off twice (classical Gram-Schmidt run twice is as stable as
    /// modified), then orthonormalised ([`orthonormal`]), is the next block.
    ///
    /// # Errors
    /// `CP-E215` if the SVD does not converge (a non-finite product).
    pub(crate) fn grow(
        &mut self,
        block: Dense,
        mut product: Dense,
    ) -> Result<Growth, CytoplexError> {
        let scale = product.view().norm_l2();
        self.blocks.push(block);
        let coefficients = self.coefficients(&product);
        self.grow_projected(&coefficients);
        self.subtract(&mut product, &coefficients);
        let coefficients = self.coefficients(&product);
        self.subtract(&mut product, &coefficients);
        let (next, coupling) = orthonormal(&product, scale)?;
        Ok(Growth { next, coupling })
    }

    /// The `n_components` leading eigenpairs of `T` (all of them if it has fewer).
    ///
    /// # Errors
    /// `CP-E215` if the eigendecomposition does not converge (a non-finite matrix).
    pub(crate) fn ritz(&self, n_components: usize) -> Result<Ritz, CytoplexError> {
        let n = self.columns();
        let taken = n_components.min(n);
        if taken == 0 {
            return Ok(Ritz {
                values: Vec::new(),
                vectors: Mat::zeros(n, 0),
            });
        }
        let eigen = self
            .projected
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| not_converged("the Rayleigh-Ritz eigendecomposition"))?;
        // faer sorts eigenvalues increasing: the largest are last.
        let values = eigen.S().column_vector();
        let vectors = eigen.U();
        Ok(Ritz {
            values: (0..taken).map(|index| values[n - 1 - index]).collect(),
            vectors: Mat::from_fn(n, taken, |row, column| vectors[(row, n - 1 - column)]),
        })
    }

    /// Replace the basis by the Ritz vectors of `ritz` (fewer than its columns): the span
    /// stays a Krylov space of `C` with the same next block (a thick restart, Wu and
    /// Simon 2000; Stewart's Krylov-Schur), so the passes go on as before on a basis
    /// whose dense steps stay small.
    pub(crate) fn restart(&mut self, ritz: &Ritz) {
        let rows = self.blocks.first().map_or(0, |block| block.rows);
        let kept = ritz.values.len();
        let mut vectors = Dense::zeros(rows, kept);
        self.add_combination(&mut vectors, ritz.vectors.as_ref(), 1.0);
        self.blocks = vec![vectors];
        self.projected = Mat::from_fn(kept, kept, |row, column| {
            if row == column { ritz.values[row] } else { 0.0 }
        });
    }

    /// The eigenvalues of `ritz`, largest first (negative rounding clamped to 0), and
    /// the loadings (`rows x n_components`, orthonormal columns), each flipped so its
    /// largest absolute value is positive. Directions beyond the basis complete the
    /// loadings with eigenvalue 0 (the basis spans every direction of non-zero variance
    /// when it is narrower than `n_components`). `rows` is the features.
    pub(crate) fn loadings(
        &self,
        ritz: &Ritz,
        rows: usize,
        n_components: usize,
    ) -> (Vec<f64>, Dense) {
        let mut loadings = Dense::zeros(rows, ritz.values.len());
        self.add_combination(&mut loadings, ritz.vectors.as_ref(), 1.0);
        let mut eigenvalues: Vec<f64> = ritz.values.iter().map(|value| value.max(0.0)).collect();
        let missing = n_components - eigenvalues.len();
        if missing > 0 {
            loadings = loadings.beside(&complement(&loadings, missing));
            eigenvalues.resize(n_components, 0.0);
        }
        flip_signs(&mut loadings);
        (eigenvalues, loadings)
    }

    /// `Q^T x` (basis columns x `x`'s columns), the rows in [`PRODUCT_PARTS`] parts run in
    /// parallel on the current pool and added in order. Cut by rows, not by blocks: after a
    /// restart one block holds most of the columns (issue #29).
    fn coefficients(&self, x: &Dense) -> Mat<f64> {
        let columns = self.blocks.iter().map(|block| block.columns).sum();
        let mut coefficients = Mat::zeros(columns, x.columns);
        if x.columns == 0 || x.rows == 0 {
            return coefficients;
        }
        let size = x.rows.div_ceil(PRODUCT_PARTS);
        let parts: Vec<Mat<f64>> = x
            .values
            .par_chunks(size * x.columns)
            .enumerate()
            .map(|(part, values)| {
                let rows = values.len() / x.columns;
                let right = MatRef::from_row_major_slice(values, rows, x.columns);
                let mut product = Mat::zeros(columns, x.columns);
                let mut start = 0;
                for block in &self.blocks {
                    matmul(
                        product.as_mut().subrows_mut(start, block.columns),
                        Accum::Replace,
                        block.view().subrows(part * size, rows).transpose(),
                        right,
                        1.0,
                        Par::Seq,
                    );
                    start += block.columns;
                }
                product
            })
            .collect();
        for part in &parts {
            coefficients += part;
        }
        coefficients
    }

    /// `x -= Q coefficients`.
    fn subtract(&self, x: &mut Dense, coefficients: &Mat<f64>) {
        self.add_combination(x, coefficients.as_ref(), -1.0);
    }

    /// `x += factor Q coefficients`, the rows in [`PRODUCT_PARTS`] parts run in parallel
    /// on the current pool.
    fn add_combination(&self, x: &mut Dense, coefficients: MatRef<'_, f64>, factor: f64) {
        let columns = x.columns;
        if columns == 0 || x.rows == 0 {
            return;
        }
        let size = x.rows.div_ceil(PRODUCT_PARTS);
        x.values
            .par_chunks_mut(size * columns)
            .enumerate()
            .for_each(|(part, values)| {
                let rows = values.len() / columns;
                let mut target = MatMut::from_row_major_slice_mut(values, rows, columns);
                let mut start = 0;
                for block in &self.blocks {
                    matmul(
                        target.as_mut(),
                        Accum::Add,
                        block.view().subrows(part * size, rows),
                        coefficients.subrows(start, block.columns),
                        factor,
                        Par::Seq,
                    );
                    start += block.columns;
                }
            });
    }

    /// `T` with the last block's columns: `coefficients` is `Q^T C Q_j`.
    fn grow_projected(&mut self, coefficients: &Mat<f64>) {
        let (n, old) = (coefficients.nrows(), self.columns());
        let before = std::mem::replace(&mut self.projected, Mat::zeros(0, 0));
        self.projected = Mat::from_fn(n, n, |row, column| match (row < old, column < old) {
            (true, true) => before[(row, column)],
            (true, false) => coefficients[(row, column - old)],
            (false, true) => coefficients[(column, row - old)],
            (false, false) => {
                0.5 * (coefficients[(row, column - old)] + coefficients[(column, row - old)])
            }
        });
    }
}

impl Ritz {
    /// The first `count` pairs (all of them if there are fewer).
    pub(crate) fn leading(&self, count: usize) -> Self {
        let count = count.min(self.values.len());
        Self {
            values: self.values[..count].to_vec(),
            vectors: self.vectors.subcols(0, count).to_owned(),
        }
    }

    /// The largest residual `|C v - theta v| / theta` over the eigenpairs `(theta, v)`
    /// (with an eigenvalue below [`SMALLEST_EIGENVALUE`] of the largest taken as that):
    /// 0 for exact ones. `C Q = Q T + (next) R` on the last block only, so a pair's
    /// residual is `R` times the last block's part of its vector.
    pub(crate) fn residual(&self, growth: &Growth) -> f64 {
        let Some(&largest) = self.values.first() else {
            return 0.0;
        };
        let last = growth.coupling.ncols();
        let vectors = self.vectors.as_ref();
        let residuals = &growth.coupling * vectors.subrows(vectors.nrows() - last, last);
        let mut worst = 0.0_f64;
        for (column, value) in self.values.iter().enumerate() {
            let scale = value.max(SMALLEST_EIGENVALUE * largest);
            let norm = residuals.col(column).norm_l2();
            if norm > 0.0 {
                worst = worst.max(norm / scale);
            }
        }
        worst
    }
}

/// The left singular vectors of `rest` whose singular value is above [`DROP_TOLERANCE`]
/// times `scale` (the norm of the matrix `rest` is left of), and `R` with
/// `rest = vectors x R` up to the dropped directions.
///
/// A matrix tall enough is cut into [`PRODUCT_PARTS`] parts of rows, a QR of each run in
/// parallel on the current pool, and the SVD is that of their `R`s stacked (a tall-skinny
/// QR): as accurate as the SVD of the whole, in 60% of its time (issue #29).
///
/// # Errors
/// `CP-E215` if the SVD does not converge (a non-finite matrix).
pub(crate) fn orthonormal(rest: &Dense, scale: f64) -> Result<(Dense, Mat<f64>), CytoplexError> {
    let columns = rest.columns;
    if scale == 0.0 || columns == 0 {
        return Ok((Dense::zeros(rest.rows, 0), Mat::zeros(0, columns)));
    }
    if rest.rows < PRODUCT_PARTS * columns {
        let (left, coupling) = leading_svd(rest.view(), scale)?;
        return Ok((Dense::from_faer(left.as_ref()), coupling));
    }
    let size = rest.rows.div_ceil(PRODUCT_PARTS);
    let parts: Vec<(Mat<f64>, Mat<f64>)> = rest
        .values
        .par_chunks(size * columns)
        .map(|values| {
            let rows = values.len() / columns;
            let qr = MatRef::from_row_major_slice(values, rows, columns).qr();
            (qr.compute_thin_Q(), qr.thin_R().to_owned())
        })
        .collect();
    // The last part may have fewer rows than columns, so a shorter `R`.
    let stacked_rows = parts.iter().map(|(_, r)| r.nrows()).sum();
    let mut stacked = Mat::zeros(stacked_rows, columns);
    let mut starts = Vec::with_capacity(parts.len());
    let mut start = 0;
    for (_, r) in &parts {
        for column in 0..columns {
            for row in 0..r.nrows().min(column + 1) {
                stacked[(start + row, column)] = r[(row, column)];
            }
        }
        starts.push(start);
        start += r.nrows();
    }
    let (left, coupling) = leading_svd(stacked.as_ref(), scale)?;
    let keep = left.ncols();
    let mut vectors = Dense::zeros(rest.rows, keep);
    if keep > 0 {
        vectors
            .values
            .par_chunks_mut(size * keep)
            .zip(&parts)
            .zip(&starts)
            .for_each(|((values, (q, _)), &start)| {
                let rows = values.len() / keep;
                matmul(
                    MatMut::from_row_major_slice_mut(values, rows, keep),
                    Accum::Replace,
                    q.as_ref(),
                    left.as_ref().subrows(start, q.ncols()),
                    1.0,
                    Par::Seq,
                );
            });
    }
    Ok((vectors, coupling))
}

/// The left singular vectors of `matrix` whose singular value is above [`DROP_TOLERANCE`]
/// times `scale`, and those values times their right singular vectors.
fn leading_svd(matrix: MatRef<'_, f64>, scale: f64) -> Result<(Mat<f64>, Mat<f64>), CytoplexError> {
    let svd = matrix
        .thin_svd()
        .map_err(|_| not_converged("orthonormalising a Krylov block"))?;
    let singular = svd.S().column_vector();
    let keep = (0..singular.nrows())
        .take_while(|&index| singular[index] > DROP_TOLERANCE * scale)
        .count();
    let right = svd.V();
    let coupling = Mat::from_fn(keep, matrix.ncols(), |row, column| {
        singular[row] * right[(column, row)]
    });
    Ok((svd.U().subcols(0, keep).to_owned(), coupling))
}

/// The Frobenius norm of `matrix`.
pub(crate) fn norm(matrix: &Dense) -> f64 {
    matrix.view().norm_l2()
}

/// `count` orthonormal columns orthogonal to `columns` (orthonormal): each time the
/// unit vector of the feature least covered so far (the first such feature on ties), with
/// the columns projected off twice.
fn complement(columns: &Dense, count: usize) -> Dense {
    let mut all = columns.clone();
    let mut added = Dense::zeros(columns.rows, 0);
    for _ in 0..count {
        let covered = |row: usize| all.row(row).iter().map(|value| value * value).sum::<f64>();
        let feature = (0..all.rows)
            .min_by(|&left, &right| covered(left).total_cmp(&covered(right)))
            .unwrap_or(0);
        let mut vector = vec![0.0; all.rows];
        vector[feature] = 1.0;
        for _ in 0..2 {
            let coefficients: Vec<f64> = (0..all.columns)
                .map(|column| {
                    (0..all.rows)
                        .map(|row| all.values[row * all.columns + column] * vector[row])
                        .sum()
                })
                .collect();
            for (row, value) in vector.iter_mut().enumerate() {
                *value -= all
                    .row(row)
                    .iter()
                    .zip(&coefficients)
                    .map(|(left, right)| left * right)
                    .sum::<f64>();
            }
        }
        let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        let column = Dense {
            rows: all.rows,
            columns: 1,
            values: vector.iter().map(|value| value / norm).collect(),
        };
        all = all.beside(&column);
        added = added.beside(&column);
    }
    added
}

/// scikit-learn's `svd_flip(u_based_decision=False)` on the loadings: each column's
/// largest absolute value (the first on ties) made positive.
fn flip_signs(loadings: &mut Dense) {
    for column in 0..loadings.columns {
        let mut largest = 0.0_f64;
        let mut sign = 1.0;
        for row in 0..loadings.rows {
            let value = loadings.values[row * loadings.columns + column];
            if value.abs() > largest {
                largest = value.abs();
                sign = value.signum();
            }
        }
        if sign < 0.0 {
            for row in 0..loadings.rows {
                loadings.values[row * loadings.columns + column] *= -1.0;
            }
        }
    }
}

fn not_converged(step: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "pca".to_owned(),
        parameter: "layer".to_owned(),
        value: "the PCA's input".to_owned(),
        problem: format!("{step} did not converge"),
        accepted: "a layer of finite values".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(rows: usize, columns: usize, values: &[f64]) -> Dense {
        Dense {
            rows,
            columns,
            values: values.to_vec(),
        }
    }

    fn gram(matrix: &Dense) -> Vec<f64> {
        let mut out = vec![0.0; matrix.columns * matrix.columns];
        for left in 0..matrix.columns {
            for right in 0..matrix.columns {
                out[left * matrix.columns + right] = (0..matrix.rows)
                    .map(|row| matrix.row(row)[left] * matrix.row(row)[right])
                    .sum();
            }
        }
        out
    }

    fn assert_orthonormal(matrix: &Dense) {
        let gram = gram(matrix);
        for left in 0..matrix.columns {
            for right in 0..matrix.columns {
                let expected = if left == right { 1.0 } else { 0.0 };
                assert!((gram[left * matrix.columns + right] - expected).abs() < 1e-12);
            }
        }
    }

    /// `matrix x block` for a symmetric `n x n` matrix.
    fn times(matrix: &[f64], block: &Dense) -> Dense {
        let n = block.rows;
        let mut out = Dense::zeros(n, block.columns);
        for row in 0..n {
            for column in 0..block.columns {
                out.row_mut(row)[column] = (0..n)
                    .map(|inner| matrix[row * n + inner] * block.row(inner)[column])
                    .sum();
            }
        }
        out
    }

    /// Tall matrices, cut into parts for the QR, with a part shorter than wide, a repeated
    /// column and a tiny one: `vectors x R` is the matrix, and only its rank is kept.
    #[test]
    fn a_tall_block_is_orthonormalised_in_parts() {
        for (rows, columns) in [(13, 3), (16, 4), (100, 7), (2001, 20)] {
            let mut matrix = Dense {
                rows,
                columns,
                values: (0..rows * columns)
                    .map(|index| ((index * index + 7 * index) % 1009) as f64 - 500.0)
                    .collect(),
            };
            for row in 0..rows {
                let values = matrix.row_mut(row);
                values[1] = values[0];
                values[2] *= 1e-6;
            }
            let (vectors, coupling) = orthonormal(&matrix, norm(&matrix)).unwrap();
            assert_eq!(vectors.columns, columns - 1, "{rows} x {columns}");
            assert_orthonormal(&vectors);
            for row in 0..rows {
                for column in 0..columns {
                    let value: f64 = (0..vectors.columns)
                        .map(|inner| vectors.row(row)[inner] * coupling[(inner, column)])
                        .sum();
                    assert!((value - matrix.row(row)[column]).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn a_product_the_basis_spans_adds_nothing() {
        // C = diag(2, 1, 0): the first block is the first feature, then the second.
        let covariance = [2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let mut krylov = Krylov::new();
        let first = dense(3, 1, &[0.6, 0.8, 0.0]);
        let growth = krylov
            .grow(first.clone(), times(&covariance, &first))
            .unwrap();
        // The second direction of the first two features is new.
        assert_eq!(growth.next.columns, 1);
        assert!((growth.next.row(0)[0].abs() - 0.8).abs() < 1e-12);
        let next = growth.next;
        let growth = krylov
            .grow(next.clone(), times(&covariance, &next))
            .unwrap();
        assert_eq!(growth.next.columns, 0);
        assert_eq!(krylov.columns(), 2);
        assert_eq!(orthonormal(&Dense::zeros(3, 2), 0.0).unwrap().0.columns, 0);
        // The basis holds every direction of the data: exact pairs.
        let ritz = krylov.ritz(2).unwrap();
        assert!(ritz.residual(&growth) < 1e-12);
        let (values, loadings) = krylov.loadings(&ritz, 3, 2);
        assert!((values[0] - 2.0).abs() < 1e-12 && (values[1] - 1.0).abs() < 1e-12);
        assert!((loadings.row(0)[0] - 1.0).abs() < 1e-12);
        assert!((loadings.row(1)[1] - 1.0).abs() < 1e-12);
    }

    /// The residual read off the last block is `|C v - theta v| / theta`, computed in
    /// full here, at every size of the basis, and 0 once the basis is complete.
    #[test]
    fn the_residual_is_the_distance_from_an_eigenpair() {
        let n = 40;
        // Symmetric, positive: a diagonal 1..=40 plus a smooth rank-1 part.
        let covariance: Vec<f64> = (0..n * n)
            .map(|index| {
                let (row, column) = (index / n, index % n);
                let diagonal = if row == column { (row + 1) as f64 } else { 0.0 };
                diagonal + 1.0 / ((row + 1) * (column + 1)) as f64
            })
            .collect();
        let sketch = Dense {
            rows: n,
            columns: 3,
            values: (0..n * 3)
                .map(|index| ((index * index + 7 * index) % 11) as f64 - 5.0)
                .collect(),
        };
        let mut krylov = Krylov::new();
        let mut block = orthonormal(&sketch, norm(&sketch)).unwrap().0;
        let mut residuals = Vec::new();
        while block.columns > 0 {
            let growth = krylov
                .grow(block.clone(), times(&covariance, &block))
                .unwrap();
            let ritz = krylov.ritz(2).unwrap();
            let measured = ritz.residual(&growth);
            let (values, loadings) = krylov.loadings(&ritz, n, 2);
            let product = times(&covariance, &loadings);
            let expected = (0..2)
                .map(|column| {
                    let square: f64 = (0..n)
                        .map(|row| {
                            product.row(row)[column] - values[column] * loadings.row(row)[column]
                        })
                        .map(|value| value * value)
                        .sum();
                    square.sqrt() / values[column]
                })
                .fold(0.0, f64::max);
            assert!((measured - expected).abs() < 1e-10, "{measured} {expected}");
            residuals.push(measured);
            block = growth.next;
        }
        assert!(residuals[0] > 1e-2, "{residuals:?}");
        // The last block completes the space: exact.
        assert_eq!(krylov.columns(), n);
        assert!(*residuals.last().unwrap() < 1e-12, "{residuals:?}");
    }

    /// A restarted basis is still a Krylov space: its residuals are the distances from an
    /// eigenpair, and the pairs settle on those of the whole covariance.
    #[test]
    fn a_restarted_basis_settles_on_the_same_pairs() {
        let n = 60;
        let covariance: Vec<f64> = (0..n * n)
            .map(|index| {
                let (row, column) = (index / n, index % n);
                let diagonal = if row == column { (row + 1) as f64 } else { 0.0 };
                diagonal + 1.0 / ((row + 1) * (column + 1)) as f64
            })
            .collect();
        let sketch = Dense {
            rows: n,
            columns: 4,
            values: (0..n * 4)
                .map(|index| ((index * index + 7 * index) % 13) as f64 - 6.0)
                .collect(),
        };
        let mut krylov = Krylov::new();
        let mut block = orthonormal(&sketch, norm(&sketch)).unwrap().0;
        let mut settled = None;
        for _ in 0..60 {
            let growth = krylov
                .grow(block.clone(), times(&covariance, &block))
                .unwrap();
            let pairs = krylov.ritz(12).unwrap();
            let ritz = pairs.leading(2);
            let residual = ritz.residual(&growth);
            let (values, loadings) = krylov.loadings(&ritz, n, 2);
            assert_orthonormal(&loadings);
            let product = times(&covariance, &loadings);
            let expected = (0..2)
                .map(|column| {
                    let square: f64 = (0..n)
                        .map(|row| {
                            product.row(row)[column] - values[column] * loadings.row(row)[column]
                        })
                        .map(|value| value * value)
                        .sum();
                    square.sqrt() / values[column]
                })
                .fold(0.0, f64::max);
            assert!((residual - expected).abs() < 1e-10, "{residual} {expected}");
            if residual < 1e-8 {
                settled = Some(values);
                break;
            }
            if krylov.columns() > 12 {
                krylov.restart(&pairs);
                assert_eq!(krylov.columns(), 12);
            }
            block = growth.next;
        }
        let exact = Mat::from_fn(n, n, |row, column| covariance[row * n + column])
            .self_adjoint_eigenvalues(Side::Lower)
            .unwrap();
        let settled = settled.expect("the restarted basis settles");
        assert!((settled[0] - exact[n - 1]).abs() < 1e-10, "{settled:?}");
        assert!((settled[1] - exact[n - 2]).abs() < 1e-10, "{settled:?}");
    }

    #[test]
    fn the_ritz_step_finds_the_eigenpairs_and_flips_signs() {
        // C = diag(1, 3, 2) on the whole space, the basis given with negative signs.
        let covariance = [1.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 2.0];
        let mut krylov = Krylov::new();
        let basis = dense(3, 3, &[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0]);
        krylov
            .grow(basis.clone(), times(&covariance, &basis))
            .unwrap();
        let (values, loadings) = krylov.loadings(&krylov.ritz(2).unwrap(), 3, 2);
        assert!((values[0] - 3.0).abs() < 1e-12 && (values[1] - 2.0).abs() < 1e-12);
        assert!((loadings.row(1)[0] - 1.0).abs() < 1e-12);
        assert!((loadings.row(2)[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn missing_directions_have_zero_variance() {
        let mut krylov = Krylov::new();
        krylov
            .grow(
                dense(3, 1, &[0.0, -1.0, 0.0]),
                dense(3, 1, &[0.0, -5.0, 0.0]),
            )
            .unwrap();
        let (values, loadings) = krylov.loadings(&krylov.ritz(3).unwrap(), 3, 3);
        assert_eq!(values, vec![5.0, 0.0, 0.0]);
        assert_orthonormal(&loadings);
        // Flipped: the largest value of each column is positive.
        assert!((loadings.row(1)[0] - 1.0).abs() < 1e-12);
        // An empty basis (data without variance): every direction completed.
        let empty = Krylov::new();
        let (values, loadings) = empty.loadings(&empty.ritz(2).unwrap(), 3, 2);
        assert_eq!(values, vec![0.0, 0.0]);
        assert_orthonormal(&loadings);
    }
}
