//! Sparse graph Laplacian and spectral computations.

use crate::message::SparseEntry;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Errors for Laplacian operations.
#[derive(Error, Debug, Clone, PartialEq)]
pub enum LaplacianError {
    #[error("matrix dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    #[error("empty matrix")]
    EmptyMatrix,
    #[error("no eigenvalue convergence after {iterations} iterations")]
    NoConvergence { iterations: usize },
    #[error("index out of bounds: {index} >= {size}")]
    IndexOutOfBounds { index: usize, size: usize },
    #[error("not a symmetric matrix with finite, sorted entries")]
    NotSymmetric,
    #[error("{size} nodes is more than the limit of {MAX_NODES}")]
    TooLarge { size: usize },
}

/// The largest network the eigenvalue routines accept.
pub const MAX_NODES: usize = 512;

/// Sparse CSR-style Laplacian matrix.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LaplacianMatrix {
    /// Number of rows/columns (square matrix).
    pub n: usize,
    /// Row data: for each row i, a list of (col, value) entries, sorted by col.
    pub rows: Vec<Vec<SparseEntry>>,
}

impl LaplacianMatrix {
    /// Create a zero Laplacian of size `n`.
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            rows: vec![vec![]; n],
        }
    }

    /// Build a Laplacian from an adjacency list.
    /// `adjacency[i]` = list of neighbors of node i (undirected).
    pub fn from_adjacency(adjacency: &[Vec<usize>]) -> Self {
        let n = adjacency.len();
        let mut rows = vec![vec![]; n];
        for i in 0..n {
            let degree = adjacency[i].len() as f64;
            let mut entries: Vec<SparseEntry> = Vec::new();
            for &j in &adjacency[i] {
                entries.push(SparseEntry {
                    col: j,
                    value: -1.0,
                });
            }
            if degree > 0.0 {
                entries.push(SparseEntry {
                    col: i,
                    value: degree,
                });
            }
            entries.sort_by_key(|e| e.col);
            rows[i] = entries;
        }
        Self { n, rows }
    }

    /// Get a dense row.
    pub fn get_row_dense(&self, i: usize) -> Vec<f64> {
        let mut row = vec![0.0; self.n];
        for entry in self.rows.get(i).into_iter().flatten() {
            if entry.col < self.n {
                row[entry.col] = entry.value;
            }
        }
        row
    }

    /// Multiply matrix by a vector: y = L * x.
    pub fn multiply(&self, x: &[f64]) -> Result<Vec<f64>, LaplacianError> {
        if x.len() != self.n {
            return Err(LaplacianError::DimensionMismatch {
                expected: self.n,
                got: x.len(),
            });
        }
        let mut y = vec![0.0; self.n];
        for (i, yi) in y.iter_mut().enumerate().take(self.n) {
            for entry in self.rows.get(i).into_iter().flatten() {
                if entry.col < self.n {
                    *yi += entry.value * x[entry.col];
                }
            }
        }
        Ok(y)
    }

    /// Convert the full matrix to dense.
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        (0..self.n).map(|i| self.get_row_dense(i)).collect()
    }

    /// The matrix in full, after checking that it is symmetric and well formed.
    fn symmetric_dense(&self) -> Result<Vec<Vec<f64>>, LaplacianError> {
        if self.n == 0 {
            return Err(LaplacianError::EmptyMatrix);
        }
        if self.n > MAX_NODES {
            return Err(LaplacianError::TooLarge { size: self.n });
        }
        let well_formed = self.rows.len() == self.n
            && self.rows.iter().all(|r| {
                r.iter().all(|e| e.col < self.n && e.value.is_finite())
                    && r.windows(2).all(|w| w[0].col < w[1].col)
            });
        if !well_formed {
            return Err(LaplacianError::NotSymmetric);
        }
        let a = self.to_dense();
        if (0..self.n).any(|i| (0..i).any(|j| a[i][j] != a[j][i])) {
            return Err(LaplacianError::NotSymmetric);
        }
        Ok(a)
    }

    /// All eigenvalues, smallest first, by the cyclic Jacobi method.
    pub fn eigenvalues(&self) -> Result<Vec<f64>, LaplacianError> {
        let (mut values, _) = jacobi(self.symmetric_dense()?)?;
        values.sort_by(f64::total_cmp);
        Ok(values)
    }

    /// The eigenvalue of largest magnitude and its eigenvector.
    ///
    /// The name is kept from 0.1.0; it is computed by the Jacobi method, so
    /// the iteration and tolerance arguments are not used.
    pub fn power_iteration(
        &self,
        _max_iterations: usize,
        _tolerance: f64,
    ) -> Result<(f64, Vec<f64>), LaplacianError> {
        let (values, vectors) = jacobi(self.symmetric_dense()?)?;
        let mut best = 0;
        for i in 1..values.len() {
            if values[i].abs() > values[best].abs() {
                best = i;
            }
        }
        Ok((values[best], vectors.iter().map(|row| row[best]).collect()))
    }

    /// The second-smallest eigenvalue, λ₂ (0 for a single node). The
    /// iteration and tolerance arguments are not used.
    pub fn algebraic_connectivity(
        &self,
        _max_iterations: usize,
        _tolerance: f64,
    ) -> Result<f64, LaplacianError> {
        let values = self.eigenvalues()?;
        let second = values.get(1).copied().unwrap_or(0.0);
        // Rounding noise around zero is zero.
        let scale = values.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        Ok(if second.abs() < 1e-10 * scale {
            0.0
        } else {
            second
        })
    }

    /// Compute the spectral gap: λ₂ (algebraic connectivity).
    pub fn spectral_gap(
        &self,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<f64, LaplacianError> {
        self.algebraic_connectivity(max_iterations, tolerance)
    }

    /// Get the row count.
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Set a row from sparse entries.
    pub fn set_row(
        &mut self,
        row_idx: usize,
        entries: Vec<SparseEntry>,
    ) -> Result<(), LaplacianError> {
        if row_idx >= self.n {
            return Err(LaplacianError::IndexOutOfBounds {
                index: row_idx,
                size: self.n,
            });
        }
        self.rows[row_idx] = entries;
        Ok(())
    }

    /// Merge a message row into the matrix (updates a single row).
    pub fn merge_message(
        &mut self,
        sender_id: &str,
        entries: Vec<SparseEntry>,
    ) -> Result<bool, LaplacianError> {
        let row_idx: usize =
            sender_id
                .parse::<usize>()
                .map_err(|_| LaplacianError::DimensionMismatch {
                    expected: self.n,
                    got: 0,
                })?;
        if row_idx >= self.n {
            return Err(LaplacianError::IndexOutOfBounds {
                index: row_idx,
                size: self.n,
            });
        }
        self.rows[row_idx] = entries;
        Ok(true)
    }

    /// Check if the matrix is complete (all rows have at least one entry).
    pub fn is_complete(&self) -> bool {
        self.rows.iter().all(|r| !r.is_empty())
    }

    /// Compute the degree of each node.
    pub fn degrees(&self) -> Vec<f64> {
        (0..self.n)
            .map(|i| {
                self.rows
                    .get(i)
                    .into_iter()
                    .flatten()
                    .find(|e| e.col == i)
                    .map(|e| e.value)
                    .unwrap_or(0.0)
            })
            .collect()
    }
}

type Matrix = Vec<Vec<f64>>;

/// Eigenvalues and eigenvectors (columns) of a symmetric matrix.
#[allow(clippy::needless_range_loop)]
fn jacobi(mut a: Matrix) -> Result<(Vec<f64>, Matrix), LaplacianError> {
    const SWEEPS: usize = 60;
    let n = a.len();
    let mut v: Matrix = (0..n)
        .map(|i| (0..n).map(|j| f64::from(u8::from(i == j))).collect())
        .collect();
    let norm: f64 = a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    let small = 1e-14 * norm;

    for _ in 0..SWEEPS {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() <= small {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
            }
        }
        if !rotated {
            return Ok(((0..n).map(|i| a[i][i]).collect(), v));
        }
    }
    Err(LaplacianError::NoConvergence { iterations: SWEEPS })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros() {
        let lap = LaplacianMatrix::zeros(3);
        assert_eq!(lap.n, 3);
        assert!(lap.rows.iter().all(|r| r.is_empty()));
    }

    #[test]
    fn test_from_adjacency_line_graph() {
        let adjacency = vec![vec![1], vec![0, 2], vec![1]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        assert_eq!(lap.n, 3);
        let dense = lap.to_dense();
        assert_eq!(dense[0], vec![1.0, -1.0, 0.0]);
        assert_eq!(dense[1], vec![-1.0, 2.0, -1.0]);
        assert_eq!(dense[2], vec![0.0, -1.0, 1.0]);
    }

    #[test]
    fn test_from_adjacency_complete_graph() {
        let adjacency = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let dense = lap.to_dense();
        assert_eq!(dense[0], vec![2.0, -1.0, -1.0]);
    }

    #[test]
    fn test_multiply_nullspace() {
        let adjacency = vec![vec![1], vec![0]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let result = lap.multiply(&[1.0, 1.0]).unwrap();
        assert!(result.iter().all(|&x| x.abs() < 1e-10));
    }

    #[test]
    fn test_multiply_dimension_mismatch() {
        let lap = LaplacianMatrix::zeros(3);
        let result = lap.multiply(&[1.0, 2.0]);
        assert!(matches!(
            result,
            Err(LaplacianError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn test_power_iteration() {
        let adjacency = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let (eigenvalue, _) = lap.power_iteration(200, 1e-10).unwrap();
        assert!(
            (eigenvalue - 3.0).abs() < 0.1,
            "got eigenvalue = {eigenvalue}"
        );
    }

    #[test]
    fn test_algebraic_connectivity_connected() {
        let adjacency = vec![vec![1], vec![0, 2], vec![1]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let lambda2 = lap.algebraic_connectivity(500, 1e-12).unwrap();
        assert!(
            lambda2 > 0.1,
            "λ₂ should be positive for connected graph, got {lambda2}"
        );
        assert!(lambda2 < 3.0, "λ₂ should be < 3.0, got {lambda2}");
    }

    #[test]
    fn test_spectral_gap_complete_graph() {
        let adjacency = vec![vec![1, 2, 3], vec![0, 2, 3], vec![0, 1, 3], vec![0, 1, 2]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let gap = lap.spectral_gap(500, 1e-12).unwrap();
        assert!(
            (gap - 4.0).abs() < 0.5,
            "K4 spectral gap should be ~4.0, got {gap}"
        );
    }

    #[test]
    fn test_empty_matrix_error() {
        let lap = LaplacianMatrix::zeros(0);
        let result = lap.power_iteration(100, 1e-10);
        assert!(matches!(result, Err(LaplacianError::EmptyMatrix)));
    }

    #[test]
    fn test_degrees() {
        let adjacency = vec![vec![1, 2], vec![0], vec![0]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        let deg = lap.degrees();
        assert_eq!(deg, vec![2.0, 1.0, 1.0]);
    }

    #[test]
    fn test_is_complete() {
        let mut lap = LaplacianMatrix::zeros(2);
        assert!(!lap.is_complete());
        lap.rows[0] = vec![SparseEntry { col: 0, value: 1.0 }];
        assert!(!lap.is_complete());
        lap.rows[1] = vec![SparseEntry { col: 1, value: 1.0 }];
        assert!(lap.is_complete());
    }

    #[test]
    fn test_set_row_out_of_bounds() {
        let mut lap = LaplacianMatrix::zeros(2);
        let result = lap.set_row(5, vec![]);
        assert!(matches!(
            result,
            Err(LaplacianError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn test_get_row_dense_out_of_bounds() {
        let lap = LaplacianMatrix::zeros(2);
        let row = lap.get_row_dense(5);
        assert!(row.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_single_node() {
        let lap = LaplacianMatrix::zeros(1);
        let lambda2 = lap.algebraic_connectivity(100, 1e-10).unwrap();
        assert_eq!(lambda2, 0.0);
    }

    #[test]
    fn test_laplacian_row_sums_to_zero() {
        let adjacency = vec![vec![1, 2], vec![0, 3], vec![0, 3], vec![1, 2]];
        let lap = LaplacianMatrix::from_adjacency(&adjacency);
        for i in 0..lap.n {
            let row = lap.get_row_dense(i);
            let sum: f64 = row.iter().sum();
            assert!(sum.abs() < 1e-10, "row {i} sums to {sum}");
        }
    }
}
