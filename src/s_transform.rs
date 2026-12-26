//! S-transform — the free analog of the moment-generating function.
//!
//! The S-transform is used for free multiplicative convolution.
//! If X and Y are freely independent, then:
//!   S_{XY}(z) = S_X(z) * S_Y(z)

use crate::cumulants::{FreeCumulants, MAX_ORDER};
use serde::{Deserialize, Serialize};

/// Compositional inverse of `f(w) = f_1 w + f_2 w^2 + ...`, as `[g_1, g_2, ...]`,
/// with as many terms as given. Empty if `f_1 = 0`.
fn revert(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    if n == 0 || f[0] == 0.0 {
        return Vec::new();
    }
    let mut g = vec![0.0; n + 1];
    // p[k][m] = [z^m] g(z)^k
    let mut p = vec![vec![0.0; n + 1]; n + 1];
    g[1] = 1.0 / f[0];
    p[1][1] = g[1];
    for m in 2..=n {
        for k in 2..=m {
            p[k][m] = (1..m).map(|i| g[i] * p[k - 1][m - i]).sum();
        }
        let rest: f64 = (2..=m).map(|k| f[k - 1] * p[k][m]).sum();
        g[m] = -rest / f[0];
        p[1][m] = g[m];
    }
    g.split_off(1)
}

/// S-transform of a non-commutative random variable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct STransform {
    /// Coefficients of the polynomial expansion.
    pub coefficients: Vec<f64>,
    /// Whether this is a Marchenko-Pastur rational S-transform.
    #[serde(default)]
    is_mp: bool,
    #[serde(default)]
    mp_c: f64,
    #[serde(default)]
    mp_sigma_sq: f64,
}

impl STransform {
    /// Create from moments.
    pub fn from_moments(moments: &[f64]) -> Self {
        if moments.is_empty() || moments[0] == 0.0 || !moments[0].is_finite() {
            return Self::empty();
        }

        let fc = FreeCumulants::from_moments(moments);
        Self::from_free_cumulants(&fc)
    }

    /// Create from free cumulants.
    pub fn from_free_cumulants(cumulants: &FreeCumulants) -> Self {
        let k = &cumulants.cumulants;
        if k.is_empty() || k[0] == 0.0 || !k[0].is_finite() {
            return Self::empty();
        }
        // z S(z) is the compositional inverse of C(w) = sum kappa_n w^n.
        let inverse = revert(&k[..k.len().min(MAX_ORDER)]);
        Self {
            coefficients: inverse,
            is_mp: false,
            mp_c: 0.0,
            mp_sigma_sq: 0.0,
        }
    }

    /// Create the S-transform for the Marchenko-Pastur distribution.
    /// S(z) = 1 / (σ² * (1 + c*z))
    pub fn marchenko_pastur(c: f64, sigma_sq: f64) -> Self {
        Self {
            coefficients: vec![1.0 / sigma_sq, -c / sigma_sq],
            is_mp: true,
            mp_c: c,
            mp_sigma_sq: sigma_sq,
        }
    }

    fn empty() -> Self {
        Self {
            coefficients: vec![],
            is_mp: false,
            mp_c: 0.0,
            mp_sigma_sq: 0.0,
        }
    }

    /// Evaluate the S-transform at z.
    pub fn evaluate(&self, z: f64) -> f64 {
        if self.is_mp {
            1.0 / (self.mp_sigma_sq * (1.0 + self.mp_c * z))
        } else if self.coefficients.is_empty() {
            f64::NAN
        } else {
            self.coefficients
                .iter()
                .rev()
                .fold(0.0, |acc, c| acc * z + c)
        }
    }

    /// S(0) = 1/mean = 1/κ_1.
    pub fn s_at_zero(&self) -> f64 {
        self.coefficients.first().copied().unwrap_or(f64::NAN)
    }

    /// Free multiplicative convolution: S_{XY}(z) = S_X(z) * S_Y(z).
    pub fn multiply(&self, other: &STransform) -> STransform {
        if self.coefficients.is_empty() || other.coefficients.is_empty() {
            return Self::empty();
        }
        // A product of truncated series is only right up to the shorter order.
        // The Marchenko-Pastur factor is known to every order.
        let known = |s: &Self| if s.is_mp { 16 } else { s.coefficients.len() };
        let n = known(self).min(known(other)).min(MAX_ORDER);
        let series = |s: &Self| -> Vec<f64> {
            if s.is_mp {
                (0..n)
                    .map(|i| (-s.mp_c).powi(i as i32) / s.mp_sigma_sq)
                    .collect()
            } else {
                s.coefficients[..n].to_vec()
            }
        };
        let (a, b) = (series(self), series(other));
        Self {
            coefficients: (0..n)
                .map(|m| (0..=m).map(|i| a[i] * b[m - i]).sum())
                .collect(),
            is_mp: false,
            mp_c: 0.0,
            mp_sigma_sq: 0.0,
        }
    }

    /// Number of coefficients.
    /// Free cumulants of the law with this S-transform (empty if S is empty).
    pub fn to_cumulants(&self) -> FreeCumulants {
        let n = if self.is_mp {
            16
        } else {
            self.coefficients.len()
        };
        let zs: Vec<f64> = if self.is_mp {
            (0..n)
                .map(|i| (-self.mp_c).powi(i as i32) / self.mp_sigma_sq)
                .collect()
        } else {
            self.coefficients[..n.min(MAX_ORDER)].to_vec()
        };
        FreeCumulants {
            cumulants: revert(&zs),
        }
    }

    pub fn order(&self) -> usize {
        self.coefficients.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_s_transform_from_moments_s0() {
        let s = STransform::from_moments(&[3.0, 10.0]);
        assert_relative_eq!(s.s_at_zero(), 1.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_from_moments_zero_mean() {
        let s = STransform::from_moments(&[0.0, 1.0]);
        assert!(s.coefficients.is_empty());
    }

    #[test]
    fn test_s_transform_mp() {
        let s = STransform::marchenko_pastur(1.0, 1.0);
        assert_relative_eq!(s.evaluate(0.0), 1.0);
        assert_relative_eq!(s.evaluate(1.0), 0.5, epsilon = 1e-10);
        assert_relative_eq!(s.evaluate(2.0), 1.0 / 3.0, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_mp_c_half() {
        let s = STransform::marchenko_pastur(0.5, 1.0);
        assert_relative_eq!(s.evaluate(0.0), 1.0);
        assert_relative_eq!(s.evaluate(1.0), 1.0 / 1.5, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_multiplicative_convolution() {
        let s1 = STransform::marchenko_pastur(1.0, 1.0);
        let s2 = STransform::marchenko_pastur(1.0, 1.0);
        let product = s1.multiply(&s2);
        assert_relative_eq!(product.evaluate(0.0), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_from_cumulants() {
        let fc = FreeCumulants {
            cumulants: vec![2.0, 1.0],
        };
        let s = STransform::from_free_cumulants(&fc);
        assert_relative_eq!(s.s_at_zero(), 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_evaluate_zero() {
        let s = STransform::from_moments(&[4.0, 20.0, 100.0]);
        assert_relative_eq!(s.evaluate(0.0), 0.25, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_order() {
        let s = STransform::marchenko_pastur(1.0, 1.0);
        assert_eq!(s.order(), 2);
    }

    #[test]
    fn test_s_transform_multiply_preserves_identity() {
        let identity = STransform {
            coefficients: vec![1.0],
            is_mp: false,
            mp_c: 0.0,
            mp_sigma_sq: 0.0,
        };
        let s = STransform::marchenko_pastur(1.0, 1.0);
        let product = identity.multiply(&s);
        assert_relative_eq!(product.evaluate(0.0), s.evaluate(0.0), epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_from_moments_positive_mean() {
        let moments = vec![5.0, 30.0, 205.0];
        let s = STransform::from_moments(&moments);
        assert_relative_eq!(s.s_at_zero(), 0.2, epsilon = 1e-10);
    }

    #[test]
    fn test_s_transform_empty() {
        let s = STransform::from_moments(&[]);
        assert!(s.coefficients.is_empty());
        assert_eq!(s.order(), 0);
    }

    #[test]
    fn test_s_transform_mp_with_variance() {
        let s = STransform::marchenko_pastur(1.0, 2.0);
        assert_relative_eq!(s.evaluate(0.0), 0.5, epsilon = 1e-10);
    }
}
