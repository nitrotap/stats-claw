//! Pareto (Type I) distribution numerics, for the [`ParetoDistribution`].
//!
//! Equivalent to `scipy.stats.pareto(b = shape_parameter, scale = scale_parameter)`:
//! a power-law distribution on `[scale_parameter, ∞)` whose density falls off as
//! `x ** -(α + 1)` above the scale. Every function is closed form; sampling is the
//! inverse-CDF transform of a single uniform draw.
//!
//! The mean is defined only for `α > 1` (`α · x_m / (α - 1)`) and the variance only
//! for `α > 2` (`α · x_m² / ((α - 1)² · (α - 2))`); both report `None` (matching
//! scipy's NaN) otherwise.
//!
//! # Examples
//!
//! ```
//! use stats_claw::distributions::{Cdf, Moments, Pdf};
//! use stats_claw::distributions::ParetoDistribution;
//!
//! let d = ParetoDistribution { shape_parameter: 2.0, scale_parameter: 1.0, ..Default::default() };
//! // pdf at the scale is the shape.
//! assert!((d.pdf(1.0) - 2.0).abs() < 1e-12, "pdf was {}", d.pdf(1.0));
//! // cdf at 2 is 1 - (1/2)² = 0.75.
//! assert!((d.cdf(2.0) - 0.75).abs() < 1e-12);
//! // mean is α·x_m/(α-1) = 2.
//! assert_eq!(d.mean(), Some(2.0));
//! ```

use super::super::{Cdf, Moments, Pdf, Quantile, Sample};
use crate::distributions::ParetoDistribution;
use crate::rng::SplitMix64;

impl Pdf for ParetoDistribution {
    fn pdf(&self, x: f64) -> f64 {
        if x < self.scale_parameter {
            0.0
        } else {
            let alpha = self.shape_parameter;
            let x_m = self.scale_parameter;
            alpha * x_m.powf(alpha) / x.powf(alpha + 1.0)
        }
    }
}

impl Cdf for ParetoDistribution {
    fn cdf(&self, x: f64) -> f64 {
        if x < self.scale_parameter {
            0.0
        } else {
            let alpha = self.shape_parameter;
            let x_m = self.scale_parameter;
            // `1 - (x_m / x) ** alpha` is exact; no `1 - cdf` cancellation because we
            // evaluate the survival directly, matching scipy's closed form.
            1.0 - (x_m / x).powf(alpha)
        }
    }
}

impl Quantile for ParetoDistribution {
    fn quantile(&self, p: f64) -> f64 {
        let alpha = self.shape_parameter;
        let x_m = self.scale_parameter;
        // Direct inverse CDF: x_m / (1 - p) ** (1 / alpha).
        x_m / (1.0 - p).powf(1.0 / alpha)
    }
}

impl Moments for ParetoDistribution {
    fn mean(&self) -> Option<f64> {
        let alpha = self.shape_parameter;
        let x_m = self.scale_parameter;
        if alpha > 1.0 {
            Some(alpha * x_m / (alpha - 1.0))
        } else {
            None
        }
    }

    fn variance(&self) -> Option<f64> {
        let alpha = self.shape_parameter;
        let x_m = self.scale_parameter;
        if alpha > 2.0 {
            Some(alpha * x_m * x_m / ((alpha - 1.0) * (alpha - 1.0) * (alpha - 2.0)))
        } else {
            None
        }
    }
}

impl Sample for ParetoDistribution {
    fn sample(&self, rng: &mut SplitMix64) -> f64 {
        self.quantile(rng.next_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The density at the scale equals the shape parameter.
    #[test]
    fn density_at_scale_is_shape() {
        let d = ParetoDistribution {
            shape_parameter: 2.0,
            scale_parameter: 1.0,
            ..Default::default()
        };
        assert!((d.pdf(1.0) - 2.0).abs() < 1e-12, "was {}", d.pdf(1.0));
    }

    /// The CDF at `2·x_m` with `α = 2` is `1 - (1/2)² = 0.75`.
    #[test]
    fn cdf_at_double_scale() {
        let d = ParetoDistribution {
            shape_parameter: 2.0,
            scale_parameter: 1.0,
            ..Default::default()
        };
        assert!((d.cdf(2.0) - 0.75).abs() < 1e-12);
    }

    /// The mean is `α·x_m/(α-1)` for `α > 1`.
    #[test]
    fn mean_is_defined_above_one() {
        let d = ParetoDistribution {
            shape_parameter: 3.0,
            scale_parameter: 1.5,
            ..Default::default()
        };
        assert_eq!(d.mean(), Some(2.25));
    }

    /// The mean is undefined for `α ≤ 1`, matching scipy's NaN.
    #[test]
    fn mean_undefined_at_or_below_one() {
        let d = ParetoDistribution {
            shape_parameter: 1.0,
            scale_parameter: 1.0,
            ..Default::default()
        };
        assert_eq!(d.mean(), None);
    }

    /// The variance is undefined for `α ≤ 2`.
    #[test]
    fn variance_undefined_at_or_below_two() {
        let d = ParetoDistribution {
            shape_parameter: 2.0,
            scale_parameter: 1.0,
            ..Default::default()
        };
        assert_eq!(d.variance(), None);
    }
}
