//! scipy's L-BFGS-B on a function of one bounded variable (task 6.20), as
//! `scipy.optimize.minimize(method="L-BFGS-B")` runs it with its defaults.
//!
//! Does: the L-BFGS-B 3.0 iteration specialised to one variable with both bounds: the
//! generalized Cauchy point of the quadratic model (its curvature 1 on the first
//! iteration, then the latest secant `y / s`, which is what the limited-memory BFGS
//! matrix reduces to in one dimension), the step to it searched by MINPACK-2's
//! `dcsrch`/`dcstep` (Moré-Thuente, `ftol = 1e-3`, `gtol = 0.9`, `xtol = 0.1`, at most
//! 20 evaluations, the step at most 1 on the first iteration), and scipy's stopping
//! rules: the projected gradient within `pgtol = 1e-5`, or a relative reduction of the
//! function within `factr * eps = 2.22e-9`. PyDESeq2 minimises each feature's dispersion
//! likelihood this way, and where the likelihood is flat (dispersions near
//! `min_disp`) where it stops decides the estimate, so cytoplex follows it step by step
//! rather than finding the exact minimum.
//! Does not: handle several variables or one-sided bounds.

/// scipy's `pgtol` default.
const PGTOL: f64 = 1e-5;
/// scipy's `ftol` default, `factr * eps`.
const FACTR_EPSILON: f64 = 2.220_446_049_250_313e-9;
const MAX_LINE_SEARCH: usize = 20;
const MAX_ITERATIONS: usize = 15_000;

/// The result: the minimiser and whether scipy reports success.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Minimum {
    pub x: f64,
    pub success: bool,
}

/// `max |P(x - g) - x|`, the projected gradient's size in one variable.
fn projected_gradient(x: f64, gradient: f64, low: f64, high: f64) -> f64 {
    ((x - gradient).clamp(low, high) - x).abs()
}

/// Minimise `function` (value and derivative) over `[low, high]` from `start`.
pub(crate) fn minimize(
    mut function: impl FnMut(f64) -> (f64, f64),
    start: f64,
    low: f64,
    high: f64,
) -> Minimum {
    let mut x = start.clamp(low, high);
    let (mut f, mut g) = function(x);
    if !f.is_finite() || !g.is_finite() {
        return Minimum { x, success: false };
    }
    if projected_gradient(x, g, low, high) <= PGTOL {
        return Minimum { x, success: true };
    }
    // The quadratic model's curvature: 1, then the latest accepted secant.
    let mut curvature: f64 = 1.0;
    let mut has_pairs = false;
    for iteration in 0..MAX_ITERATIONS {
        // Generalized Cauchy point along -g: the model's minimum at x - g / B, or
        // the bound it meets first.
        let breakpoint = if g < 0.0 {
            (x - high) / g
        } else if g > 0.0 {
            (x - low) / g
        } else {
            f64::INFINITY
        };
        let model_step = 1.0 / curvature;
        let cauchy = if model_step < breakpoint {
            x - model_step * g
        } else if g < 0.0 {
            high
        } else {
            low
        };
        let direction = cauchy - x;
        let slope = g * direction;
        if direction == 0.0 || slope >= 0.0 {
            // No descent along the model: scipy restarts its memory, then stops
            // abnormally if that does not help.
            if has_pairs {
                curvature = 1.0;
                has_pairs = false;
                continue;
            }
            return Minimum { x, success: false };
        }
        // The largest step within the box (1 on the first iteration).
        let step_max = if iteration == 0 {
            1.0
        } else {
            let room = if direction < 0.0 { low - x } else { high - x };
            if room * direction.signum() <= 0.0 {
                0.0
            } else {
                (room / direction).min(1e10)
            }
        };
        let (old_x, old_f, old_g) = (x, f, g);
        let mut search = LineSearch::start(f, slope, 1.0, step_max);
        let mut accepted = false;
        for _ in 0..MAX_LINE_SEARCH {
            let trial = if search.step == 1.0 {
                cauchy
            } else {
                old_x + search.step * direction
            };
            let (trial_f, trial_g) = function(trial);
            if !trial_f.is_finite() || !trial_g.is_finite() {
                // scipy backtracks on a non-finite value by shrinking the step.
                search.step *= 0.5;
                continue;
            }
            x = trial;
            f = trial_f;
            g = trial_g;
            if search.next(f, g * direction) {
                accepted = true;
                break;
            }
        }
        if !accepted {
            x = old_x;
            f = old_f;
            g = old_g;
            if has_pairs {
                curvature = 1.0;
                has_pairs = false;
                continue;
            }
            return Minimum { x, success: false };
        }
        if projected_gradient(x, g, low, high) <= PGTOL {
            return Minimum { x, success: true };
        }
        let scale = old_f.abs().max(f.abs()).max(1.0);
        if old_f - f <= FACTR_EPSILON * scale {
            return Minimum { x, success: true };
        }
        // The secant pair, skipped unless it has positive curvature (scipy's test).
        let s = x - old_x;
        let y = g - old_g;
        let gradient_change = (g - old_g) * direction * search.step;
        if gradient_change > f64::EPSILON * (-old_g * direction * search.step) {
            curvature = y / s;
            has_pairs = true;
        }
    }
    Minimum { x, success: false }
}

/// MINPACK-2's `dcsrch` state (Moré-Thuente line search) on `phi(step)`.
struct LineSearch {
    step: f64,
    step_max: f64,
    bracketed: bool,
    stage_one: bool,
    initial_f: f64,
    test_slope: f64,
    initial_slope: f64,
    width: f64,
    width_before: f64,
    // The best step so far (x) and the other end of the interval (y).
    stx: f64,
    fx: f64,
    gx: f64,
    sty: f64,
    fy: f64,
    gy: f64,
    step_low: f64,
    step_high: f64,
}

const FTOL: f64 = 1e-3;
const GTOL: f64 = 0.9;
const XTOL: f64 = 0.1;

impl LineSearch {
    /// `dcsrch` with task `START`: `f` and `slope` at step 0, the first trial `step`.
    fn start(f: f64, slope: f64, step: f64, step_max: f64) -> Self {
        let step = step.min(step_max);
        Self {
            step,
            step_max,
            bracketed: false,
            stage_one: true,
            initial_f: f,
            test_slope: FTOL * slope,
            initial_slope: slope,
            width: step_max,
            width_before: step_max / 0.5,
            stx: 0.0,
            fx: f,
            gx: slope,
            sty: 0.0,
            fy: f,
            gy: slope,
            step_low: 0.0,
            step_high: step + 4.0 * step,
        }
    }

    /// `dcsrch` with `f` and `slope` at the current step: `true` when it stops
    /// (converged, or a warning, either of which L-BFGS-B accepts), else the next
    /// trial step is in `self.step`.
    fn next(&mut self, f: f64, slope: f64) -> bool {
        let f_test = self.initial_f + self.step * self.test_slope;
        if self.stage_one && f <= f_test && slope >= 0.0 {
            self.stage_one = false;
        }
        if self.bracketed && (self.step <= self.step_low || self.step >= self.step_high) {
            return true;
        }
        if self.bracketed && self.step_high - self.step_low <= XTOL * self.step_high {
            return true;
        }
        if self.step == self.step_max && f <= f_test && slope <= self.test_slope {
            return true;
        }
        if self.step == 0.0 && (f > f_test || slope >= self.test_slope) {
            return true;
        }
        if f <= f_test && slope.abs() <= GTOL * (-self.initial_slope) {
            return true;
        }
        if self.stage_one && f <= self.fx && f > f_test {
            // The modified function psi(step) = phi(step) - step * test_slope.
            let gtest = self.test_slope;
            let mut stx = self.stx;
            let mut fxm = self.fx - self.stx * gtest;
            let mut gxm = self.gx - gtest;
            let mut sty = self.sty;
            let mut fym = self.fy - self.sty * gtest;
            let mut gym = self.gy - gtest;
            let mut step = self.step;
            step_update(
                &mut stx,
                &mut fxm,
                &mut gxm,
                &mut sty,
                &mut fym,
                &mut gym,
                &mut step,
                f - self.step * gtest,
                slope - gtest,
                &mut self.bracketed,
                self.step_low,
                self.step_high,
            );
            self.stx = stx;
            self.sty = sty;
            self.fx = fxm + stx * gtest;
            self.fy = fym + sty * gtest;
            self.gx = gxm + gtest;
            self.gy = gym + gtest;
            self.step = step;
        } else {
            step_update(
                &mut self.stx,
                &mut self.fx,
                &mut self.gx,
                &mut self.sty,
                &mut self.fy,
                &mut self.gy,
                &mut self.step,
                f,
                slope,
                &mut self.bracketed,
                self.step_low,
                self.step_high,
            );
        }
        if self.bracketed {
            if (self.sty - self.stx).abs() >= 0.66 * self.width_before {
                self.step = self.stx + 0.5 * (self.sty - self.stx);
            }
            self.width_before = self.width;
            self.width = (self.sty - self.stx).abs();
            self.step_low = self.stx.min(self.sty);
            self.step_high = self.stx.max(self.sty);
        } else {
            self.step_low = self.step + 1.1 * (self.step - self.stx);
            self.step_high = self.step + 4.0 * (self.step - self.stx);
        }
        self.step = self.step.max(0.0).min(self.step_max);
        if (self.bracketed && (self.step <= self.step_low || self.step >= self.step_high))
            || (self.bracketed && self.step_high - self.step_low <= XTOL * self.step_high)
        {
            self.step = self.stx;
        }
        false
    }
}

/// MINPACK-2's `dcstep`: the safeguarded cubic or quadratic step, updating the
/// interval of uncertainty.
#[allow(clippy::too_many_arguments)]
fn step_update(
    stx: &mut f64,
    fx: &mut f64,
    dx: &mut f64,
    sty: &mut f64,
    fy: &mut f64,
    dy: &mut f64,
    stp: &mut f64,
    fp: f64,
    dp: f64,
    bracketed: &mut bool,
    step_min: f64,
    step_max: f64,
) {
    let sgnd = dp * (*dx / dx.abs());
    let stpf;
    if fp > *fx {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp < *stx {
            gamma = -gamma;
        }
        let p = (gamma - *dx) + theta;
        let q = ((gamma - *dx) + gamma) + dp;
        let r = p / q;
        let stpc = *stx + r * (*stp - *stx);
        let stpq = *stx + ((*dx / ((*fx - fp) / (*stp - *stx) + *dx)) / 2.0) * (*stp - *stx);
        stpf = if (stpc - *stx).abs() < (stpq - *stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        *bracketed = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dx;
        let r = p / q;
        let stpc = *stp + r * (*stx - *stp);
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        stpf = if (stpc - *stp).abs() > (stpq - *stp).abs() {
            stpc
        } else {
            stpq
        };
        *bracketed = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (*fx - fp) / (*stp - *stx) + *dx + dp;
        let s = theta.abs().max(dx.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dx / s) * (dp / s)).max(0.0).sqrt();
        if *stp > *stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (*dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            *stp + r * (*stx - *stp)
        } else if *stp > *stx {
            step_max
        } else {
            step_min
        };
        let stpq = *stp + (dp / (dp - *dx)) * (*stx - *stp);
        if *bracketed {
            let chosen = if (stpc - *stp).abs() < (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = if *stp > *stx {
                (*stp + 0.66 * (*sty - *stp)).min(chosen)
            } else {
                (*stp + 0.66 * (*sty - *stp)).max(chosen)
            };
        } else {
            let chosen = if (stpc - *stp).abs() > (stpq - *stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = chosen.min(step_max).max(step_min);
        }
    } else if *bracketed {
        let theta = 3.0 * (fp - *fy) / (*sty - *stp) + *dy + dp;
        let s = theta.abs().max(dy.abs()).max(dp.abs());
        let mut gamma = s * ((theta / s).powi(2) - (*dy / s) * (dp / s)).sqrt();
        if *stp > *sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + *dy;
        let r = p / q;
        stpf = *stp + r * (*sty - *stp);
    } else if *stp > *stx {
        stpf = step_max;
    } else {
        stpf = step_min;
    }
    if fp > *fx {
        *sty = *stp;
        *fy = fp;
        *dy = dp;
    } else {
        if sgnd < 0.0 {
            *sty = *stx;
            *fy = *fx;
            *dy = *dx;
        }
        *stx = *stp;
        *fx = fp;
        *dx = dp;
    }
    *stp = stpf;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_an_interior_minimum() {
        // (x - 2)^2 on [-5, 5].
        let found = minimize(|x| ((x - 2.0).powi(2), 2.0 * (x - 2.0)), 0.0, -5.0, 5.0);
        assert!(found.success);
        assert!((found.x - 2.0).abs() < 1e-5, "{found:?}");
    }

    #[test]
    fn stops_at_a_bound() {
        let found = minimize(|x| (x, 1.0), 0.0, -3.0, 3.0);
        assert!(found.success);
        assert_eq!(found.x, -3.0);
    }

    #[test]
    fn stays_on_a_flat_start() {
        let found = minimize(|x| (1e-7 * x, 1e-7), 0.5, -3.0, 3.0);
        assert!(found.success);
        assert_eq!(found.x, 0.5);
    }
}
