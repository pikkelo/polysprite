//! Sigma schedules computed in Rust (the ComfyUI "beta" scheduler over shifted flow sigmas).

fn ln_gamma(x: f64) -> f64 {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9, 676.520_368_121_885_1, -1_259.139_216_722_402_8, 771.323_428_777_653_1,
        -176.615_029_162_140_6, 12.507_343_278_686_905, -0.138_571_095_265_720_12, 9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let t = x + 7.5;
    let a = G[1..].iter().enumerate().fold(G[0], |acc, (i, g)| acc + g / (x + 1.0 + i as f64));
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Continued fraction of the regularized incomplete beta function (Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    d = if d.abs() < tiny { tiny } else { d };
    d = 1.0 / d;
    let mut h = d;
    for m in 1..300 {
        let m = m as f64;
        let m2 = 2.0 * m;
        for aa in [m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))] {
            d = 1.0 + aa * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = 1.0 + aa / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            h *= d * c;
        }
        if (d * c - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Regularized incomplete beta `I_x(a, b)`: the Beta(a, b) CDF.
fn beta_cdf(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let front = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        front * beta_cf(a, b, x) / a
    } else {
        1.0 - front * beta_cf(b, a, 1.0 - x) / b
    }
}

/// The ComfyUI "beta" scheduler (Beta(0.6, 0.6) percentiles) over the 1000 discrete shifted flow sigmas
/// `shift t / (1 + (shift - 1) t)`, `t = i / 1000`: more of the steps at the start and the end of the schedule.
pub fn beta_flow_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let shift = shift as f64;
    let mut out: Vec<f32> = (0..steps.max(1))
        .map(|k| {
            let q = 1.0 - k as f64 / steps.max(1) as f64;
            let (mut lo, mut hi) = (0.0f64, 1.0f64);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if beta_cdf(mid, 0.6, 0.6) < q { lo = mid } else { hi = mid }
            }
            let i = ((0.5 * (lo + hi) * 999.0).round() as usize).min(999) + 1;
            let t = i as f64 / 1000.0;
            (shift * t / (1.0 + (shift - 1.0) * t)) as f32
        })
        .collect();
    out.push(0.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_flow_sigmas_match_the_comfyui_beta_scheduler() {
        // scipy: sigma[rint(beta.ppf(1 - k / steps, 0.6, 0.6) * 999)] over the 1000 shift-3 flow sigmas
        let want: [&[f32]; 3] = [
            &[1.0, 0.933535, 0.750749, 0.392171, 0.0],
            &[1.0, 0.955338, 0.840949, 0.630939, 0.298077, 0.0],
            &[1.0, 0.967708, 0.887755, 0.750749, 0.533505, 0.233108, 0.0],
        ];
        for w in want {
            let got = beta_flow_sigmas(w.len() - 1, 3.0);
            assert_eq!(got.len(), w.len());
            for (g, e) in got.iter().zip(w) {
                assert!((g - e).abs() < 2e-6, "{:?} vs {:?}", got, w);
            }
        }
    }
}
