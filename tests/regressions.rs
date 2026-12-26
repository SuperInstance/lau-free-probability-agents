use lau_free_probability_agents::*;
use nalgebra::DMatrix;
use std::f64::consts::PI;

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn large_matrix_eigenvalues_are_not_the_diagonal() {
    let ones = DMatrix::from_element(201, 201, 1.0);
    let e = AsymptoticFreeness::empirical_eigenvalues(&ones);
    assert_eq!(e.len(), 201);
    close(e[200], 201.0, 1e-8);
    close(e[0], 0.0, 1e-8);
}

#[test]
fn mp_cdf_reaches_one_and_counts_the_atom() {
    let mp = MarchenkoPasturLaw::new(4.0);
    close(mp.cdf(mp.lambda_max()), 1.0, 1e-12);
    close(mp.cdf(mp.lambda_max() - 1e-9), 1.0, 1e-6);
    close(mp.cdf(0.0), 0.75, 1e-12);
    let one = MarchenkoPasturLaw::new(1.0);
    // c = 1: the square of a semicircle variable, so F(x) = P(|s| <= sqrt x).
    let sc = SemicircleLaw::standard();
    close(one.cdf(1.0), sc.cdf(1.0) - sc.cdf(-1.0), 1e-6);
}

#[test]
fn cauchy_transforms_take_the_branch_that_decays() {
    let sc = SemicircleLaw::standard();
    close(
        sc.cauchy_transform(-10.0, 0.0).0,
        -(10.0 - 96.0_f64.sqrt()) / 2.0,
        1e-12,
    );
    close(
        sc.cauchy_transform(10.0, 0.0).0,
        (10.0 - 96.0_f64.sqrt()) / 2.0,
        1e-12,
    );
    let mp = MarchenkoPasturLaw::new(0.5);
    for z in [-500.0, -5.0, 5.0, 500.0] {
        // Compare with quadrature of the density.
        let (a, b) = mp.support();
        let h = (b - a) / 2.0;
        let dt = PI / 4000.0;
        let q: f64 = (0..4000)
            .map(|i| {
                let t = (i as f64 + 0.5) * dt;
                let x = a + h * (1.0 - t.cos());
                mp.pdf(x) / (z - x) * h * t.sin() * dt
            })
            .sum();
        close(mp.cauchy_transform(z), q, 1e-7);
    }
}

#[test]
fn entropy_and_fisher_information_of_known_laws() {
    let n = 4000;
    let grid: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64 + 0.5) / n as f64)
        .collect();
    let f: Vec<f64> = grid
        .iter()
        .map(|&x| SemicircleLaw::standard().pdf(x))
        .collect();
    close(FreeEntropy::fisher_information(&grid, &f), 1.0, 1e-3);
    close(
        FreeEntropy::from_density(&grid, &f),
        FreeEntropy::semicircle(1.0),
        2e-3,
    );
    // Marchenko-Pastur against the average of ln|x-y| over its quantiles.
    for c in [0.25, 0.5, 1.0] {
        let mp = MarchenkoPasturLaw::new(c);
        let q: Vec<f64> = (0..600)
            .map(|i| mp.quantile((i as f64 + 0.5) / 600.0))
            .collect();
        close(
            FreeEntropy::marchenko_pastur(c),
            FreeEntropy::discrete(&q),
            0.02,
        );
    }
    close(
        FreeEntropy::marchenko_pastur(1.0),
        FreeEntropy::marchenko_pastur(1.0 - 1e-7),
        1e-5,
    );
}

#[test]
fn cumulants_agree_with_enumeration_of_partitions() {
    let mut r = Lcg(7);
    for _ in 0..20 {
        let k: Vec<f64> = (0..7).map(|_| 2.0 * r.next() - 1.0).collect();
        let m = FreeCumulants {
            cumulants: k.clone(),
        }
        .to_moments();
        for n in 1..=7 {
            let brute: f64 = NonCrossingPartitions::generate(n)
                .iter()
                .map(|p| p.iter().map(|b| k[b.len() - 1]).product::<f64>())
                .sum();
            close(m[n - 1], brute, 1e-9);
        }
        let back = FreeCumulants::from_moments(&m).cumulants;
        for (a, b) in back.iter().zip(&k) {
            close(*a, *b, 1e-9);
        }
    }
}

#[test]
fn product_of_free_variables() {
    // phi(ab) = phi(a)phi(b); phi((ab)^2) = m2(a) b1^2 + a1^2 m2(b) - a1^2 b1^2.
    let a = FleetBelief::from_moments("a", 10, &[2.0, 5.0]);
    let b = FleetBelief::from_moments("b", 10, &[3.0, 10.0]);
    let p = a.predict_product(&b);
    close(p.merged_moments[0], 6.0, 1e-12);
    close(p.merged_moments[1], 5.0 * 9.0 + 4.0 * 10.0 - 36.0, 1e-10);
    // A truncated factor must not add terms beyond what is known.
    let long = STransform::from_moments(&[1.0, 2.0, 5.0, 14.0]);
    let short = STransform::from_moments(&[1.0, 2.0]);
    assert_eq!(long.multiply(&short).order(), 2);
}

#[test]
fn freeness_criterion_centres_the_powers() {
    let a = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![1.0, 2.0, 4.0]));
    let v = AsymptoticFreeness::check_freeness_criterion(&a, &a, 2, 1);
    // phi((a^2 - 7)(a - 7/3)) = 73/3 - 7 * 7/3
    close(v, 73.0 / 3.0 - 49.0 / 3.0, 1e-12);
    let b = DMatrix::identity(2, 2);
    assert!(AsymptoticFreeness::check_freeness_criterion(&a, &b, 1, 1).is_nan());
}

#[test]
fn odd_input_does_not_panic() {
    assert_eq!(Catalan::number(1000), u128::MAX);
    assert!(NonCrossingPartitions::generate(40).is_empty());
    assert!(!FleetBelief::from_moments("n", 1, &[f64::NAN; 4]).is_near_semicircle(0.1));
    assert!(FreeEntropy::fisher_information(&[0.0, 1.0], &[]).is_nan());
    assert!(FreeEntropy::from_density(&[0.0, 1.0], &[1.0]).is_nan());
}
