use lau_free_probability_agents::*;
fn main() {
    let sc = SemicircleLaw::standard();
    let mp = MarchenkoPasturLaw::new(0.5);
    let fc = FreeCumulants::from_moments(&[0.0, 1.0, 0.0, 2.0]);
    let checksum = ((sc.pdf(0.0) * 1e9) as i64)
        + ((sc.moment(4) * 1e9) as i64)
        + ((mp.lambda_max() * 1e9) as i64)
        + ((fc.cumulants[1] * 1e9).round() as i64);
    println!(
        "PROVING lau-free-probability-agents pdf0={:.9} m4={:.9} mp_max={:.9} k2={:.9} checksum={}",
        sc.pdf(0.0),
        sc.moment(4),
        mp.lambda_max(),
        fc.cumulants[1],
        checksum
    );
}
