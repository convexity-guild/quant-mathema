use num_traits::ToPrimitive;

pub(crate) fn bin_series<T>(data: &[T], n_bins: usize) -> Option<Vec<usize>>
where
    T: ToPrimitive + Copy,
{
    if data.is_empty() || n_bins == 0 {
        return None;
    }

    let fdata: Vec<f64> = data.iter().map(|&x| x.to_f64()).collect::<Option<_>>()?;
    if fdata.iter().any(|value| !value.is_finite()) {
        return None;
    }

    let min = fdata.iter().copied().fold(f64::INFINITY, f64::min);
    let max = fdata.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min == max {
        return Some(vec![0; data.len()]);
    }

    let bin_width = (max - min) / n_bins as f64;

    Some(
        fdata
            .iter()
            .map(|&x| {
                let mut bin = ((x - min) / bin_width).floor() as usize;
                if bin >= n_bins {
                    bin = n_bins - 1;
                }
                bin
            })
            .collect(),
    )
}
