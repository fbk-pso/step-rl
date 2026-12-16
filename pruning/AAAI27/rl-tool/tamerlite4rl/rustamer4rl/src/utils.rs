use num::{rational::BigRational, BigInt, ToPrimitive};

pub fn rational_to_f64(n: &BigRational) -> f64 {
    n.to_f64().unwrap()
}

pub fn integer_to_f64(n: &BigInt) -> f64 {
    n.to_f64().unwrap()
}

pub fn usize_to_f64(n: usize) -> f64 {
    n.to_f64().unwrap()
}
