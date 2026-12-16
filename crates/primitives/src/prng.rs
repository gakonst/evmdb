/// Deterministic Xoshiro256++ PRNG seeded via SplitMix64 for DST and benchmarks.
#[derive(Debug, Clone)]
pub struct Prng {
    s: [u64; 4],
}

impl Prng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next_sm = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    pub fn range_u64(&mut self, upper: u64) -> u64 {
        debug_assert!(upper > 0);
        // Fast Lemire reduction (deterministic, unbiased enough for workloads, exact modulo free).
        ((self.next_u64() as u128 * upper as u128) >> 64) as u64
    }

    #[inline]
    pub fn range_usize(&mut self, upper: usize) -> usize {
        self.range_u64(upper as u64) as usize
    }

    /// Returns true with probability `num / den`.
    #[inline]
    pub fn chance(&mut self, num: u64, den: u64) -> bool {
        debug_assert!(den > 0 && num <= den);
        if num == 0 {
            return false;
        }
        if num == den {
            return true;
        }
        self.range_u64(den) < num
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 53 bits of precision in [0, 1).
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let mut chunks = dst.chunks_exact_mut(8);
        for c in &mut chunks {
            c.copy_from_slice(&self.next_u64().to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let b = self.next_u64().to_le_bytes();
            rem.copy_from_slice(&b[..rem.len()]);
        }
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let mut i = slice.len();
        while i > 1 {
            let j = self.range_usize(i);
            i -= 1;
            slice.swap(i, j);
        }
    }
}

/// O(1) rejection-inversion Zipf(s) sampler over [0, n) (Hormann & Derflinger, 1996).
#[derive(Debug, Clone, Copy)]
pub struct ZipfSampler {
    n: u64,
    q: f64,
    h_x1: f64,
    h_xm: f64,
    s_param: f64,
}

impl ZipfSampler {
    pub fn new(n: u64, s: f64) -> Self {
        assert!(n >= 1);
        assert!(s > 0.0 && s != 1.0, "use s != 1.0 (e.g. 0.99 or 1.01)");
        let q = 1.0 - s;
        let h = |x: f64| -> f64 {
            let l = x.ln();
            (q * l).exp_m1() / q
        };
        let h_xm = h(n as f64 + 0.5);
        let h_x1 = h(1.5) - 1.0;
        let s_param = 1.0 - Self::h_inv_static(h(1.5) - (-s * 2.0f64.ln()).exp(), q);
        Self {
            n,
            q,
            h_x1,
            h_xm,
            s_param,
        }
    }

    #[inline]
    fn h(&self, x: f64) -> f64 {
        (self.q * x.ln()).exp_m1() / self.q
    }

    #[inline]
    fn h_inv_static(x: f64, q: f64) -> f64 {
        ((q * x).ln_1p() / q).exp()
    }

    #[inline]
    pub fn sample(&self, rng: &mut Prng) -> u64 {
        if self.n <= 1 {
            return 0;
        }
        // Bounded rejection loop (expected < 1.3 iterations).
        for _ in 0..64 {
            let u = self.h_xm + rng.next_f64() * (self.h_x1 - self.h_xm);
            let x = Self::h_inv_static(u, self.q);
            let k = (x + 0.5).floor() as u64;
            if k < 1 || k > self.n {
                continue;
            }
            let kf = k as f64;
            if kf - x <= self.s_param || u >= self.h(kf + 0.5) - (kf).powf(self.q - 1.0) {
                return k - 1;
            }
        }
        0
    }
}
