/*
 * // Copyright (c) Radzivon Bartoshyk 6/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#![allow(clippy::explicit_counter_loop)]

use crate::thread_pool::ThreadPool;
use crate::{
    ColorSpace, EncodeError, Orientation, Primaries, RenderingIntent, TransferFunction, WhitePoint,
};

const K_NUM_RAW_SYMBOLS: usize = 19;
const K_NUM_LZ77: usize = 33;
const K_LZ77_MIN_LENGTH: usize = 7;
const KPAD: usize = 32;
const KCHUNK: usize = 8;
const NPX: usize = 320;
static GROUP_SIZE_OFFSET: [usize; 4] = [0, 1024, 17408, 4211712];
static TOC_BITS: [u32; 4] = [12, 16, 24, 32];

/// Color / display metadata for the fast-lossless encoders.
///
/// Bit depth is intentionally NOT here: [`encode_fast_lossless`] implies 8 bits,
/// and [`encode_fast_lossless_u16`] takes `bits` explicitly. Endianness is also
/// unnecessary, since the high-bit-depth entry consumes native `u16` samples.
#[derive(Debug, Clone)]
pub struct FlMeta {
    /// Whether color channels are premultiplied by alpha.
    pub alpha_premultiplied: bool,
    /// Image orientation (default [`Orientation::Normal`]).
    pub orientation: Orientation,
    pub white_point: WhitePoint,
    pub primaries: Primaries,
    pub transfer: TransferFunction,
    pub rendering_intent: RenderingIntent,
    /// Optional intrinsic (display) size hint as (width, height).
    pub intrinsic_size: Option<(usize, usize)>,
    /// Embedded ICC profile (compressed via `icc_codec`).
    pub icc: Option<Vec<u8>>,
    /// EXIF/TIFF metadata, embedded via an `Exif` container box. Setting this
    /// forces the output into the JXL container form. Raw TIFF bytes.
    pub exif: Option<Vec<u8>>,
    /// XMP packet, embedded unchanged via an uncompressed `xml ` container box.
    pub xmp: Option<Vec<u8>>,
    /// Worker-thread count (default: available parallelism). Output is
    /// byte-identical for every count; images of a single 256x256 group
    /// always encode on the calling thread.
    pub num_threads: usize,
}
impl Default for FlMeta {
    fn default() -> Self {
        Self {
            alpha_premultiplied: false,
            orientation: Orientation::Normal,
            white_point: WhitePoint::D65,
            primaries: Primaries::Bt709,
            transfer: TransferFunction::Srgb,
            rendering_intent: RenderingIntent::Relative,
            intrinsic_size: None,
            icc: None,
            exif: None,
            xmp: None,
            num_threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        }
    }
}
impl FlMeta {
    /// sRGB (the default).
    pub fn srgb() -> Self {
        Self::default()
    }
    /// HDR10-style: Rec.2100 primaries + PQ transfer (use with `encode_fast_lossless_u16`).
    pub fn rec2100_pq() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: TransferFunction::Smpte2084,
            ..Self::default()
        }
    }
    /// HLG HDR: Rec.2100 primaries + HLG transfer.
    pub fn rec2100_hlg() -> Self {
        Self {
            primaries: Primaries::Bt2020,
            transfer: TransferFunction::Hlg,
            ..Self::default()
        }
    }
    /// Linear-light, sRGB gamut.
    pub fn linear() -> Self {
        Self {
            transfer: TransferFunction::Linear,
            ..Self::default()
        }
    }
    /// Set the worker-thread count (see [`FlMeta::num_threads`]).
    pub fn with_num_threads(mut self, n: usize) -> Self {
        self.num_threads = n;
        self
    }
    /// Display-P3 (P3 primaries, sRGB transfer).
    pub fn display_p3() -> Self {
        Self {
            primaries: Primaries::Smpte431,
            ..Self::default()
        }
    }
}

#[inline]
fn store_le64(t: &mut [u8], d: u64) {
    t[..8].copy_from_slice(&d.to_le_bytes());
}
#[inline]
fn add_bits(c: u32, b: u64, buf: &mut [u8], bib: &mut usize, bb: &mut u64) -> usize {
    *bb |= b << *bib;
    *bib += c as usize;
    store_le64(buf, *bb);
    let by = *bib / 8;
    *bib -= by * 8;
    *bb >>= (by * 8) as u32;
    by
}
struct BitWriter {
    data: Vec<u8>,
    bytes_written: usize,
    bits_in_buffer: usize,
    buffer: u64,
}
impl BitWriter {
    fn allocate(mb: usize) -> Self {
        Self {
            data: vec![0u8; mb / 8 + 64],
            bytes_written: 0,
            bits_in_buffer: 0,
            buffer: 0,
        }
    }
    fn reset(&mut self, max_bits: usize) {
        let bytes = max_bits / 8 + 64;
        if self.data.len() < bytes {
            self.data.resize(bytes, 0);
        }
        self.bytes_written = 0;
        self.bits_in_buffer = 0;
        self.buffer = 0;
    }

    #[inline]
    fn write(&mut self, c: u32, b: u64) {
        let bw = self.bytes_written;
        let n = add_bits(
            c,
            b,
            &mut self.data[bw..],
            &mut self.bits_in_buffer,
            &mut self.buffer,
        );
        self.bytes_written += n;
    }
    fn zero_pad_to_byte(&mut self) {
        if self.bits_in_buffer != 0 {
            self.write(8 - self.bits_in_buffer as u32, 0);
        }
    }
}
fn enc_hyb000(v: u32) -> (u32, u32, u32) {
    if v == 0 {
        return (0, 0, 0);
    }
    let n = 31 - v.leading_zeros();
    (n + 1, n, v - (1 << n))
}
fn enc_hyb_lz77(v: u32) -> (u32, u32, u32) {
    let n = if v == 0 { 0 } else { 31 - v.leading_zeros() };
    if v < 16 {
        (v, 0, 0)
    } else {
        (16 + n - 4, n, v - (1 << n))
    }
}
const KMAXSYM: usize = if K_NUM_RAW_SYMBOLS + 1 < K_NUM_LZ77 {
    K_NUM_LZ77
} else {
    K_NUM_RAW_SYMBOLS + 1
};
fn bit_reverse(nb: usize, bits: u16) -> u16 {
    static N: [u16; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
    let r = (N[(bits & 0xF) as usize] << 12)
        | (N[((bits >> 4) & 0xF) as usize] << 8)
        | (N[((bits >> 8) & 0xF) as usize] << 4)
        | N[(bits >> 12) as usize];
    r >> (16 - nb)
}
fn canon(c1n: &[u8], c1b: &mut [u16], c2n: &[u8], c2b: &mut [u16]) {
    const KMAX: usize = 15;
    let mut cnt = [0u32; KMAX + 1];
    for &n in c1n {
        cnt[n as usize] += 1;
    }
    for &n in c2n {
        cnt[n as usize] += 1;
    }
    let mut next = [0u32; KMAX + 1];
    let mut code = 0u32;
    for i in 1..KMAX + 1 {
        code = (code + cnt[i - 1]) << 1;
        next[i] = code;
    }
    for (&n, bits) in c1n.iter().zip(&mut c1b[..c1n.len()]) {
        let n = n as usize;
        if n > 0 {
            *bits = bit_reverse(n, next[n] as u16);
            next[n] += 1;
        }
    }
    for (&n, bits) in c2n.iter().zip(&mut c2b[..c2n.len()]) {
        let n = n as usize;
        if n > 0 {
            *bits = bit_reverse(n, next[n] as u16);
            next[n] += 1;
        }
    }
}
fn ccl_nz_impl(f: &[u64], n: usize, prec: usize, mn: &[u8], mx: &[u8], nb: &mut [u8]) {
    let inf = u64::MAX / 4;
    let w = (1usize << prec) + 1;
    let mut d = vec![inf; w * (n + 1)];
    let id = |s: usize, o: usize| s * w + o;
    d[id(0, 0)] = 0;
    for s in 0..n {
        for bits in mn[s]..=mx[s] {
            let od = 1usize << (prec - bits as usize);
            let mut o = 0;
            while o + od <= (1usize << prec) {
                let cand = d[id(s, o)].saturating_add(f[s] * bits as u64);
                let t = id(s + 1, o + od);
                if cand < d[t] {
                    d[t] = cand;
                }
                o += 1;
            }
        }
    }
    let mut s = n;
    let mut o = 1usize << prec;
    while s > 0 {
        s -= 1;
        for bits in mn[s]..=mx[s] {
            let od = 1usize << (prec - bits as usize);
            if od <= o && d[id(s + 1, o)] == d[id(s, o - od)] + f[s] * bits as u64 {
                o -= od;
                nb[s] = bits;
                break;
            }
        }
    }
}
fn ccl_nz(f: &[u64], n: usize, mn: &mut [u8], mx: &[u8], nb: &mut [u8]) {
    let mut prec = 0usize;
    let mut sh = 255usize;
    for (min, &max) in mn[..n].iter_mut().zip(&mx[..n]) {
        if *min < 1 {
            *min = 1;
        }
        prec = prec.max(max as usize);
        sh = sh.min(*min as usize);
    }
    prec -= sh - 1;
    ccl_nz_impl(f, n, prec, mn, mx, nb);
}
fn ccl(f: &[u64], n: usize, mni: &[u8], mxi: &[u8], nb: &mut [u8]) {
    let mut cf = [0u64; KMAXSYM];
    let mut mn = [0u8; KMAXSYM];
    let mut mx = [0u8; KMAXSYM];
    let mut ni = 0;
    for i in 0..n {
        if f[i] != 0 {
            cf[ni] = f[i];
            mn[ni] = mni[i];
            mx[ni] = mxi[i];
            ni += 1;
        }
    }
    let mut numbits = [0u8; KMAXSYM];
    ccl_nz(&cf, ni, &mut mn, &mx, &mut numbits);
    ni = 0;
    for (bits, &freq) in nb[..n].iter_mut().zip(&f[..n]) {
        *bits = 0;
        if freq != 0 {
            *bits = numbits[ni];
            ni += 1;
        }
    }
}
struct PrefixCode {
    raw_nbits: [u8; 19],
    raw_bits: [u16; 19],
    lz77_nbits: [u8; 33],
    lz77_bits: [u16; 33],
    cache_nbits: [u8; 32],
    cache_bits: [u64; 32],
}
impl PrefixCode {
    fn new(rc: &[u64; 19], lc: &[u64; 33], mn: &[u8], mx: &[u8]) -> Self {
        let mut l1 = [0u64; 20];
        l1[..19].copy_from_slice(rc);
        let mut numraw = 19;
        while numraw > 0 && l1[numraw - 1] == 0 {
            numraw -= 1;
        }
        l1[numraw] = 0;
        for i in 0..33 {
            l1[numraw] += lc[i];
        }
        let mut l1n = [0u8; 20];
        ccl(&l1, numraw + 1, mn, mx, &mut l1n);
        let mut numlz = 33;
        while numlz > 0 && lc[numlz - 1] == 0 {
            numlz -= 1;
        }
        let ll = 15 - l1n[numraw];
        let minl = [0u8; 33];
        let maxl = [ll; 33];
        let mut l2n = [0u8; 33];
        ccl(lc, numlz, &minl, &maxl, &mut l2n);
        let mut raw_nbits = [0u8; 19];
        let mut raw_bits = [0u16; 19];
        let mut lz_nbits = [0u8; 33];
        let mut lz_bits = [0u16; 33];
        raw_nbits[..numraw].copy_from_slice(&l1n[..numraw]);
        for i in 0..numlz {
            lz_nbits[i] = if l2n[i] != 0 { l1n[numraw] + l2n[i] } else { 0 };
        }
        canon(
            &raw_nbits[..numraw],
            &mut raw_bits[..numraw],
            &lz_nbits,
            &mut lz_bits,
        );
        let mut cn = [0u8; 32];
        let mut cb = [0u64; 32];
        for count in 0..32 {
            let (t, nb, bits) = enc_hyb_lz77(count as u32);
            let t = t as usize;
            cn[count] = lz_nbits[t] + nb as u8 + raw_nbits[0];
            let mut wb = ((bits as u64) << lz_nbits[t]) | lz_bits[t] as u64;
            wb = (wb << raw_nbits[0]) | raw_bits[0] as u64;
            cb[count] = wb;
        }
        Self {
            raw_nbits,
            raw_bits,
            lz77_nbits: lz_nbits,
            lz77_bits: lz_bits,
            cache_nbits: cn,
            cache_bits: cb,
        }
    }
    fn write_to(&self, w: &mut BitWriter) {
        let mut clc = [0u64; 18];
        clc[17] = 3 + 2 * (K_NUM_LZ77 as u64 - 1);
        for &n in &self.raw_nbits {
            clc[n as usize] += 1;
        }
        for &n in &self.lz77_nbits {
            clc[n as usize] += 1;
        }
        let mut cln = [0u8; 18];
        let cmin = [0u8; 18];
        let cmax = [5u8; 18];
        ccl(&clc, 18, &cmin, &cmax, &mut cln);
        w.write(2, 0b00);
        let order = [
            1usize, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ];
        let clln = [2u32, 4, 3, 2, 2, 4];
        let cllb = [0u64, 7, 3, 2, 1, 15];
        let mut ncl = 18;
        while cln[order[ncl - 1]] == 0 {
            ncl -= 1;
        }
        for i in 0..ncl {
            let s = cln[order[i]] as usize;
            w.write(clln[s], cllb[s]);
        }
        let mut clb = [0u16; 18];
        let e: [u8; 0] = [];
        let mut eb: [u16; 0] = [];
        canon(&cln, &mut clb, &e, &mut eb);
        for &n in &self.raw_nbits {
            w.write(cln[n as usize] as u32, clb[n as usize] as u64);
        }
        let mut numlz = 33;
        while self.lz77_nbits[numlz - 1] == 0 {
            numlz -= 1;
        }
        w.write(cln[17] as u32, clb[17] as u64);
        w.write(3, 0b010);
        w.write(cln[17] as u32, clb[17] as u64);
        w.write(3, 0b000);
        w.write(cln[17] as u32, clb[17] as u64);
        w.write(3, 0b010);
        for i in 0..numlz {
            let n = self.lz77_nbits[i] as usize;
            w.write(cln[n] as u32, clb[n] as u64);
        }
    }
}

fn fill_color_planes<T: Copy + Into<i32>, const CHANNELS: usize>(
    img: &[[T; CHANNELS]],
    mut planes: [&mut [i32]; 3],
    alpha: &mut [i32],
) {
    use crate::lossless::rct_simd::forward_ycocg_in_place;

    const BLOCK: usize = 1024;
    // Keep the deinterleaved samples hot for the in-place transform.
    for (block, pixels) in img.chunks(BLOCK).enumerate() {
        let start = block * BLOCK;
        let range = start..start + pixels.len();
        let [r, g, b] = planes.each_mut().map(|p| &mut p[range.clone()]);
        for (((r, g), b), pixel) in r.iter_mut().zip(&mut *g).zip(&mut *b).zip(pixels) {
            (*r, *g, *b) = (pixel[0].into(), pixel[1].into(), pixel[2].into());
        }
        forward_ycocg_in_place([r, g, b]);
        if CHANNELS == 4 {
            for (a, pixel) in alpha[range].iter_mut().zip(pixels) {
                *a = pixel[3].into();
            }
        }
    }
}

/// Deinterleave (and YCoCg-transform) `img` into `planes`, which cover the
/// same pixels as `img`.
fn fill_planes<T: Copy + Into<i32>>(img: &[T], planes: &mut [&mut [i32]]) {
    match planes {
        [gray] => {
            for (value, &src) in gray.iter_mut().zip(img) {
                *value = src.into();
            }
        }
        [gray, alpha] => {
            for ((value, a), &[src, opacity]) in gray
                .iter_mut()
                .zip(alpha.iter_mut())
                .zip(img.as_chunks::<2>().0)
            {
                *value = src.into();
                *a = opacity.into();
            }
        }
        [r, g, b] => fill_color_planes(img.as_chunks::<3>().0, [r, g, b], &mut []),
        [r, g, b, alpha] => fill_color_planes(img.as_chunks::<4>().0, [r, g, b], alpha),
        _ => unreachable!(),
    }
}

fn fill_planes_u8(img: &[u8], planes: &mut [&mut [i32]]) {
    match planes {
        [r, g, b] => crate::lossless::rct_simd::rgb8_to_ycocg(img.as_chunks::<3>().0, [r, g, b]),
        _ => fill_planes(img, planes),
    }
}

/// Pixels per plane-building band: one 256x256 group's worth.
const PLANE_BAND: usize = 1 << 16;

/// Build `nb` planes of `n` pixels from interleaved `img`, filling disjoint
/// pixel bands on the pool.
fn build_planes<T: Copy + Sync>(
    pool: &ThreadPool,
    img: &[T],
    n: usize,
    nb: usize,
    fill: impl Fn(&[T], &mut [&mut [i32]]) + Sync,
) -> Vec<Vec<i32>> {
    // Zeroed allocations stay lazy, so the page faults land in the workers.
    let mut planes: Vec<Vec<i32>> = (0..nb).map(|_| vec![0i32; n]).collect();
    let mut chunks: Vec<_> = planes
        .iter_mut()
        .map(|p| p.chunks_mut(PLANE_BAND))
        .collect();
    let mut bands: Vec<Vec<&mut [i32]>> = (0..n.div_ceil(PLANE_BAND))
        .map(|_| chunks.iter_mut().map(|c| c.next().unwrap()).collect())
        .collect();
    pool.for_each_mut(&mut bands, |band, band_planes| {
        let start = band * PLANE_BAND * nb;
        let len = band_planes[0].len() * nb;
        fill(&img[start..start + len], band_planes);
    });
    drop(bands);
    planes
}
#[inline]
fn pack_signed(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

trait Sink {
    fn chunk(&mut self, run: usize, res: &[u32; 8], skip: usize, n: usize);
    fn finalize(&mut self, run: usize);
}
struct Collector<'a> {
    raw: &'a mut [u64; 19],
    lz: &'a mut [u64; 33],
}
impl<'a> Collector<'a> {
    fn rle(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        self.raw[0] += 1;
        let c = count - (K_LZ77_MIN_LENGTH + 1);
        let (t, _, _) = enc_hyb_lz77(c as u32);
        self.lz[t as usize] += 1;
    }
}
impl<'a> Sink for Collector<'a> {
    fn chunk(&mut self, run: usize, res: &[u32; 8], skip: usize, n: usize) {
        self.rle(run);
        for ix in skip..n {
            let (t, _, _) = enc_hyb000(res[ix]);
            self.raw[t as usize] += 1;
        }
    }
    fn finalize(&mut self, _: usize) {}
}
struct Encoder<'a> {
    code: &'a PrefixCode,
    out: &'a mut BitWriter,
}
impl<'a> Encoder<'a> {
    fn rle(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let c = count - (K_LZ77_MIN_LENGTH + 1);
        if c < 32 {
            self.out
                .write(self.code.cache_nbits[c] as u32, self.code.cache_bits[c]);
        } else {
            let (t, nb, bits) = enc_hyb_lz77(c as u32);
            let t = t as usize;
            let mut wb = ((bits as u64) << self.code.lz77_nbits[t]) | self.code.lz77_bits[t] as u64;
            wb = (wb << self.code.raw_nbits[0]) | self.code.raw_bits[0] as u64;
            self.out.write(
                self.code.lz77_nbits[t] as u32 + nb + self.code.raw_nbits[0] as u32,
                wb,
            );
        }
    }
}
impl<'a> Sink for Encoder<'a> {
    fn chunk(&mut self, run: usize, res: &[u32; 8], skip: usize, n: usize) {
        self.rle(run);
        for ix in skip..n {
            let (t, nb, bits) = enc_hyb000(res[ix]);
            let t = t as usize;
            self.out.write(
                self.code.raw_nbits[t] as u32 + nb,
                self.code.raw_bits[t] as u64 | (bits as u64) << self.code.raw_nbits[t],
            );
        }
    }
    fn finalize(&mut self, run: usize) {
        self.rle(run);
    }
}
struct PlaneScratch {
    cur: [i32; NPX],
    prev: [i32; NPX],
    residuals: [u32; NPX],
    gradient: crate::lossless::GradPackInteriorFn,
}

impl PlaneScratch {
    fn new() -> Self {
        Self {
            cur: [0; NPX],
            prev: [0; NPX],
            residuals: [0; NPX],
            gradient: crate::lossless::selected_grad_pack_interior_fn(),
        }
    }
}

#[inline]
fn process_chunk(sink: &mut impl Sink, run: &mut usize, res: &[u32; 8], n: usize) {
    let ps = res[..n].iter().take_while(|&&p| p == 0).count();
    let km = K_LZ77_MIN_LENGTH;
    if ps == n && (*run > 0 || ps > km) {
        *run += ps;
    } else if ps + *run > km {
        sink.chunk(*run + ps, res, ps, n);
        *run = 0;
    } else {
        sink.chunk(0, res, 0, n);
    }
}

fn process_plane(
    sink: &mut impl Sink,
    plane: &[i32],
    pstride: usize,
    x0: usize,
    y0: usize,
    xs: usize,
    yskip: usize,
    ys: usize,
    scratch: &mut PlaneScratch,
) {
    scratch.cur.fill(0);
    scratch.prev.fill(0);
    let PlaneScratch {
        cur,
        prev,
        residuals,
        gradient,
    } = scratch;
    let (mut cur, mut prev) = (cur, prev);
    let mut run = 0usize;
    for y in 0..ys {
        std::mem::swap(&mut cur, &mut prev);
        let start = (y0 + y) * pstride + x0;
        cur[KPAD..KPAD + xs].copy_from_slice(&plane[start..start + xs]);
        cur[KPAD - 1] = if y > 0 { prev[KPAD] } else { 0 };
        if y > 0 {
            prev[KPAD - 1] = prev[KPAD];
        }
        if y < yskip {
            continue;
        }
        if y == 0 {
            for x in 0..xs {
                residuals[1 + x] = pack_signed(cur[KPAD + x].wrapping_sub(cur[KPAD + x - 1]));
            }
        } else {
            // The shared SIMD kernel starts at index 1. Include the padded
            // west sample so index 1 represents this group's first pixel.
            gradient(
                &cur[KPAD - 1..KPAD + xs],
                &prev[KPAD - 1..KPAD + xs],
                &mut residuals[..xs + 1],
                xs + 1,
            );
        }
        for x in (0..xs).step_by(KCHUNK) {
            let res = residuals[1 + x..1 + x + KCHUNK].try_into().unwrap();
            process_chunk(sink, &mut run, res, KCHUNK.min(xs - x));
        }
    }
    sink.finalize(run);
}
fn toc_bucket(gs: usize) -> usize {
    let mut b = 0;
    while b < 3 && gs >= GROUP_SIZE_OFFSET[b + 1] {
        b += 1;
    }
    b
}
fn wsz(o: &mut BitWriter, size: usize) {
    let s = (size - 1) as u64;
    if s < (1 << 9) {
        o.write(2, 0);
        o.write(9, s);
    } else if s < (1 << 13) {
        o.write(2, 1);
        o.write(13, s);
    } else if s < (1 << 18) {
        o.write(2, 2);
        o.write(18, s);
    } else {
        o.write(2, 3);
        o.write(30, s);
    }
}
fn dc_global_common(_single: bool, _w: usize, _h: usize, code: &[PrefixCode], o: &mut BitWriter) {
    o.write(1, 1);
    o.write(1, 1);
    o.write(1, 0);
    o.write(1, 1);
    o.write(2, 0);
    o.write(1, 1);
    o.write(4, 0);
    o.write(6, 0b100011);
    o.write(2, 1);
    o.write(2, 3);
    o.write(2, 0);
    o.write(2, 1);
    o.write(2, 2);
    o.write(2, 3);
    o.write(1, 0);
    let sb = [0b00u64, 0b10, 0b001, 0b101, 0b0011, 0b0111];
    let sn = [2u32, 2, 3, 3, 4, 4];
    for &v in &[
        1usize, 2, 1, 4, 1, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0, 0, 5, 0, 0, 0,
    ] {
        o.write(sn[v], sb[v]);
    }
    o.write(1, 1);
    o.write(2, 0);
    o.write(4, 0b1010);
    o.write(4, 4);
    o.write(3, 0);
    o.write(3, 0);
    o.write(1, 1);
    o.write(2, 3);
    o.write(3, 4);
    o.write(3, 3);
    o.write(3, 2);
    o.write(3, 1);
    o.write(3, 0);
    o.write(1, 1);
    o.write(4, 0);
    for _ in 0..4 {
        o.write(4, 0);
    }
    o.write(5, 0b00001);
    for _ in 0..4 {
        o.write(1, 1);
        o.write(4, 8);
        o.write(8, 256);
    }
    o.write(2, 1);
    o.write(2, 0);
    o.write(1, 1);
    for i in 0..4 {
        code[i].write_to(o);
    }
    o.write(1, 1);
    o.write(1, 1);
}
fn write_enum(o: &mut BitWriter, v: u32) {
    if v == 0 {
        o.write(2, 0);
    } else if v == 1 {
        o.write(2, 1);
    } else if v <= 17 {
        o.write(2, 2);
        o.write(4, (v - 2) as u64);
    } else {
        o.write(2, 3);
        o.write(6, (v - 18) as u64);
    }
}
fn write_bits_per_sample(o: &mut BitWriter, bits: u32) {
    match bits {
        8 => o.write(2, 0),
        10 => o.write(2, 1),
        12 => o.write(2, 2),
        b => {
            o.write(2, 3);
            o.write(6, (b - 1) as u64);
        }
    }
}
fn append_icc_stream(
    o: &mut BitWriter,
    icc: &[u8],
    scratch: &mut crate::coder_scratch::CoderScratch,
) {
    let mut tmp = crate::bit_writer::BitWriter::new();
    crate::icc_codec::write_icc_stream(icc, &mut scratch.huffman_pool, &mut tmp);
    let nbits = tmp.bits_written(); // exact bit count, captured before padding
    tmp.zero_pad_to_byte(); // into_bytes() requires byte alignment
    let bytes = tmp.into_bytes(); // ceil(nbits/8) bytes; pad bits are in the high bits of the last byte
    let full = nbits / 8;
    for &byte in &bytes[..full] {
        o.write(8, byte as u64);
    }
    let rem = nbits % 8;
    if rem != 0 {
        // copy only the `rem` real bits; the zero-pad bits above them are discarded
        o.write(rem as u32, (bytes[full] as u64) & ((1u64 << rem) - 1));
    }
}

fn write_color(o: &mut BitWriter, cs: ColorSpace, m: &FlMeta) {
    o.write(1, 0); // color_encoding all_default = 0
    if m.icc.is_some() {
        o.write(1, 1); // want_icc = 1
        write_enum(o, cs as u32); // color_space (still present)
        return; // white_point/primaries/transfer/intent are gated on !want_icc
    }
    o.write(1, 0); // want_icc = 0
    write_enum(o, cs as u32); // color_space (Rgb=0, Gray=1; matches JXL enum)
    write_enum(o, m.white_point as u32); // white_point
    if cs != ColorSpace::Gray {
        write_enum(o, m.primaries as u32);
    } // primaries (cond color_space != Grey)
    o.write(1, 0); // transfer fn: have_gamma = 0
    write_enum(o, m.transfer as u32); // transfer function enum
    write_enum(o, m.rendering_intent as u32); // rendering_intent
}
/// Image header + frame header + TOC permutation flag, byte-aligned.
/// The TOC sizes follow as a separate chunk in streamed output, so they
/// are written by [`write_toc_sizes`], not here.
fn prepare_header_prefix(
    o: &mut BitWriter,
    w: usize,
    h: usize,
    nb: usize,
    cs: ColorSpace,
    bits: u32,
    m: &FlMeta,
    scratch: &mut crate::coder_scratch::CoderScratch,
) {
    let have_alpha = nb == 2 || nb == 4;
    // HDR transfers declare libjxl's default peak (PQ 10 000, HLG 1000 nits)
    // in the tone-mapping bundle, which lives under extra_fields.
    let intensity_target = match m.icc {
        None => crate::color::default_intensity_target(m.transfer),
        Some(_) => None,
    };
    let extra_fields = m.orientation != Orientation::Normal
        || m.intrinsic_size.is_some()
        || intensity_target.is_some();
    o.write(16, 0x0AFF);
    o.write(1, 0);
    wsz(o, h);
    o.write(3, 0);
    wsz(o, w);
    o.write(1, 0); // ImageMetadata all_default = 0
    if extra_fields {
        o.write(1, 1); // extra_fields = 1
        o.write(3, m.orientation.to_u3()); // orientation = 1 + u(3)
        if let Some((iw, ih)) = m.intrinsic_size {
            o.write(1, 1); // have_intr_size
            o.write(1, 0);
            wsz(o, ih);
            o.write(3, 0);
            wsz(o, iw); // intrinsic SizeHeader
        } else {
            o.write(1, 0);
        }
        o.write(1, 0); // have_preview
        o.write(1, 0); // have_animation
    } else {
        o.write(1, 0);
    } // extra_fields = 0
    o.write(1, 0); // bit_depth.floating_point_sample = 0
    write_bits_per_sample(o, bits);
    o.write(1, if bits <= 14 { 1 } else { 0 }); // modular_16bit_buffers
    if have_alpha {
        o.write(2, 0b01); // num_extra = 1
        if bits == 8 && !m.alpha_premultiplied {
            o.write(1, 1); // ExtraChannelInfo all_default (8-bit alpha)
        } else {
            o.write(1, 0); // not all_default
            write_enum(o, 0); // type = kAlpha
            o.write(1, 0); // alpha bit_depth float_sample = 0
            write_bits_per_sample(o, bits);
            o.write(2, 0); // dim_shift = 0
            o.write(2, 0); // name length = 0
            o.write(1, m.alpha_premultiplied as u64); // alpha_associated
        }
    } else {
        o.write(2, 0);
    } // num_extra = 0
    o.write(1, 0); // xyb_encoded = 0
    write_color(o, cs, m);
    if extra_fields {
        match intensity_target {
            Some(nits) => {
                o.write(1, 0); // tone_mapping all_default = 0
                o.write(16, crate::util::f32_to_f16_bits(nits) as u64); // intensity_target
                o.write(16, 0); // min_nits = 0
                o.write(1, 0); // relative_to_max_display = false
                o.write(16, 0); // linear_below = 0
            }
            None => o.write(1, 1), // tone_mapping all_default
        }
    } // tone_mapping (cond extra_fields)
    o.write(2, 0); // extensions = 0
    o.write(1, 1); // default_m = 1
    if let Some(icc) = &m.icc {
        append_icc_stream(o, icc, scratch); // ICC stream after CustomTransformData, before pad
    }
    o.zero_pad_to_byte();
    // ---- frame header + TOC (bit-depth/color independent) ----
    o.write(1, 0);
    o.write(2, 0);
    o.write(1, 1);
    o.write(2, 0);
    o.write(1, 0);
    o.write(2, 0);
    if have_alpha {
        o.write(2, 0);
    }
    o.write(2, 0b01);
    o.write(2, 0);
    o.write(1, 0);
    o.write(2, 0);
    if have_alpha {
        o.write(2, 0);
    }
    o.write(1, 1);
    o.write(2, 0);
    o.write(1, 0);
    o.write(1, 0);
    o.write(2, 0);
    o.write(2, 0);
    o.write(2, 0);
    o.write(1, 0);
    o.zero_pad_to_byte();
}

/// TOC section sizes, byte-aligned at both ends by construction (the
/// prefix ends byte-aligned; this pads after the last entry).
fn write_toc_sizes(o: &mut BitWriter, gsizes: &[usize]) {
    for &gs in gsizes {
        let b = toc_bucket(gs);
        o.write(2, b as u64);
        o.write(TOC_BITS[b] - 2, (gs - GROUP_SIZE_OFFSET[b]) as u64);
    }
    o.zero_pad_to_byte();
}

fn prepare_header(
    o: &mut BitWriter,
    w: usize,
    h: usize,
    nb: usize,
    cs: ColorSpace,
    bits: u32,
    m: &FlMeta,
    gsizes: &[usize],
    scratch: &mut crate::coder_scratch::CoderScratch,
) {
    prepare_header_prefix(o, w, h, nb, cs, bits, m, scratch);
    write_toc_sizes(o, gsizes);
}
fn bd_limits(bits: u32, ycocg: bool) -> (usize, [u8; 20], [u8; 20]) {
    let ns = (bits as usize + if ycocg { 3 } else { 2 }).min(19);
    let mn = [0u8; 20];
    let mut mx = [0u8; 20];
    if bits <= 8 {
        for i in 0..20 {
            mx[i] = 7;
        }
        mx[11] = 10;
    } else if bits <= 13 {
        for i in 0..20 {
            mx[i] = 8;
        }
        mx[16] = 10;
    } else if bits == 14 {
        for i in 0..20 {
            mx[i] = 7;
        }
        mx[15] = 8;
        mx[16] = 8;
        mx[17] = 10;
    } else {
        for i in 0..20 {
            mx[i] = 7;
        }
        for i in 13..19 {
            mx[i] = 8;
        }
        mx[19] = 10;
    }
    (ns, mn, mx)
}
type CodeCounts = ([[u64; 19]; 4], [[u64; 33]; 4]);

/// Sampled symbol counts for one 256x256 group. `planes` rows start at
/// image row `plane_y0` (0 for whole-image planes, the band top for band
/// planes); the sampled rows are the same either way, so banded and
/// whole-image code building produce identical codes.
fn count_group(
    planes: &[Vec<i32>],
    w: usize,
    h: usize,
    nb: usize,
    x0: usize,
    y0: usize,
    plane_y0: usize,
) -> CodeCounts {
    let effort = 2;
    let mut rc = [[0u64; 19]; 4];
    let mut lc = [[0u64; 33]; 4];
    let xs = (w - x0).min(256);
    let ys = (h - y0).min(256);
    let num_rows = 2 * effort * ys / 256;
    let y_begin = ((ys as isize - num_rows as isize).max(0) as usize) / 2;
    let y_count = num_rows.min(ys.saturating_sub(y_begin + 1));
    let x_max = xs / 8 * 8;
    if y_count > 0 && x_max > 0 {
        let mut row_scratch = PlaneScratch::new();
        for c in 0..nb {
            let mut coll = Collector {
                raw: &mut rc[c],
                lz: &mut lc[c],
            };
            process_plane(
                &mut coll,
                &planes[c],
                w,
                x0,
                y0 - plane_y0 + y_begin,
                x_max,
                1,
                1 + y_count,
                &mut row_scratch,
            );
        }
    }
    (rc, lc)
}

fn codes_from_counts(
    mut rc: [[u64; 19]; 4],
    mut lc: [[u64; 33]; 4],
    nb: usize,
    bits: u32,
) -> Vec<PrefixCode> {
    let (num_symbols, mn, mx) = bd_limits(bits, nb > 2);
    let mut base_raw = [
        3843u64, 852, 1270, 1214, 1014, 727, 481, 300, 159, 51, 5, 1, 1, 1, 1, 1, 1, 1, 1,
    ];
    for i in num_symbols..19 {
        base_raw[i] = 0;
    }
    for ci in 0..4 {
        for i in 0..19 {
            rc[ci][i] = (rc[ci][i] << 8) + base_raw[i];
        }
    }
    let base_lz = [
        29u64, 27, 25, 23, 21, 21, 19, 18, 21, 17, 16, 15, 15, 14, 13, 13, 137, 98, 61, 34, 1, 1,
        1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    ];
    for ci in 0..4 {
        for i in 0..33 {
            lc[ci][i] = (lc[ci][i] << 8) + base_lz[i];
        }
    }
    (0..4)
        .map(|i| PrefixCode::new(&rc[i], &lc[i], &mn, &mx))
        .collect()
}

fn build_codes(
    pool: &ThreadPool,
    planes: &[Vec<i32>],
    w: usize,
    h: usize,
    nb: usize,
    ngx: usize,
    ngy: usize,
    bits: u32,
) -> Vec<PrefixCode> {
    // Integer counts sum in any order, so per-group partials keep the codes
    // independent of the thread count.
    let partial = pool.map(ngx * ngy, |g| {
        count_group(planes, w, h, nb, (g % ngx) * 256, (g / ngx) * 256, 0)
    });
    let mut rc = [[0u64; 19]; 4];
    let mut lc = [[0u64; 33]; 4];
    for (grc, glc) in &partial {
        add_counts(&mut rc, &mut lc, grc, glc);
    }
    codes_from_counts(rc, lc, nb, bits)
}

fn add_counts(
    rc: &mut [[u64; 19]; 4],
    lc: &mut [[u64; 33]; 4],
    grc: &[[u64; 19]; 4],
    glc: &[[u64; 33]; 4],
) {
    for c in 0..4 {
        for (sum, v) in rc[c].iter_mut().zip(&grc[c]) {
            *sum += v;
        }
        for (sum, v) in lc[c].iter_mut().zip(&glc[c]) {
            *sum += v;
        }
    }
}

/// Number of color channels for the supported color spaces.
/// `Gray` -> 1, `Rgb` -> 3; `Xyb`/`Unknown` are not supported by this path.
fn color_channels(cs: ColorSpace) -> Result<usize, EncodeError> {
    match cs {
        ColorSpace::Gray => Ok(1),
        ColorSpace::Rgb => Ok(3),
        other => Err(EncodeError::UnsupportedColorSpace(other)),
    }
}

/// Shared validation. Returns the sample count (`w * h * nb`) on success.
fn validate(w: usize, h: usize, nb: usize, _meta: &FlMeta) -> Result<usize, EncodeError> {
    if w == 0 || h == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if !(1..=4).contains(&nb) {
        return Err(EncodeError::BadChannelCount(nb));
    }
    const MAX_DIM: usize = 1 << 30; // JXL spec per-axis limit
    if w > MAX_DIM || h > MAX_DIM {
        return Err(EncodeError::DimensionTooLarge {
            width: w,
            height: h,
        });
    }
    let npix = w.checked_mul(h).ok_or(EncodeError::SizeOverflow)?;
    npix.checked_mul(nb).ok_or(EncodeError::SizeOverflow)
}

/// Encode an 8-bit image.
/// Wrap the bare codestream in a JXL container when EXIF or XMP metadata must
/// be carried; otherwise return it untouched.
fn finalize_fl(
    codestream: Vec<u8>,
    bits: u32,
    alpha: bool,
    meta: &FlMeta,
) -> Result<Vec<u8>, EncodeError> {
    if meta.exif.is_some() || meta.xmp.is_some() {
        let alpha_bits = if alpha { bits } else { 0 };
        let need_l10 = crate::encode_image::needs_level_10(bits, true, alpha_bits);
        crate::encode_image::wrap_jxl_container(
            codestream,
            if need_l10 { 10 } else { 5 },
            meta.exif.as_deref(),
            meta.xmp.as_deref(),
            None,
            None,
        )
    } else {
        Ok(codestream)
    }
}

pub fn encode_fast_lossless(
    img: &[u8],
    w: usize,
    h: usize,
    color_space: ColorSpace,
    alpha: bool,
    meta: &FlMeta,
) -> Result<Vec<u8>, EncodeError> {
    let nb = color_channels(color_space)? + alpha as usize;
    let nsamp = validate(w, h, nb, meta)?;
    if img.len() != nsamp {
        return Err(EncodeError::InputLength {
            expected: nsamp,
            got: img.len(),
        });
    }
    let pool = fl_pool(w, h, meta);
    finalize_fl(
        encode_planes(
            &pool,
            &build_planes(&pool, img, w * h, nb, fill_planes_u8),
            w,
            h,
            nb,
            color_space,
            8,
            meta,
        ),
        8,
        alpha,
        meta,
    )
}

/// Encode a high-bit-depth image (9..=16 bits).
pub fn encode_fast_lossless_u16(
    img: &[u16],
    w: usize,
    h: usize,
    color_space: ColorSpace,
    alpha: bool,
    bits: u32,
    meta: &FlMeta,
) -> Result<Vec<u8>, EncodeError> {
    if !(9..=16).contains(&bits) {
        return Err(EncodeError::BadBitDepth(bits));
    }
    let nb = color_channels(color_space)? + alpha as usize;
    let nsamp = validate(w, h, nb, meta)?;
    if img.len() != nsamp {
        return Err(EncodeError::InputLength {
            expected: nsamp,
            got: img.len(),
        });
    }
    let pool = fl_pool(w, h, meta);
    finalize_fl(
        encode_planes(
            &pool,
            &build_planes(&pool, img, w * h, nb, fill_planes::<u16>),
            w,
            h,
            nb,
            color_space,
            bits,
            meta,
        ),
        bits,
        alpha,
        meta,
    )
}

/// One worker per 256x256 group at most: a single-group image is one
/// bitstream and stays on the calling thread.
fn fl_pool(w: usize, h: usize, meta: &FlMeta) -> ThreadPool {
    let groups = w.div_ceil(256) * h.div_ceil(256);
    let threads = if groups == 1 {
        1
    } else {
        meta.num_threads.clamp(1, groups)
    };
    ThreadPool::new_lossless(threads)
}

// ---- Chunked (band-streamed) fast-lossless encoding ----
//
// Output is a JXL container whose codestream is carried in `jxlp` boxes,
// one per chunk, in counter order: chunk 0 = image/frame header,
// chunk 1 = TOC sizes, chunks 2.. = sections in codestream order.
// Decoders require physical counter order, and the TOC needs every
// section size before the first section, so encoding runs three band
// passes over the caller-owned input: code sampling, section sizing
// (encode and discard), then emission. The reassembled codestream is
// byte-identical to the one-shot encoder's: code sampling visits the
// same rows per group, it just builds band planes instead of
// whole-image planes, so peak memory is bounded by one band of planes
// plus one band of finished sections instead of the whole image. The
// price is roughly 2x group-coding work versus one-shot.

fn io_err(e: std::io::Error) -> EncodeError {
    EncodeError::Io(e.to_string())
}

fn write_box<W: std::io::Write>(
    out: &mut W,
    kind: &[u8; 4],
    contents: &[u8],
) -> Result<(), EncodeError> {
    let size = 8u64 + contents.len() as u64;
    if size <= u32::MAX as u64 {
        out.write_all(&(size as u32).to_be_bytes())
            .map_err(io_err)?;
        out.write_all(kind).map_err(io_err)?;
    } else {
        out.write_all(&1u32.to_be_bytes()).map_err(io_err)?;
        out.write_all(kind).map_err(io_err)?;
        out.write_all(&(size + 8).to_be_bytes()).map_err(io_err)?;
    }
    out.write_all(contents).map_err(io_err)
}

fn write_jxlp<W: std::io::Write>(
    out: &mut W,
    counter: u32,
    last: bool,
    payload: &[u8],
) -> Result<(), EncodeError> {
    let size = 8u64 + 4 + payload.len() as u64;
    if size <= u32::MAX as u64 {
        out.write_all(&(size as u32).to_be_bytes())
            .map_err(io_err)?;
        out.write_all(b"jxlp").map_err(io_err)?;
    } else {
        out.write_all(&1u32.to_be_bytes()).map_err(io_err)?;
        out.write_all(b"jxlp").map_err(io_err)?;
        out.write_all(&(size + 8).to_be_bytes()).map_err(io_err)?;
    }
    let counter = counter | if last { 0x8000_0000 } else { 0 };
    out.write_all(&counter.to_be_bytes()).map_err(io_err)?;
    out.write_all(payload).map_err(io_err)
}

fn write_container_preamble<W: std::io::Write>(out: &mut W, level: u8) -> Result<(), EncodeError> {
    // JXL signature box, ftyp box, jxll level box (as in wrap_jxl_container).
    out.write_all(&[
        0, 0, 0, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
    ])
    .map_err(io_err)?;
    out.write_all(&[
        0, 0, 0, 0x14, b'f', b't', b'y', b'p', b'j', b'x', b'l', b' ', 0, 0, 0, 0, b'j', b'x',
        b'l', b' ',
    ])
    .map_err(io_err)?;
    out.write_all(&[0, 0, 0, 0x09, b'j', b'x', b'l', b'l', level])
        .map_err(io_err)
}

fn write_metadata_boxes<W: std::io::Write>(out: &mut W, meta: &FlMeta) -> Result<(), EncodeError> {
    if let Some(exif) = &meta.exif {
        let mut contents = Vec::with_capacity(4 + exif.len());
        contents.extend_from_slice(&0u32.to_be_bytes()); // TIFF-header offset = 0
        contents.extend_from_slice(exif);
        write_box(out, b"Exif", &contents)?;
    }
    if let Some(xmp) = &meta.xmp {
        write_box(out, b"xml ", xmp)?;
    }
    Ok(())
}

/// Planes for image rows `band_y..band_y + band_h` only.
fn build_band_planes<T: Copy + Sync>(
    pool: &ThreadPool,
    img: &[T],
    w: usize,
    nb: usize,
    band_y: usize,
    band_h: usize,
    fill: impl Fn(&[T], &mut [&mut [i32]]) + Sync,
) -> Vec<Vec<i32>> {
    let start = band_y * w * nb;
    build_planes(
        pool,
        &img[start..start + band_h * w * nb],
        w * band_h,
        nb,
        fill,
    )
}

/// Encode one AC group section. `planes` rows start at image row
/// `plane_y0`; `y0` is the group's image row.
#[allow(clippy::too_many_arguments)]
fn encode_ac_group(
    hcode: &[PrefixCode],
    planes: &[Vec<i32>],
    w: usize,
    h: usize,
    nb: usize,
    x0: usize,
    y0: usize,
    plane_y0: usize,
    gw: &mut BitWriter,
) -> Vec<u8> {
    let xs = (w - x0).min(256);
    let ys = (h - y0).min(256);
    let mut row_scratch = PlaneScratch::new();
    gw.reset(xs * ys * nb * 40 + 100000);
    gw.write(1, 1);
    gw.write(1, 1);
    gw.write(2, 0b00);
    for c in 0..nb {
        let mut enc = Encoder {
            code: &hcode[c],
            out: gw,
        };
        process_plane(
            &mut enc,
            &planes[c],
            w,
            x0,
            y0 - plane_y0,
            xs,
            0,
            ys,
            &mut row_scratch,
        );
    }
    gw.zero_pad_to_byte();
    gw.data[..gw.bytes_written].to_vec()
}

#[allow(clippy::too_many_arguments)]
fn encode_chunked<T: Copy + Sync, W: std::io::Write>(
    pool: &ThreadPool,
    img: &[T],
    w: usize,
    h: usize,
    nb: usize,
    cs: ColorSpace,
    bits: u32,
    alpha: bool,
    meta: &FlMeta,
    band_rows: usize,
    fill: impl Fn(&[T], &mut [&mut [i32]]) + Sync + Copy,
    out: &mut W,
) -> Result<(), EncodeError> {
    if band_rows == 0 {
        return Err(EncodeError::Unsupported("band_rows must be non-zero"));
    }
    // Bands align to AC-group rows so no group straddles a band.
    let band_rows = band_rows.div_ceil(256) * 256;
    let ngx = w.div_ceil(256);
    let ngy = h.div_ceil(256);
    let onegroup = ngx == 1 && ngy == 1;
    let ndg = w.div_ceil(2048) * h.div_ceil(2048);
    let num_ac = ngx * ngy;
    let bands: Vec<(usize, usize)> = (0..h)
        .step_by(band_rows)
        .map(|y| (y, band_rows.min(h - y)))
        .collect();

    // Sampling pass: same sampled rows per group as the one-shot encoder,
    // counted band by band, so the prefix codes (and therefore the whole
    // codestream) are identical.
    let mut rc = [[0u64; 19]; 4];
    let mut lc = [[0u64; 33]; 4];
    for &(band_y, band_h) in &bands {
        let planes = build_band_planes(pool, img, w, nb, band_y, band_h, fill);
        let gy0 = band_y / 256;
        let gy1 = (band_y + band_h).div_ceil(256);
        let partial = pool.map(ngx * (gy1 - gy0), |g| {
            count_group(
                &planes,
                w,
                h,
                nb,
                (g % ngx) * 256,
                (gy0 + g / ngx) * 256,
                band_y,
            )
        });
        for (grc, glc) in &partial {
            add_counts(&mut rc, &mut lc, grc, glc);
        }
    }
    let hcode = codes_from_counts(rc, lc, nb, bits);

    let alpha_bits = if alpha { bits } else { 0 };
    let level = if crate::encode_image::needs_level_10(bits, true, alpha_bits) {
        10
    } else {
        5
    };
    write_container_preamble(out, level)?;

    let mut scratch = Box::new(crate::coder_scratch::CoderScratch::lossless());
    let mut hdr = BitWriter::allocate(4000);
    prepare_header_prefix(&mut hdr, w, h, nb, cs, bits, meta, &mut scratch);
    write_jxlp(out, 0, false, &hdr.data[..hdr.bytes_written])?;

    // LfGlobal section; for a single-group image it also carries the
    // channel data and is the frame's only section.
    let mut lfg = BitWriter::allocate(100000 + if onegroup { w * h * 32 * nb } else { 0 });
    dc_global_common(onegroup, w, h, &hcode, &mut lfg);
    if nb > 2 {
        lfg.write(2, 0b01);
        lfg.write(2, 0b00);
        lfg.write(5, 0b00000);
        lfg.write(2, 0b00);
    } else {
        lfg.write(2, 0b00);
    }
    if onegroup {
        let planes = build_band_planes(pool, img, w, nb, 0, h, fill);
        for c in 0..nb {
            let mut enc = Encoder {
                code: &hcode[c],
                out: &mut lfg,
            };
            process_plane(
                &mut enc,
                &planes[c],
                w,
                0,
                0,
                w,
                0,
                h,
                &mut PlaneScratch::new(),
            );
        }
        let gsize = (lfg.bytes_written * 8 + lfg.bits_in_buffer).div_ceil(8);
        let mut section = lfg.data[..lfg.bytes_written].to_vec();
        if lfg.bits_in_buffer > 0 {
            section.push((lfg.buffer & 0xFF) as u8);
        }
        debug_assert_eq!(section.len(), gsize);
        let mut toc = BitWriter::allocate(64);
        write_toc_sizes(&mut toc, &[gsize]);
        write_jxlp(out, 1, false, &toc.data[..toc.bytes_written])?;
        write_jxlp(out, 2, true, &section)?;
        write_metadata_boxes(out, meta)?;
        return out.flush().map_err(io_err);
    }
    lfg.zero_pad_to_byte();
    let num_groups = 2 + ndg + num_ac;
    let mut gsizes = vec![0usize; num_groups];
    gsizes[0] = lfg.bytes_written;

    // Sizing pass: encode every group and discard the bytes, so the TOC
    // (chunk 1) can precede the sections it describes.
    let writers = std::sync::Mutex::new(Vec::<BitWriter>::new());
    for &(band_y, band_h) in &bands {
        let planes = build_band_planes(pool, img, w, nb, band_y, band_h, fill);
        let gy0 = band_y / 256;
        let gy1 = (band_y + band_h).div_ceil(256);
        let sizes = pool.map(ngx * (gy1 - gy0), |g| {
            let mut gw = writers
                .lock()
                .unwrap()
                .pop()
                .unwrap_or_else(|| BitWriter::allocate(0));
            let section = encode_ac_group(
                &hcode,
                &planes,
                w,
                h,
                nb,
                (g % ngx) * 256,
                (gy0 + g / ngx) * 256,
                band_y,
                &mut gw,
            );
            writers.lock().unwrap().push(gw);
            section.len()
        });
        gsizes[2 + ndg + gy0 * ngx..2 + ndg + gy1 * ngx].copy_from_slice(&sizes);
    }

    let mut toc = BitWriter::allocate(64 + num_groups * 40);
    write_toc_sizes(&mut toc, &gsizes);
    write_jxlp(out, 1, false, &toc.data[..toc.bytes_written])?;
    write_jxlp(out, 2, false, &lfg.data[..lfg.bytes_written])?;
    drop(lfg);

    // AC group sections, one band at a time. Counters follow codestream
    // order (2 = LfGlobal, then AC groups; the zero-size DC-group and
    // HfGlobal TOC entries carry no bytes and get no chunk). The last
    // AC section is the codestream's last chunk.
    let mut counter = 3u32;
    for &(band_y, band_h) in &bands {
        let planes = build_band_planes(pool, img, w, nb, band_y, band_h, fill);
        let gy0 = band_y / 256;
        let gy1 = (band_y + band_h).div_ceil(256);
        let sections = pool.map(ngx * (gy1 - gy0), |g| {
            let mut gw = writers
                .lock()
                .unwrap()
                .pop()
                .unwrap_or_else(|| BitWriter::allocate(0));
            let section = encode_ac_group(
                &hcode,
                &planes,
                w,
                h,
                nb,
                (g % ngx) * 256,
                (gy0 + g / ngx) * 256,
                band_y,
                &mut gw,
            );
            writers.lock().unwrap().push(gw);
            section
        });
        for section in &sections {
            let last = counter as usize == 2 + num_ac;
            write_jxlp(out, counter, last, section)?;
            counter += 1;
        }
    }
    drop(writers);
    write_metadata_boxes(out, meta)?;
    out.flush().map_err(io_err)
}

/// Chunked variant of [`encode_fast_lossless`]: encodes in horizontal
/// bands of `band_rows` rows (rounded up to a multiple of 256) and
/// streams the output to `out` as a JXL container of `jxlp` boxes, one
/// per codestream chunk (header, LfGlobal, one per AC group, TOC last).
///
/// Peak memory is bounded by one band of i32 planes plus one band of
/// finished sections, independent of image height; the input slice
/// itself is caller-owned. The reassembled codestream is byte-identical
/// to [`encode_fast_lossless`]'s (before its optional container wrap),
/// for every band height and thread count. EXIF/XMP metadata, when set,
/// is written as container boxes after the `jxlp` series.
pub fn encode_fast_lossless_chunked<W: std::io::Write>(
    img: &[u8],
    w: usize,
    h: usize,
    color_space: ColorSpace,
    alpha: bool,
    meta: &FlMeta,
    band_rows: usize,
    out: &mut W,
) -> Result<(), EncodeError> {
    let nb = color_channels(color_space)? + alpha as usize;
    let nsamp = validate(w, h, nb, meta)?;
    if img.len() != nsamp {
        return Err(EncodeError::InputLength {
            expected: nsamp,
            got: img.len(),
        });
    }
    let pool = fl_pool(w, h, meta);
    encode_chunked(
        &pool,
        img,
        w,
        h,
        nb,
        color_space,
        8,
        alpha,
        meta,
        band_rows,
        fill_planes_u8,
        out,
    )
}

/// Chunked variant of [`encode_fast_lossless_u16`]; see
/// [`encode_fast_lossless_chunked`].
pub fn encode_fast_lossless_u16_chunked<W: std::io::Write>(
    img: &[u16],
    w: usize,
    h: usize,
    color_space: ColorSpace,
    alpha: bool,
    bits: u32,
    meta: &FlMeta,
    band_rows: usize,
    out: &mut W,
) -> Result<(), EncodeError> {
    if !(9..=16).contains(&bits) {
        return Err(EncodeError::BadBitDepth(bits));
    }
    let nb = color_channels(color_space)? + alpha as usize;
    let nsamp = validate(w, h, nb, meta)?;
    if img.len() != nsamp {
        return Err(EncodeError::InputLength {
            expected: nsamp,
            got: img.len(),
        });
    }
    let pool = fl_pool(w, h, meta);
    encode_chunked(
        &pool,
        img,
        w,
        h,
        nb,
        color_space,
        bits,
        alpha,
        meta,
        band_rows,
        fill_planes::<u16>,
        out,
    )
}

/// Assemble the JXL codestream from pre-built i32 planes. Shared by both entries.
fn encode_planes(
    pool: &ThreadPool,
    planes: &[Vec<i32>],
    w: usize,
    h: usize,
    nb: usize,
    cs: ColorSpace,
    bits: u32,
    meta: &FlMeta,
) -> Vec<u8> {
    let mut scratch = Box::new(crate::coder_scratch::CoderScratch::lossless());
    let ngx = w.div_ceil(256);
    let ngy = h.div_ceil(256);
    let onegroup = ngx == 1 && ngy == 1;
    let ndg = w.div_ceil(2048) * h.div_ceil(2048);
    let num_ac = ngx * ngy;
    let hcode = build_codes(pool, planes, w, h, nb, ngx, ngy, bits);
    let mut lfg = BitWriter::allocate(100000 + if onegroup { w * h * 32 * nb } else { 0 });
    dc_global_common(onegroup, w, h, &hcode, &mut lfg);
    if nb > 2 {
        lfg.write(2, 0b01);
        lfg.write(2, 0b00);
        lfg.write(5, 0b00000);
        lfg.write(2, 0b00);
    } else {
        lfg.write(2, 0b00);
    }
    if onegroup {
        for c in 0..nb {
            let mut enc = Encoder {
                code: &hcode[c],
                out: &mut lfg,
            };
            process_plane(
                &mut enc,
                &planes[c],
                w,
                0,
                0,
                w,
                0,
                h,
                &mut PlaneScratch::new(),
            );
        }
        let gsize = (lfg.bytes_written * 8 + lfg.bits_in_buffer).div_ceil(8);
        let mut hdr = BitWriter::allocate(4000);
        prepare_header(&mut hdr, w, h, nb, cs, bits, meta, &[gsize], &mut scratch);
        let mut out = Vec::with_capacity(hdr.bytes_written + gsize);
        out.extend_from_slice(&hdr.data[..hdr.bytes_written]);
        out.extend_from_slice(&lfg.data[..lfg.bytes_written]);
        if lfg.bits_in_buffer > 0 {
            out.push((lfg.buffer & 0xFF) as u8);
        }
        return out;
    }
    lfg.zero_pad_to_byte();
    let num_groups = 2 + ndg + num_ac;
    let mut gsizes = vec![0usize; num_groups];
    gsizes[0] = lfg.bytes_written;
    // Writers go back to a free list so each worker reuses one buffer; the
    // sections are independent bitstreams, so the output never depends on
    // the thread count.
    let writers = std::sync::Mutex::new(Vec::<BitWriter>::new());
    let ac_sections = pool.map(num_ac, |g| {
        let xg = g % ngx;
        let yg = g / ngx;
        let x0 = xg * 256;
        let y0 = yg * 256;
        let xs = (w - x0).min(256);
        let ys = (h - y0).min(256);
        let mut gw = writers
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| BitWriter::allocate(0));
        let mut row_scratch = PlaneScratch::new();
        gw.reset(xs * ys * nb * 40 + 100000);
        gw.write(1, 1);
        gw.write(1, 1);
        gw.write(2, 0b00);
        for c in 0..nb {
            let mut enc = Encoder {
                code: &hcode[c],
                out: &mut gw,
            };
            process_plane(&mut enc, &planes[c], w, x0, y0, xs, 0, ys, &mut row_scratch);
        }
        gw.zero_pad_to_byte();
        let section = gw.data[..gw.bytes_written].to_vec();
        writers.lock().unwrap().push(gw);
        section
    });
    drop(writers);
    for (size, sec) in gsizes[2 + ndg..].iter_mut().zip(&ac_sections) {
        *size = sec.len();
    }
    let mut hdr = BitWriter::allocate(64 + num_groups * 40);
    prepare_header(&mut hdr, w, h, nb, cs, bits, meta, &gsizes, &mut scratch);
    let mut out = Vec::with_capacity(hdr.bytes_written + gsizes.iter().sum::<usize>());
    out.extend_from_slice(&hdr.data[..hdr.bytes_written]);
    out.extend_from_slice(&lfg.data[..lfg.bytes_written]);
    for sec in &ac_sections {
        out.extend_from_slice(sec);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColorSpace::{Gray, Rgb};

    fn ramp8(w: usize, h: usize, nb: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h * nb];
        for i in 0..img.len() {
            img[i] = ((i * 131 + 7) & 0xff) as u8;
        }
        img
    }
    fn ramp16(w: usize, h: usize, nb: usize, bits: u32) -> Vec<u16> {
        let maxv = ((1u32 << bits) - 1) as u16;
        let mut img = vec![0u16; w * h * nb];
        for i in 0..img.len() {
            img[i] = (((i * 2654435761usize) as u16) & maxv).min(maxv);
        }
        img
    }

    #[test]
    fn rejects_zero_dims() {
        let img = ramp8(10, 10, 3);
        assert_eq!(
            encode_fast_lossless(&img, 0, 10, Rgb, false, &FlMeta::srgb()),
            Err(EncodeError::EmptyImage)
        );
        assert_eq!(
            encode_fast_lossless(&img, 10, 0, Rgb, false, &FlMeta::srgb()),
            Err(EncodeError::EmptyImage)
        );
    }

    #[test]
    fn accepts_xmp() {
        let img = ramp8(10, 10, 3);
        let xmp = b"<x:xmpmeta/>".to_vec();
        let mut meta = FlMeta::srgb();
        meta.xmp = Some(xmp.clone());
        let out = encode_fast_lossless(&img, 10, 10, Rgb, false, &meta).unwrap();
        let at = out
            .array_windows::<4>()
            .position(|window| window == b"xml ")
            .expect("xml box");
        assert_eq!(&out[at + 4..], xmp.as_slice());
    }
    #[test]
    fn rejects_wrong_length() {
        let img = ramp8(10, 10, 3);
        // claim Gray (1 channel) for 3-channel data -> length mismatch
        assert!(matches!(
            encode_fast_lossless(&img, 10, 10, Gray, false, &FlMeta::srgb()),
            Err(EncodeError::InputLength { .. })
        ));
        let img16 = ramp16(10, 10, 3, 16);
        assert!(matches!(
            encode_fast_lossless_u16(&img16, 10, 10, Gray, false, 16, &FlMeta::srgb()),
            Err(EncodeError::InputLength { .. })
        ));
    }
    #[test]
    fn output_independent_of_thread_count() {
        // Multi-group, ragged edges, and more than one plane band.
        let (w, h) = (600, 300);
        for &(cs, alpha) in &[(Gray, false), (Gray, true), (Rgb, false), (Rgb, true)] {
            let nb = (if cs == Gray { 1 } else { 3 }) + alpha as usize;
            let img = ramp8(w, h, nb);
            let img16 = ramp16(w, h, nb, 12);
            let encode = |threads| {
                let meta = FlMeta::srgb().with_num_threads(threads);
                (
                    encode_fast_lossless(&img, w, h, cs, alpha, &meta).unwrap(),
                    encode_fast_lossless_u16(&img16, w, h, cs, alpha, 12, &meta).unwrap(),
                )
            };
            let serial = encode(1);
            for threads in [2, 5] {
                assert!(encode(threads) == serial, "cs={cs:?} a={alpha} t={threads}");
            }
        }
    }

    #[test]
    fn encodes_edge_dimensions() {
        for &(w, h) in &[
            (1usize, 1usize),
            (1, 300),
            (300, 1),
            (255, 255),
            (256, 256),
            (257, 257),
            (256, 257),
            (513, 2),
        ] {
            for &(cs, alpha) in &[(Gray, false), (Rgb, false), (Rgb, true)] {
                let nb = (if cs == Gray { 1 } else { 3 }) + alpha as usize;
                let img = ramp8(w, h, nb);
                assert!(
                    encode_fast_lossless(&img, w, h, cs, alpha, &FlMeta::srgb()).is_ok(),
                    "{}x{} cs={:?} a={}",
                    w,
                    h,
                    cs,
                    alpha
                );
                let img16 = ramp16(w, h, nb, 16);
                assert!(
                    encode_fast_lossless_u16(&img16, w, h, cs, alpha, 16, &FlMeta::srgb()).is_ok(),
                    "u16 {}x{} cs={:?} a={}",
                    w,
                    h,
                    cs,
                    alpha
                );
            }
        }
    }

    /// Parse a chunked container: returns (reassembled codestream,
    /// non-jxlp box types in order). Asserts jxlp counters cover
    /// 0..=last exactly once with the last flag on the highest counter.
    fn reassemble(container: &[u8]) -> (Vec<u8>, Vec<[u8; 4]>) {
        let mut chunks: Vec<(u32, bool, &[u8])> = Vec::new();
        let mut others = Vec::new();
        let mut pos = 0;
        while pos < container.len() {
            let size32 = u32::from_be_bytes(container[pos..pos + 4].try_into().unwrap());
            let kind: [u8; 4] = container[pos + 4..pos + 8].try_into().unwrap();
            let (header, size) = if size32 == 1 {
                (
                    16,
                    u64::from_be_bytes(container[pos + 8..pos + 16].try_into().unwrap()) as usize,
                )
            } else {
                (8, size32 as usize)
            };
            let payload = &container[pos + header..pos + size];
            if &kind == b"jxlp" {
                let counter = u32::from_be_bytes(payload[..4].try_into().unwrap());
                chunks.push((counter & 0x7fff_ffff, counter >> 31 == 1, &payload[4..]));
            } else {
                others.push(kind);
            }
            pos += size;
        }
        assert_eq!(pos, container.len());
        chunks.sort_by_key(|c| c.0);
        for (i, c) in chunks.iter().enumerate() {
            assert_eq!(c.0 as usize, i, "counters must be 0..=last");
            assert_eq!(c.1, i + 1 == chunks.len(), "last flag on highest counter");
        }
        (
            chunks.iter().flat_map(|c| c.2.iter().copied()).collect(),
            others,
        )
    }

    #[test]
    fn chunked_reassembles_to_one_shot() {
        for &(w, h) in &[
            (1usize, 1usize),
            (10, 10),
            (256, 256),
            (257, 257),
            (600, 300),
            (513, 1025),
            (2048, 300),
            (300, 2100),
        ] {
            for &(cs, alpha) in &[(Gray, false), (Gray, true), (Rgb, false), (Rgb, true)] {
                let nb = (if cs == Gray { 1 } else { 3 }) + alpha as usize;
                let img = ramp8(w, h, nb);
                let img16 = ramp16(w, h, nb, 12);
                let meta = FlMeta::srgb().with_num_threads(3);
                let expect8 = encode_fast_lossless(&img, w, h, cs, alpha, &meta).unwrap();
                let expect16 =
                    encode_fast_lossless_u16(&img16, w, h, cs, alpha, 12, &meta).unwrap();
                for band_rows in [1usize, 256, 512, 2048, 100_000] {
                    let mut out = Vec::new();
                    encode_fast_lossless_chunked(&img, w, h, cs, alpha, &meta, band_rows, &mut out)
                        .unwrap();
                    let (codestream, others) = reassemble(&out);
                    assert_eq!(
                        others,
                        [*b"JXL ", *b"ftyp", *b"jxll"],
                        "{w}x{h} cs={cs:?} a={alpha} band={band_rows}"
                    );
                    assert_eq!(
                        codestream, expect8,
                        "{w}x{h} cs={cs:?} a={alpha} band={band_rows}"
                    );
                    let mut out16 = Vec::new();
                    encode_fast_lossless_u16_chunked(
                        &img16, w, h, cs, alpha, 12, &meta, band_rows, &mut out16,
                    )
                    .unwrap();
                    assert_eq!(
                        reassemble(&out16).0,
                        expect16,
                        "u16 {w}x{h} cs={cs:?} a={alpha} band={band_rows}"
                    );
                }
            }
        }
    }

    #[test]
    fn chunked_metadata_boxes_and_errors() {
        let (w, h) = (600, 300);
        let img = ramp8(w, h, 3);
        let mut meta = FlMeta::srgb();
        meta.exif = Some(b"II*\0".to_vec());
        meta.xmp = Some(b"<x:xmpmeta/>".to_vec());
        let mut out = Vec::new();
        encode_fast_lossless_chunked(&img, w, h, Rgb, false, &meta, 256, &mut out).unwrap();
        let (_, others) = reassemble(&out);
        assert_eq!(others, [*b"JXL ", *b"ftyp", *b"jxll", *b"Exif", *b"xml "]);

        // band_rows = 0 is rejected before anything is written.
        let mut out = Vec::new();
        assert!(matches!(
            encode_fast_lossless_chunked(&img, w, h, Rgb, false, &FlMeta::srgb(), 0, &mut out),
            Err(EncodeError::Unsupported(_))
        ));
        assert!(out.is_empty());

        // Sink failures surface as EncodeError::Io.
        struct FailAfter(usize);
        impl std::io::Write for FailAfter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if self.0 == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "closed",
                    ));
                }
                let n = buf.len().min(self.0);
                self.0 -= n;
                Ok(n)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(matches!(
            encode_fast_lossless_chunked(
                &img,
                w,
                h,
                Rgb,
                false,
                &FlMeta::srgb(),
                256,
                &mut FailAfter(100)
            ),
            Err(EncodeError::Io(_))
        ));
    }
}
