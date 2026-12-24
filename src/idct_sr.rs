/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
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

#![allow(clippy::excessive_precision, clippy::too_many_arguments, dead_code)]

use std::f32::consts::SQRT_2;

/// One SIMD register of independent lanes (or a scalar).
pub(crate) trait IdctLane: Copy {
    fn splat(v: f32) -> Self;
    fn vadd(self, o: Self) -> Self;
    fn vsub(self, o: Self) -> Self;
    fn vmul(self, o: Self) -> Self;
    /// `self * m + a`
    fn vfma(self, m: Self, a: Self) -> Self;
    /// `a - self * m`
    fn vfnma(self, m: Self, a: Self) -> Self;
}

impl IdctLane for f32 {
    #[inline(always)]
    fn splat(v: f32) -> Self {
        v
    }
    #[inline(always)]
    fn vadd(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn vsub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn vmul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn vfma(self, m: Self, a: Self) -> Self {
        crate::dct::fmla(self, m, a)
    }
    #[inline(always)]
    fn vfnma(self, m: Self, a: Self) -> Self {
        crate::dct::fmla(-self, m, a)
    }
}

// The SIMD impls are `inline(always)` and only reached from functions that
// enable the matching target features, like jxl-rs's `jxl_simd` descriptors.
#[cfg(all(target_arch = "x86_64", feature = "avx"))]
impl IdctLane for std::arch::x86_64::__m256 {
    #[inline(always)]
    fn splat(v: f32) -> Self {
        unsafe { std::arch::x86_64::_mm256_set1_ps(v) }
    }
    #[inline(always)]
    fn vadd(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_add_ps(self, o) }
    }
    #[inline(always)]
    fn vsub(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_sub_ps(self, o) }
    }
    #[inline(always)]
    fn vmul(self, o: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_mul_ps(self, o) }
    }
    #[inline(always)]
    fn vfma(self, m: Self, a: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_fmadd_ps(self, m, a) }
    }
    #[inline(always)]
    fn vfnma(self, m: Self, a: Self) -> Self {
        unsafe { std::arch::x86_64::_mm256_fnmadd_ps(self, m, a) }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "neon"))]
impl IdctLane for std::arch::aarch64::float32x4_t {
    #[inline(always)]
    fn splat(v: f32) -> Self {
        unsafe { std::arch::aarch64::vdupq_n_f32(v) }
    }
    #[inline(always)]
    fn vadd(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vaddq_f32(self, o) }
    }
    #[inline(always)]
    fn vsub(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vsubq_f32(self, o) }
    }
    #[inline(always)]
    fn vmul(self, o: Self) -> Self {
        unsafe { std::arch::aarch64::vmulq_f32(self, o) }
    }
    #[inline(always)]
    fn vfma(self, m: Self, a: Self) -> Self {
        unsafe { std::arch::aarch64::vfmaq_f32(a, self, m) }
    }
    #[inline(always)]
    fn vfnma(self, m: Self, a: Self) -> Self {
        unsafe { std::arch::aarch64::vfmsq_f32(a, self, m) }
    }
}

#[cfg(all(target_arch = "wasm32", feature = "wasm", target_feature = "simd128"))]
impl IdctLane for core::arch::wasm32::v128 {
    #[inline(always)]
    fn splat(v: f32) -> Self {
        core::arch::wasm32::f32x4_splat(v)
    }
    #[inline(always)]
    fn vadd(self, o: Self) -> Self {
        core::arch::wasm32::f32x4_add(self, o)
    }
    #[inline(always)]
    fn vsub(self, o: Self) -> Self {
        core::arch::wasm32::f32x4_sub(self, o)
    }
    #[inline(always)]
    fn vmul(self, o: Self) -> Self {
        core::arch::wasm32::f32x4_mul(self, o)
    }
    #[inline(always)]
    fn vfma(self, m: Self, a: Self) -> Self {
        core::arch::wasm32::f32x4_add(core::arch::wasm32::f32x4_mul(self, m), a)
    }
    #[inline(always)]
    fn vfnma(self, m: Self, a: Self) -> Self {
        core::arch::wasm32::f32x4_sub(a, core::arch::wasm32::f32x4_mul(self, m))
    }
}

#[inline(always)]
fn idct2_v<V: IdctLane>(x: [V; 2]) -> [V; 2] {
    let [t0, t1] = x;
    let t2 = t0.vadd(t1);
    let t3 = t0.vsub(t1);
    [t2, t3]
}

#[inline(always)]
fn idct4_v<V: IdctLane>(x: [V; 4]) -> [V; 4] {
    let [t0, t1, t2, t3] = x;
    let t4 = t0.vadd(t2);
    let t5 = t0.vsub(t2);
    let t6 = t1.vadd(t3);
    let t7 = t1.vmul(V::splat(SQRT_2));
    let t8 = t7.vadd(t6);
    let t9 = t7.vsub(t6);
    let m = V::splat(0.5411961001461970);
    let t10 = t8.vfma(m, t4);
    let t11 = t8.vfnma(m, t4);
    let m = V::splat(1.3065629648763764);
    let t12 = t9.vfma(m, t5);
    let t13 = t9.vfnma(m, t5);
    [t10, t12, t13, t11]
}

#[inline(always)]
fn idct8_v<V: IdctLane>(x: [V; 8]) -> [V; 8] {
    let [t0, t1, t2, t3, t4, t5, t6, t7] = x;
    let t8 = t0.vadd(t4);
    let t9 = t0.vsub(t4);
    let t10 = t2.vadd(t6);
    let t11 = t2.vmul(V::splat(SQRT_2));
    let t12 = t11.vadd(t10);
    let t13 = t11.vsub(t10);
    let m = V::splat(0.5411961001461970);
    let t14 = t12.vfma(m, t8);
    let t15 = t12.vfnma(m, t8);
    let m = V::splat(1.3065629648763764);
    let t16 = t13.vfma(m, t9);
    let t17 = t13.vfnma(m, t9);
    let t18 = t1.vmul(V::splat(SQRT_2));
    let t19 = t7.vmul(V::splat(SQRT_2));
    let t20 = t3.vadd(t5);
    let t21 = t3.vsub(t5);
    let t22 = t18.vadd(t20);
    let t23 = t18.vsub(t20);
    let t24 = t19.vadd(t21);
    let t25 = t19.vsub(t21);
    let t = V::splat(0.1989123673796580);
    let c = V::splat(0.9807852804032304);
    let t26 = t24.vfma(t, t22);
    let t27 = t22.vfnma(t, t24);
    let t28 = t26.vfma(c, t14);
    let t29 = t26.vfnma(c, t14);
    let t30 = t27.vfnma(c, t15);
    let t31 = t27.vfma(c, t15);
    let t = V::splat(0.6681786379192989);
    let c = V::splat(0.8314696123025452);
    let t32 = t25.vfnma(t, t23);
    let t33 = t23.vfma(t, t25);
    let t34 = t32.vfma(c, t16);
    let t35 = t32.vfnma(c, t16);
    let t36 = t33.vfma(c, t17);
    let t37 = t33.vfnma(c, t17);
    [t28, t34, t36, t30, t31, t37, t35, t29]
}

#[inline(always)]
fn idct16_v<V: IdctLane>(x: [V; 16]) -> [V; 16] {
    let [
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        t8,
        t9,
        t10,
        t11,
        t12,
        t13,
        t14,
        t15,
    ] = x;
    let t16 = t0.vadd(t8);
    let t17 = t0.vsub(t8);
    let t18 = t4.vadd(t12);
    let t19 = t4.vmul(V::splat(SQRT_2));
    let t20 = t19.vadd(t18);
    let t21 = t19.vsub(t18);
    let m = V::splat(0.5411961001461970);
    let t22 = t20.vfma(m, t16);
    let t23 = t20.vfnma(m, t16);
    let m = V::splat(1.3065629648763764);
    let t24 = t21.vfma(m, t17);
    let t25 = t21.vfnma(m, t17);
    let t26 = t2.vmul(V::splat(SQRT_2));
    let t27 = t14.vmul(V::splat(SQRT_2));
    let t28 = t6.vadd(t10);
    let t29 = t6.vsub(t10);
    let t30 = t26.vadd(t28);
    let t31 = t26.vsub(t28);
    let t32 = t27.vadd(t29);
    let t33 = t27.vsub(t29);
    let t = V::splat(0.1989123673796580);
    let c = V::splat(0.9807852804032304);
    let t34 = t32.vfma(t, t30);
    let t35 = t30.vfnma(t, t32);
    let t36 = t34.vfma(c, t22);
    let t37 = t34.vfnma(c, t22);
    let t38 = t35.vfnma(c, t23);
    let t39 = t35.vfma(c, t23);
    let t = V::splat(0.6681786379192989);
    let c = V::splat(0.8314696123025452);
    let t40 = t33.vfnma(t, t31);
    let t41 = t31.vfma(t, t33);
    let t42 = t40.vfma(c, t24);
    let t43 = t40.vfnma(c, t24);
    let t44 = t41.vfma(c, t25);
    let t45 = t41.vfnma(c, t25);
    let t46 = t1.vmul(V::splat(SQRT_2));
    let t47 = t15.vmul(V::splat(SQRT_2));
    let t48 = t3.vadd(t5);
    let t49 = t3.vsub(t5);
    let t50 = t7.vadd(t9);
    let t51 = t7.vsub(t9);
    let t52 = t11.vadd(t13);
    let t53 = t11.vsub(t13);
    let t54 = t46.vadd(t50);
    let t55 = t46.vsub(t50);
    let t56 = t48.vadd(t52);
    let t57 = t48.vmul(V::splat(SQRT_2));
    let t58 = t57.vadd(t56);
    let t59 = t57.vsub(t56);
    let m = V::splat(0.5411961001461970);
    let t60 = t58.vfma(m, t54);
    let t61 = t58.vfnma(m, t54);
    let m = V::splat(1.3065629648763764);
    let t62 = t59.vfma(m, t55);
    let t63 = t59.vfnma(m, t55);
    let t64 = t47.vadd(t51);
    let t65 = t47.vsub(t51);
    let t66 = t53.vadd(t49);
    let t67 = t53.vmul(V::splat(SQRT_2));
    let t68 = t67.vadd(t66);
    let t69 = t67.vsub(t66);
    let m = V::splat(0.5411961001461970);
    let t70 = t68.vfma(m, t64);
    let t71 = t68.vfnma(m, t64);
    let m = V::splat(1.3065629648763764);
    let t72 = t69.vfma(m, t65);
    let t73 = t69.vfnma(m, t65);
    let t = V::splat(0.0984914033571642);
    let c = V::splat(0.9951847266721969);
    let t74 = t70.vfma(t, t60);
    let t75 = t60.vfnma(t, t70);
    let t76 = t74.vfma(c, t36);
    let t77 = t74.vfnma(c, t36);
    let t78 = t75.vfnma(c, t37);
    let t79 = t75.vfma(c, t37);
    let t = V::splat(0.3033466836073423);
    let c = V::splat(0.9569403357322088);
    let t80 = t72.vfnma(t, t62);
    let t81 = t62.vfma(t, t72);
    let t82 = t80.vfma(c, t42);
    let t83 = t80.vfnma(c, t42);
    let t84 = t81.vfma(c, t43);
    let t85 = t81.vfnma(c, t43);
    let t = V::splat(0.5345111359507916);
    let c = V::splat(0.8819212643483550);
    let t86 = t73.vfma(t, t63);
    let t87 = t63.vfnma(t, t73);
    let t88 = t86.vfma(c, t44);
    let t89 = t86.vfnma(c, t44);
    let t90 = t87.vfnma(c, t45);
    let t91 = t87.vfma(c, t45);
    let t = V::splat(0.8206787908286602);
    let c = V::splat(0.7730104533627370);
    let t92 = t71.vfnma(t, t61);
    let t93 = t61.vfma(t, t71);
    let t94 = t92.vfma(c, t38);
    let t95 = t92.vfnma(c, t38);
    let t96 = t93.vfma(c, t39);
    let t97 = t93.vfnma(c, t39);
    [
        t76, t82, t88, t94, t96, t90, t84, t78, t79, t85, t91, t97, t95, t89, t83, t77,
    ]
}

#[inline(always)]
fn idct32_v<V: IdctLane>(x: [V; 32]) -> [V; 32] {
    let [
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        t8,
        t9,
        t10,
        t11,
        t12,
        t13,
        t14,
        t15,
        t16,
        t17,
        t18,
        t19,
        t20,
        t21,
        t22,
        t23,
        t24,
        t25,
        t26,
        t27,
        t28,
        t29,
        t30,
        t31,
    ] = x;
    let t32 = t0.vadd(t16);
    let t33 = t0.vsub(t16);
    let t34 = t8.vadd(t24);
    let t35 = t8.vmul(V::splat(SQRT_2));
    let t36 = t35.vadd(t34);
    let t37 = t35.vsub(t34);
    let m = V::splat(0.5411961001461970);
    let t38 = t36.vfma(m, t32);
    let t39 = t36.vfnma(m, t32);
    let m = V::splat(1.3065629648763764);
    let t40 = t37.vfma(m, t33);
    let t41 = t37.vfnma(m, t33);
    let t42 = t4.vmul(V::splat(SQRT_2));
    let t43 = t28.vmul(V::splat(SQRT_2));
    let t44 = t12.vadd(t20);
    let t45 = t12.vsub(t20);
    let t46 = t42.vadd(t44);
    let t47 = t42.vsub(t44);
    let t48 = t43.vadd(t45);
    let t49 = t43.vsub(t45);
    let t = V::splat(0.1989123673796580);
    let c = V::splat(0.9807852804032304);
    let t50 = t48.vfma(t, t46);
    let t51 = t46.vfnma(t, t48);
    let t52 = t50.vfma(c, t38);
    let t53 = t50.vfnma(c, t38);
    let t54 = t51.vfnma(c, t39);
    let t55 = t51.vfma(c, t39);
    let t = V::splat(0.6681786379192989);
    let c = V::splat(0.8314696123025452);
    let t56 = t49.vfnma(t, t47);
    let t57 = t47.vfma(t, t49);
    let t58 = t56.vfma(c, t40);
    let t59 = t56.vfnma(c, t40);
    let t60 = t57.vfma(c, t41);
    let t61 = t57.vfnma(c, t41);
    let t62 = t2.vmul(V::splat(SQRT_2));
    let t63 = t30.vmul(V::splat(SQRT_2));
    let t64 = t6.vadd(t10);
    let t65 = t6.vsub(t10);
    let t66 = t14.vadd(t18);
    let t67 = t14.vsub(t18);
    let t68 = t22.vadd(t26);
    let t69 = t22.vsub(t26);
    let t70 = t62.vadd(t66);
    let t71 = t62.vsub(t66);
    let t72 = t64.vadd(t68);
    let t73 = t64.vmul(V::splat(SQRT_2));
    let t74 = t73.vadd(t72);
    let t75 = t73.vsub(t72);
    let m = V::splat(0.5411961001461970);
    let t76 = t74.vfma(m, t70);
    let t77 = t74.vfnma(m, t70);
    let m = V::splat(1.3065629648763764);
    let t78 = t75.vfma(m, t71);
    let t79 = t75.vfnma(m, t71);
    let t80 = t63.vadd(t67);
    let t81 = t63.vsub(t67);
    let t82 = t69.vadd(t65);
    let t83 = t69.vmul(V::splat(SQRT_2));
    let t84 = t83.vadd(t82);
    let t85 = t83.vsub(t82);
    let m = V::splat(0.5411961001461970);
    let t86 = t84.vfma(m, t80);
    let t87 = t84.vfnma(m, t80);
    let m = V::splat(1.3065629648763764);
    let t88 = t85.vfma(m, t81);
    let t89 = t85.vfnma(m, t81);
    let t = V::splat(0.0984914033571642);
    let c = V::splat(0.9951847266721969);
    let t90 = t86.vfma(t, t76);
    let t91 = t76.vfnma(t, t86);
    let t92 = t90.vfma(c, t52);
    let t93 = t90.vfnma(c, t52);
    let t94 = t91.vfnma(c, t53);
    let t95 = t91.vfma(c, t53);
    let t = V::splat(0.3033466836073423);
    let c = V::splat(0.9569403357322088);
    let t96 = t88.vfnma(t, t78);
    let t97 = t78.vfma(t, t88);
    let t98 = t96.vfma(c, t58);
    let t99 = t96.vfnma(c, t58);
    let t100 = t97.vfma(c, t59);
    let t101 = t97.vfnma(c, t59);
    let t = V::splat(0.5345111359507916);
    let c = V::splat(0.8819212643483550);
    let t102 = t89.vfma(t, t79);
    let t103 = t79.vfnma(t, t89);
    let t104 = t102.vfma(c, t60);
    let t105 = t102.vfnma(c, t60);
    let t106 = t103.vfnma(c, t61);
    let t107 = t103.vfma(c, t61);
    let t = V::splat(0.8206787908286602);
    let c = V::splat(0.7730104533627370);
    let t108 = t87.vfnma(t, t77);
    let t109 = t77.vfma(t, t87);
    let t110 = t108.vfma(c, t54);
    let t111 = t108.vfnma(c, t54);
    let t112 = t109.vfma(c, t55);
    let t113 = t109.vfnma(c, t55);
    let t114 = t1.vmul(V::splat(SQRT_2));
    let t115 = t31.vmul(V::splat(SQRT_2));
    let t116 = t3.vadd(t5);
    let t117 = t3.vsub(t5);
    let t118 = t7.vadd(t9);
    let t119 = t7.vsub(t9);
    let t120 = t11.vadd(t13);
    let t121 = t11.vsub(t13);
    let t122 = t15.vadd(t17);
    let t123 = t15.vsub(t17);
    let t124 = t19.vadd(t21);
    let t125 = t19.vsub(t21);
    let t126 = t23.vadd(t25);
    let t127 = t23.vsub(t25);
    let t128 = t27.vadd(t29);
    let t129 = t27.vsub(t29);
    let t130 = t114.vadd(t122);
    let t131 = t114.vsub(t122);
    let t132 = t118.vadd(t126);
    let t133 = t118.vmul(V::splat(SQRT_2));
    let t134 = t133.vadd(t132);
    let t135 = t133.vsub(t132);
    let m = V::splat(0.5411961001461970);
    let t136 = t134.vfma(m, t130);
    let t137 = t134.vfnma(m, t130);
    let m = V::splat(1.3065629648763764);
    let t138 = t135.vfma(m, t131);
    let t139 = t135.vfnma(m, t131);
    let t140 = t116.vmul(V::splat(SQRT_2));
    let t141 = t128.vmul(V::splat(SQRT_2));
    let t142 = t120.vadd(t124);
    let t143 = t120.vsub(t124);
    let t144 = t140.vadd(t142);
    let t145 = t140.vsub(t142);
    let t146 = t141.vadd(t143);
    let t147 = t141.vsub(t143);
    let t = V::splat(0.1989123673796580);
    let c = V::splat(0.9807852804032304);
    let t148 = t146.vfma(t, t144);
    let t149 = t144.vfnma(t, t146);
    let t150 = t148.vfma(c, t136);
    let t151 = t148.vfnma(c, t136);
    let t152 = t149.vfnma(c, t137);
    let t153 = t149.vfma(c, t137);
    let t = V::splat(0.6681786379192989);
    let c = V::splat(0.8314696123025452);
    let t154 = t147.vfnma(t, t145);
    let t155 = t145.vfma(t, t147);
    let t156 = t154.vfma(c, t138);
    let t157 = t154.vfnma(c, t138);
    let t158 = t155.vfma(c, t139);
    let t159 = t155.vfnma(c, t139);
    let t160 = t115.vadd(t123);
    let t161 = t115.vsub(t123);
    let t162 = t127.vadd(t119);
    let t163 = t127.vmul(V::splat(SQRT_2));
    let t164 = t163.vadd(t162);
    let t165 = t163.vsub(t162);
    let m = V::splat(0.5411961001461970);
    let t166 = t164.vfma(m, t160);
    let t167 = t164.vfnma(m, t160);
    let m = V::splat(1.3065629648763764);
    let t168 = t165.vfma(m, t161);
    let t169 = t165.vfnma(m, t161);
    let t170 = t129.vmul(V::splat(SQRT_2));
    let t171 = t117.vmul(V::splat(SQRT_2));
    let t172 = t125.vadd(t121);
    let t173 = t125.vsub(t121);
    let t174 = t170.vadd(t172);
    let t175 = t170.vsub(t172);
    let t176 = t171.vadd(t173);
    let t177 = t171.vsub(t173);
    let t = V::splat(0.1989123673796580);
    let c = V::splat(0.9807852804032304);
    let t178 = t176.vfma(t, t174);
    let t179 = t174.vfnma(t, t176);
    let t180 = t178.vfma(c, t166);
    let t181 = t178.vfnma(c, t166);
    let t182 = t179.vfnma(c, t167);
    let t183 = t179.vfma(c, t167);
    let t = V::splat(0.6681786379192989);
    let c = V::splat(0.8314696123025452);
    let t184 = t177.vfnma(t, t175);
    let t185 = t175.vfma(t, t177);
    let t186 = t184.vfma(c, t168);
    let t187 = t184.vfnma(c, t168);
    let t188 = t185.vfma(c, t169);
    let t189 = t185.vfnma(c, t169);
    let t = V::splat(0.0491268497694673);
    let c = V::splat(0.9987954562051724);
    let t190 = t180.vfma(t, t150);
    let t191 = t150.vfnma(t, t180);
    let t192 = t190.vfma(c, t92);
    let t193 = t190.vfnma(c, t92);
    let t194 = t191.vfnma(c, t93);
    let t195 = t191.vfma(c, t93);
    let t = V::splat(0.1483359875383474);
    let c = V::splat(0.9891765099647810);
    let t196 = t186.vfnma(t, t156);
    let t197 = t156.vfma(t, t186);
    let t198 = t196.vfma(c, t98);
    let t199 = t196.vfnma(c, t98);
    let t200 = t197.vfma(c, t99);
    let t201 = t197.vfnma(c, t99);
    let t = V::splat(0.2504869601913055);
    let c = V::splat(0.9700312531945440);
    let t202 = t188.vfma(t, t158);
    let t203 = t158.vfnma(t, t188);
    let t204 = t202.vfma(c, t104);
    let t205 = t202.vfnma(c, t104);
    let t206 = t203.vfnma(c, t105);
    let t207 = t203.vfma(c, t105);
    let t = V::splat(0.3578057213145241);
    let c = V::splat(0.9415440651830208);
    let t208 = t182.vfnma(t, t152);
    let t209 = t152.vfma(t, t182);
    let t210 = t208.vfma(c, t110);
    let t211 = t208.vfnma(c, t110);
    let t212 = t209.vfma(c, t111);
    let t213 = t209.vfnma(c, t111);
    let t = V::splat(0.4729647758913199);
    let c = V::splat(0.9039892931234433);
    let t214 = t183.vfma(t, t153);
    let t215 = t153.vfnma(t, t183);
    let t216 = t214.vfma(c, t112);
    let t217 = t214.vfnma(c, t112);
    let t218 = t215.vfnma(c, t113);
    let t219 = t215.vfma(c, t113);
    let t = V::splat(0.5993769336819237);
    let c = V::splat(0.8577286100002721);
    let t220 = t189.vfnma(t, t159);
    let t221 = t159.vfma(t, t189);
    let t222 = t220.vfma(c, t106);
    let t223 = t220.vfnma(c, t106);
    let t224 = t221.vfma(c, t107);
    let t225 = t221.vfnma(c, t107);
    let t = V::splat(0.7416505462720353);
    let c = V::splat(0.8032075314806449);
    let t226 = t187.vfma(t, t157);
    let t227 = t157.vfnma(t, t187);
    let t228 = t226.vfma(c, t100);
    let t229 = t226.vfnma(c, t100);
    let t230 = t227.vfnma(c, t101);
    let t231 = t227.vfma(c, t101);
    let t = V::splat(0.9063471690191469);
    let c = V::splat(0.7409511253549592);
    let t232 = t181.vfnma(t, t151);
    let t233 = t151.vfma(t, t181);
    let t234 = t232.vfma(c, t94);
    let t235 = t232.vfnma(c, t94);
    let t236 = t233.vfma(c, t95);
    let t237 = t233.vfnma(c, t95);
    [
        t192, t198, t204, t210, t216, t222, t228, t234, t236, t230, t224, t218, t212, t206, t200,
        t194, t195, t201, t207, t213, t219, t225, t231, t237, t235, t229, t223, t217, t211, t205,
        t199, t193,
    ]
}

/// In-place unnormalised 8-point IDCT (see module docs).
#[inline(always)]
pub(crate) fn idct8<V: IdctLane>(c: &mut [V; 8]) {
    *c = idct8_v(*c);
}

/// In-place unnormalised 16-point IDCT (see module docs).
#[inline(always)]
pub(crate) fn idct16<V: IdctLane>(c: &mut [V; 16]) {
    *c = idct16_v(*c);
}

/// In-place unnormalised 32-point IDCT (see module docs).
#[inline(always)]
pub(crate) fn idct32<V: IdctLane>(c: &mut [V; 32]) {
    *c = idct32_v(*c);
}

const RADIX4_WEIGHTS_64: [(f32, f32, f32, f32); 16] = [
    (
        0.5006029982351963,
        0.0245486221089254,
        0.9996988186962042,
        0.9996988186962042,
    ),
    (
        0.5054709598975436,
        -0.0737644315224493,
        0.9972904566786902,
        -0.9972904566786902,
    ),
    (
        0.5154473099226246,
        0.1233382361367387,
        0.9924795345987100,
        0.9924795345987100,
    ),
    (
        0.5310425910897841,
        -0.1735164601378558,
        0.9852776423889412,
        -0.9852776423889412,
    ),
    (
        0.5531038960344445,
        0.2245575093171293,
        0.9757021300385286,
        0.9757021300385286,
    ),
    (
        0.5829349682061339,
        -0.2767372701404143,
        0.9637760657954398,
        -0.9637760657954398,
    ),
    (
        0.6225041230356648,
        0.3303553773443340,
        0.9495281805930367,
        0.9495281805930367,
    ),
    (
        0.6748083414550057,
        -0.3857425662711212,
        0.9329927988347390,
        -0.9329927988347390,
    ),
    (
        0.7445362710022986,
        0.4432695138908643,
        0.9142097557035307,
        0.9142097557035307,
    ),
    (
        0.8393496454155268,
        -0.5033576997992942,
        0.8932243011955153,
        -0.8932243011955153,
    ),
    (
        0.9725682378619608,
        0.5664930027303440,
        0.8700869911087115,
        0.8700869911087115,
    ),
    (
        1.1694399334328847,
        -0.6332430161775691,
        0.8448535652497071,
        -0.8448535652497071,
    ),
    (
        1.4841646163141662,
        0.7042794608650442,
        0.8175848131515837,
        0.8175848131515837,
    ),
    (
        2.0577810099534108,
        -0.7804076596539437,
        0.7883464276266062,
        -0.7883464276266062,
    ),
    (
        3.4076084184687190,
        0.8626059322567399,
        0.7572088465064846,
        0.7572088465064846,
    ),
    (
        10.1900081235480329,
        -0.9520791467009251,
        0.7242470829514670,
        -0.7242470829514670,
    ),
];

const RADIX4_WEIGHTS_128: [(f32, f32, f32, f32); 32] = [
    (
        0.5001506360206510,
        0.0122724623795663,
        0.9999247018391445,
        0.9999247018391445,
    ),
    (
        0.5013584524464084,
        -0.0368321809948456,
        0.9993223845883495,
        -0.9993223845883495,
    ),
    (
        0.5037887256810443,
        0.0614363525815938,
        0.9981181129001492,
        0.9981181129001492,
    ),
    (
        0.5074711720725553,
        -0.0861148511976279,
        0.9963126121827780,
        -0.9963126121827780,
    ),
    (
        0.5124514794082247,
        0.1108979115959130,
        0.9939069700023561,
        0.9939069700023561,
    ),
    (
        0.5187927131053328,
        -0.1358162787093877,
        0.9909026354277800,
        -0.9909026354277800,
    ),
    (
        0.5265773151542700,
        0.1609013624534892,
        0.9873014181578584,
        0.9873014181578584,
    ),
    (
        0.5359098169079920,
        -0.1861853995275837,
        0.9831054874312163,
        -0.9831054874312163,
    ),
    (
        0.5469204379855088,
        0.2117016240239833,
        0.9783173707196277,
        0.9783173707196277,
    ),
    (
        0.5597698129470802,
        -0.2374844488160702,
        0.9729399522055602,
        -0.9729399522055602,
    ),
    (
        0.5746551840326600,
        0.2635696598999180,
        0.9669764710448521,
        0.9669764710448521,
    ),
    (
        0.5918185358574165,
        -0.2899946261126061,
        0.9604305194155658,
        -0.9604305194155658,
    ),
    (
        0.6115573478825099,
        0.3167985269526038,
        0.9533060403541939,
        0.9533060403541939,
    ),
    (
        0.6342389366884033,
        -0.3440226015924263,
        0.9456073253805213,
        -0.9456073253805213,
    ),
    (
        0.6603198078137061,
        0.3717104226127434,
        0.9373390119125750,
        0.9373390119125750,
    ),
    (
        0.6903721282002123,
        -0.3999081985145372,
        0.9285060804732156,
        -0.9285060804732156,
    ),
    (
        0.7251205223771985,
        0.4286651096994994,
        0.9191138516900578,
        0.9191138516900578,
    ),
    (
        0.7654941649730890,
        -0.4580336833706724,
        0.9091679830905224,
        -0.9091679830905224,
    ),
    (
        0.8127020908144905,
        0.4880702137228629,
        0.8986744656939538,
        0.8986744656939538,
    ),
    (
        0.8683447152233481,
        -0.5188352348999757,
        0.8876396204028539,
        -0.8876396204028539,
    ),
    (
        0.9345835970364075,
        0.5503940555372639,
        0.8760700941954066,
        0.8760700941954066,
    ),
    (
        1.0144082649970547,
        -0.5828173653349762,
        0.8639728561215867,
        -0.8639728561215867,
    ),
    (
        1.1120716205797176,
        0.6161819260948661,
        0.8513551931052652,
        0.8513551931052652,
    ),
    (
        1.2338327379765710,
        -0.6505713620801533,
        0.8382247055548381,
        -0.8382247055548381,
    ),
    (
        1.3892939586328277,
        0.6860770675448628,
        0.8245893027850253,
        0.8245893027850253,
    ),
    (
        1.5939722833856311,
        -0.7227992529642060,
        0.8104571982525948,
        -0.8104571982525948,
    ),
    (
        1.8746759800084078,
        0.7608481560702514,
        0.7958369046088836,
        0.7958369046088836,
    ),
    (
        2.2820500680051619,
        -0.8003454494993201,
        0.7807372285720945,
        -0.7807372285720945,
    ),
    (
        2.9246284281582162,
        0.8414258840072547,
        0.7651672656224590,
        0.7651672656224590,
    ),
    (
        4.0846110781292477,
        -0.8842392152253499,
        0.7491363945234594,
        -0.7491363945234594,
    ),
    (
        6.7967507116736332,
        0.9289524733703675,
        0.7326542716724128,
        0.7326542716724128,
    ),
    (
        20.3738781672314531,
        -0.9757526499323765,
        0.7157308252838187,
        -0.7157308252838187,
    ),
];

/// Single-pass Radix-4 hybrid, first half: scatters the inputs into the
/// quarters `a` (Perera-Liu even-even), `b` (even-odd, B-transposed), `u`, `v`
/// (split-radix odd half), each then transformed by an N/4 IDCT.
///
/// No closures here: a closure is its own function and does not inherit the
/// caller's `target_feature`, so the leaf IDCTs would compile without AVX2.
#[inline(always)]
fn radix4_split<V: IdctLane, const N: usize, const Q: usize>(
    c: &[V; N],
) -> ([V; Q], [V; Q], [V; Q], [V; Q]) {
    let sqrt2 = V::splat(SQRT_2);
    let mut a = [c[0]; Q];
    let mut b = [c[0]; Q];
    let mut u = [c[0]; Q];
    let mut v = [c[0]; Q];
    u[0] = c[1].vmul(sqrt2);
    let mut prev_b = c[2];
    b[0] = prev_b.vmul(sqrt2);
    for j in 1..Q {
        let base = 4 * j;
        let o_lo = c[base - 1];
        a[j] = c[base];
        let o_hi = c[base + 1];
        let cur_b = c[base + 2];
        b[j] = prev_b.vadd(cur_b);
        prev_b = cur_b;
        u[j] = o_lo.vadd(o_hi);
        v[Q - j] = o_lo.vsub(o_hi);
    }
    v[0] = c[N - 1].vmul(sqrt2);
    (a, b, u, v)
}

/// Radix-4 second half: Perera-Liu on the even half (`a`, `b`) fused with the
/// split-radix DCT-IV rotations on the odd half (`u`, `v`).
#[inline(always)]
fn radix4_combine<V: IdctLane, const N: usize, const Q: usize>(
    c: &mut [V; N],
    (a, b, u, v): &([V; Q], [V; Q], [V; Q], [V; Q]),
    weights: &[(f32, f32, f32, f32); Q],
) {
    let m = N / 2;
    for i in 0..Q {
        let (w_half, t, cs, sc) = weights[i];
        let w_half = V::splat(w_half);
        let e_lo = b[i].vfma(w_half, a[i]);
        let e_hi = b[i].vfnma(w_half, a[i]);
        let t = V::splat(t);
        let p = v[i].vfma(t, u[i]);
        let q = u[i].vfnma(t, v[i]);
        let cs = V::splat(cs);
        let sc = V::splat(sc);
        c[i] = p.vfma(cs, e_lo);
        c[N - 1 - i] = p.vfnma(cs, e_lo);
        c[m - 1 - i] = q.vfnma(sc, e_hi);
        c[m + i] = q.vfma(sc, e_hi);
    }
}

/// In-place unnormalised 64-point IDCT (Radix-4, 16-point leaves).
#[inline(always)]
pub(crate) fn idct64<V: IdctLane>(c: &mut [V; 64]) {
    let mut q: ([V; 16], [V; 16], [V; 16], [V; 16]) = radix4_split(c);
    idct16(&mut q.0);
    idct16(&mut q.1);
    idct16(&mut q.2);
    idct16(&mut q.3);
    radix4_combine(c, &q, &RADIX4_WEIGHTS_64);
}

/// In-place unnormalised 128-point IDCT (Radix-4, 32-point leaves).
#[inline(always)]
pub(crate) fn idct128<V: IdctLane>(c: &mut [V; 128]) {
    let mut q: ([V; 32], [V; 32], [V; 32], [V; 32]) = radix4_split(c);
    idct32(&mut q.0);
    idct32(&mut q.1);
    idct32(&mut q.2);
    idct32(&mut q.3);
    radix4_combine(c, &q, &RADIX4_WEIGHTS_128);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(c: &[f32]) -> Vec<f64> {
        let n = c.len();
        (0..n)
            .map(|x| {
                let mut s = c[0] as f64;
                for (k, &ck) in c.iter().enumerate().skip(1) {
                    s += std::f64::consts::SQRT_2
                        * ck as f64
                        * (std::f64::consts::PI * (k * (2 * x + 1)) as f64 / (2 * n) as f64).cos();
                }
                s
            })
            .collect()
    }

    fn check<const N: usize>(f: fn(&mut [f32; N])) {
        let mut seed = 0x9e37_79b9u32 ^ N as u32;
        for _ in 0..8 {
            let mut c = [0f32; N];
            for v in &mut c {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *v = (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            }
            let want = reference(&c);
            let mut got = c;
            f(&mut got);
            for (g, w) in got.iter().zip(&want) {
                assert!((*g as f64 - w).abs() < 2e-5 * N as f64, "N={N} {g} vs {w}");
            }
        }
    }

    #[test]
    fn split_radix_matches_reference() {
        check::<8>(idct8);
        check::<16>(idct16);
        check::<32>(idct32);
        check::<64>(idct64);
        check::<128>(idct128);
    }
}
