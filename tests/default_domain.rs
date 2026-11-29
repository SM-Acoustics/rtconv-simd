// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics) and contributors
// SPDX-License-Identifier: MPL-2.0

//! Policy: the default numeric domain of the automatic layer is `f32` or Q1.31 (32-bit integers),
//! chosen by the target; Q1.15 only when the user asks for it (`native-q15`, the compact profile,
//! or an explicit `i16` workspace). A change that made Q1.15 the default would fail here.
#![cfg(feature = "auto")]

use rtconv_simd::auto::{AutoElem, NATIVE_DOMAIN, NativeElem, NumericDomain};

/// What the build must select, from the user's features and the target.
fn expected_domain() -> NumericDomain {
    if cfg!(feature = "native-q31") {
        NumericDomain::FixedQ31 // forced on any target; wins over `native-q15`
    } else if cfg!(feature = "native-q15") {
        NumericDomain::FixedQ15 // the user asked for the compact profile
    } else if cfg!(rtconv_no_fpu) {
        NumericDomain::FixedQ31 // FPU-less target: 32-bit integers
    } else {
        NumericDomain::Float32 // target with a hardware FPU
    }
}

#[test]
fn native_domain_follows_the_target_and_the_user_configuration() {
    assert_eq!(NATIVE_DOMAIN, expected_domain());
    assert_eq!(<NativeElem as AutoElem>::DOMAIN, NATIVE_DOMAIN);
}

#[test]
fn q15_is_never_the_native_domain_unless_requested() {
    let asked_for_q15 = cfg!(feature = "native-q15") && !cfg!(feature = "native-q31");
    if !asked_for_q15 {
        assert_ne!(NATIVE_DOMAIN, NumericDomain::FixedQ15);
        // `f32` and `i32` are both 4 bytes; `i16` would be 2.
        assert_eq!(core::mem::size_of::<NativeElem>(), 4);
    }
}

#[test]
fn the_workspace_type_is_the_explicit_per_instance_choice() {
    // `f32` workspace -> `f32` engines (only where an FPU path exists), `i32` -> Q1.31,
    // `i16` -> Q1.15: the domain of an instance is the domain of its workspace element.
    assert_eq!(<i16 as AutoElem>::DOMAIN, NumericDomain::FixedQ15);
    #[cfg(rtconv_q31)]
    assert_eq!(<i32 as AutoElem>::DOMAIN, NumericDomain::FixedQ31);
    #[cfg(not(rtconv_no_fpu))]
    assert_eq!(<f32 as AutoElem>::DOMAIN, NumericDomain::Float32);
}
