// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
// SPDX-License-Identifier: MPL-2.0

//! Policy: the automatic layer operates exclusively in `f32` (with a hardware FPU) or Q1.31
//! (on FPU-less targets or with `native-q31`). Legacy Q1.15 engines are manual opt-in only and
//! are never part of `AutoConvolver`.
#![cfg(feature = "auto")]

use rtconv_simd::auto::{AutoElem, NATIVE_DOMAIN, NativeElem, NumericDomain};

/// What the build must select, from the user's features and the target.
fn expected_domain() -> NumericDomain {
    if cfg!(feature = "native-q31") || cfg!(rtconv_no_fpu) {
        NumericDomain::FixedQ31
    } else {
        NumericDomain::Float32
    }
}

#[test]
fn native_domain_follows_the_target_and_the_user_configuration() {
    assert_eq!(NATIVE_DOMAIN, expected_domain());
    assert_eq!(<NativeElem as AutoElem>::DOMAIN, NATIVE_DOMAIN);
    // `f32` and `i32` are both 4 bytes; Q1.15 (`i16`) is never part of `auto`.
    assert_eq!(core::mem::size_of::<NativeElem>(), 4);
}

#[test]
fn the_workspace_type_is_the_explicit_per_instance_choice() {
    // `f32` workspace -> `f32` engines (where an FPU path exists), `i32` -> Q1.31 (where compiled).
    #[cfg(rtconv_q31)]
    assert_eq!(<i32 as AutoElem>::DOMAIN, NumericDomain::FixedQ31);
    #[cfg(not(rtconv_no_fpu))]
    assert_eq!(<f32 as AutoElem>::DOMAIN, NumericDomain::Float32);
}
