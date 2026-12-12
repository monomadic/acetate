//! Device residency for a network's weights.
//!
//! `metal_bridge::resident::register` is `unsafe`: the slice must stay alive,
//! unchanged and at the same address until `unregister`. Every network here
//! owns its `Tensor`s in `Vec<f32>` buffers that are never resized after
//! load, and unregisters them in `Drop`, which is what makes the call sound.

use acetate_core::weights::Tensor;

/// Register every tensor for the lifetime of `owner`.
///
/// # Safety
/// The caller's `Drop` must call [`release`] with the same tensors, and must
/// not mutate or reallocate their buffers in between.
pub unsafe fn hold(tensors: &[&Tensor]) {
    #[cfg(target_os = "macos")]
    for t in tensors {
        // SAFETY: upheld by the caller per the contract above.
        unsafe { metal_bridge::resident::register(&t.data) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = tensors;
}

pub fn release(tensors: &[&Tensor]) {
    #[cfg(target_os = "macos")]
    for t in tensors {
        metal_bridge::resident::unregister(&t.data);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = tensors;
}
