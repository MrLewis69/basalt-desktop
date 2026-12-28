//! Windows-only helpers for building wry child webviews outside a GPUI borrow.
//!
//! wry's WebView2 creation blocks on a nested Win32 message pump (webview2-com's
//! `wait_with_pump`). Running that pump inside a GPUI frame draw re-enters the
//! window procedure: a queued foreground task gets dispatched while the frame
//! loop still holds the `App` borrow, and `AsyncApp::update` panics on the
//! double `borrow_mut`. Paint closures therefore only *schedule* the build (via
//! the foreground executor); the actual `build_as_child` runs from that task,
//! where no borrow is held and the pump is safe.

use std::num::NonZeroIsize;
use gpui::Window;
use wry::raw_window_handle::{
    HandleError, HasWindowHandle, RawWindowHandle, WindowHandle, Win32WindowHandle,
};

/// A `HasWindowHandle` around a raw HWND, so a webview can be parented to the
/// GPUI window from a context that holds no GPUI borrow.
pub struct HwndParent(pub NonZeroIsize);

impl HasWindowHandle for HwndParent {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: the HWND belongs to the live GPUI window on this thread.
        // Callers check `hwnd_alive` before building, and the build task runs
        // on the main thread while the window exists.
        Ok(unsafe {
            WindowHandle::borrow_raw(RawWindowHandle::Win32(Win32WindowHandle::new(self.0)))
        })
    }
}

/// The GPUI window's HWND, when its platform handle is Win32.
pub fn window_hwnd(window: &Window) -> Option<NonZeroIsize> {
    // UFCS: gpui's `Window` has an inherent `window_handle()` (returning an
    // `AnyWindowHandle`) that shadows the trait method.
    match HasWindowHandle::window_handle(window).ok()?.as_raw() {
        RawWindowHandle::Win32(w) => Some(w.hwnd),
        _ => None,
    }
}

/// Whether `hwnd` still belongs to a live window (false once the app is quitting).
pub fn hwnd_alive(hwnd: NonZeroIsize) -> bool {
    // SAFETY: querying window state for a handle captured on this thread.
    unsafe { windows_sys::Win32::UI::WindowsAndMessaging::IsWindow(hwnd.get() as *mut _) != 0 }
}