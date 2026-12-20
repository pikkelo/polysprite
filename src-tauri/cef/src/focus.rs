use cef::{ImplBrowser, ImplBrowserHost};
use gdk4_x11::{
    gdk, glib,
    prelude::*,
    x11::{xinput2, xlib},
    X11Display, X11Surface,
};

// GTK can stay active across minimize/restore and ignore focus returning from a child.
// Chromium needs the actual X focus to keep its select popups open.
pub fn install<R: tauri::Runtime>(webview: tauri::Webview<R>) {
    let Some(display) = gdk::Display::default().and_downcast::<X11Display>() else {
        return;
    };
    let Ok(window) = webview.window().gtk_window() else {
        return;
    };
    let window = window.downgrade();
    let xi = xinput_opcode(&display);

    // Tauri exposes the GTK window but doesn't re-export GTK's NativeExt.
    unsafe extern "C" {
        fn gtk_native_get_surface(native: glib::ffi::gpointer) -> *mut gdk::ffi::GdkSurface;
    }
    // SAFETY: GDK lends the event and its cookie for this signal on the GTK thread.
    // The live ApplicationWindow implements GtkNative. Both XIDs map to its one surface.
    unsafe {
        display.connect_xevent(move |display, event| {
            let Some(surface) = focus_target(&*event, xi)
                .and_then(|xid| X11Surface::lookup_for_display(display, xid))
            else {
                return glib::Propagation::Proceed;
            };
            if window.upgrade().is_some_and(|window| {
                gtk_native_get_surface(window.as_ptr().cast()) == surface.as_ptr().cast()
            }) {
                // CEF can dispatch inline on the main thread. Leave GDK's dispatch first.
                let webview = webview.clone();
                glib::idle_add_local_once(move || {
                    let _ = webview.with_webview(|view| {
                        if let Some(view) = view.downcast_ref::<tauri_runtime_cef::Webview>() {
                            focus_page(view);
                        }
                    });
                });
            }
            glib::Propagation::Proceed
        });
    }
}

// Chromium ignores `set_focus` while the pointer is over its window: it then counts as focused already.
fn focus_page(view: &tauri_runtime_cef::Webview) {
    let (Some(host), Ok(xlib)) = (view.browser().host(), xlib::Xlib::open()) else {
        return;
    };
    // SAFETY: CEF runs this on its UI thread, which owns the display and the browser's live window.
    unsafe {
        let display = cef::get_xdisplay() as *mut xlib::Display;
        (xlib.XSetInputFocus)(display, host.window_handle() as _, xlib::RevertToParent, xlib::CurrentTime);
        (xlib.XFlush)(display);
    }
}

fn xinput_opcode(display: &X11Display) -> Option<i32> {
    let xlib = xlib::Xlib::open().ok()?;
    let (mut opcode, mut event, mut error) = Default::default();
    // SAFETY: the display owns this X connection and all three outputs are writable.
    let found = unsafe {
        (xlib.XQueryExtension)(
            display.xdisplay(),
            c"XInputExtension".as_ptr(),
            &mut opcode,
            &mut event,
            &mut error,
        )
    };
    (found != xlib::False).then_some(opcode)
}

// GDK can select XI_FocusIn instead of core FocusIn. Only read a live GDK event.
unsafe fn focus_target(event: &xlib::XEvent, xi: Option<i32>) -> Option<xlib::Window> {
    let (window, mode, detail) = match event.get_type() {
        xlib::FocusIn => {
            let focus = unsafe { event.focus_change };
            (focus.window, focus.mode, focus.detail)
        }
        xlib::GenericEvent => {
            let cookie = unsafe { event.generic_event_cookie };
            if Some(cookie.extension) != xi || cookie.evtype != xinput2::XI_FocusIn {
                return None;
            }
            let focus = unsafe { cookie.data.cast::<xinput2::XIFocusInEvent>().as_ref()? };
            (focus.event, focus.mode, focus.detail)
        }
        _ => return None,
    };
    (detail != xlib::NotifyPointer && !matches!(mode, xlib::NotifyGrab | xlib::NotifyUngrab))
        .then_some(window)
}

#[test]
fn restore_and_child_return_move_focus_but_pointer_and_grabs_do_not() {
    let target = |detail, mode| {
        let mut focus: xlib::XFocusChangeEvent = unsafe { std::mem::zeroed() };
        focus.type_ = xlib::FocusIn;
        focus.detail = detail;
        focus.mode = mode;
        unsafe {
            focus_target(
                &xlib::XEvent {
                    focus_change: focus,
                },
                None,
            )
        }
    };
    assert!(target(xlib::NotifyNonlinear, xlib::NotifyNormal).is_some());
    assert!(target(xlib::NotifyInferior, xlib::NotifyNormal).is_some());
    assert!(target(xlib::NotifyPointer, xlib::NotifyNormal).is_none());
    assert!(target(xlib::NotifyNonlinear, xlib::NotifyGrab).is_none());
    assert!(target(xlib::NotifyNonlinear, xlib::NotifyUngrab).is_none());
}
