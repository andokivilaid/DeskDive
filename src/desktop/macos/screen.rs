//! Quartz places screens in points. The model, frame and HUD use backing pixels.
use super::objc::{Id, Pool, class, msg};
use super::*;
use core_graphics::image::{CGImage, CGImageAlphaInfo, CGImageByteOrderInfo};
use core_graphics::{
    base::{kCGBitmapByteOrder32Big, kCGImageAlphaPremultipliedLast},
    color_space::CGColorSpace,
    context::CGContext,
    display::{CFArray, CGDisplay, CGSize},
    window,
};
use foreign_types::ForeignType;
use std::ffi::{CStr, c_char, c_void};
use std::ptr::NonNull;

#[derive(Clone, Copy)]
pub(crate) struct Screen {
    pub(crate) points: CGRect,
    pub(crate) pixels: Rect,
    pub(crate) scale: f64,
    id: u32,
    primary: bool,
}

impl Screen {
    pub(crate) fn info(&self) -> MonitorInfo {
        MonitorInfo {
            id: self.id.to_string(),
            bounds: self.pixels,
            primary: self.primary,
            scale_factor: self.scale,
        }
    }

    pub(crate) fn to_point(self, x: i32, y: i32) -> CGPoint {
        CGPoint::new(
            self.points.origin.x + f64::from(x - self.pixels.x) / self.scale,
            self.points.origin.y + f64::from(y - self.pixels.y) / self.scale,
        )
    }

    pub(super) fn to_pixels(self, p: CGPoint) -> (i32, i32) {
        (
            self.pixels.x + ((p.x - self.points.origin.x) * self.scale).floor() as i32,
            self.pixels.y + ((p.y - self.points.origin.y) * self.scale).floor() as i32,
        )
    }
}

// Preserve adjacent display edges. Multiplying a global origin by the local
// scale would overlap a 1x screen immediately to the right of a Retina screen.
fn layout(screens: &mut [Screen], horizontal: bool) {
    let axis = |s: &Screen| {
        let r = s.points;
        if horizontal {
            (r.origin.x, r.size.width)
        } else {
            (r.origin.y, r.size.height)
        }
    };
    screens.sort_by(|a, b| axis(a).0.total_cmp(&axis(b).0));
    let mut offsets = Vec::new();
    let mut origin = 0;
    for s in &mut *screens {
        let (start, size) = axis(s);
        let shift = offsets
            .iter()
            .filter_map(|&(end, offset)| (end <= start).then_some(offset))
            .fold(0., f64::max);
        let pixel = (start + shift).round() as i32;
        if s.primary {
            origin = pixel;
        }
        if horizontal {
            s.pixels.x = pixel;
        } else {
            s.pixels.y = pixel;
        }
        offsets.push((start + size, shift + size * (s.scale - 1.)));
    }
    for s in screens {
        if horizontal {
            s.pixels.x -= origin;
        } else {
            s.pixels.y -= origin;
        }
    }
}

pub(crate) fn screens() -> Result<Vec<Screen>, DesktopError> {
    let mut screens = Vec::new();
    for id in CGDisplay::active_displays()
        .map_err(|e| DesktopError::Unavailable(format!("CGGetActiveDisplayList ({e})")))?
    {
        let d = CGDisplay::new(id);
        if d.mirrors_display() != 0 {
            continue;
        }
        let points = d.bounds();
        let mode = d
            .display_mode()
            .ok_or_else(|| DesktopError::Unavailable(format!("CGDisplayCopyDisplayMode ({id})")))?;
        let scale = mode.pixel_width() as f64 / mode.width() as f64;
        screens.push(Screen {
            id,
            primary: d.is_main(),
            points,
            scale,
            pixels: Rect {
                x: 0,
                y: 0,
                width: (points.size.width * scale).round() as u32,
                height: (points.size.height * scale).round() as u32,
            },
        });
    }
    if screens.is_empty() {
        return Err(DesktopError::Unavailable(
            "CGGetActiveDisplayList (empty)".into(),
        ));
    }
    layout(&mut screens, true);
    layout(&mut screens, false);
    screens.sort_by_key(|s| (!s.primary, s.id));
    Ok(screens)
}

#[repr(C)]
struct Screenshot {
    display: u32,
    width: u32,
    height: u32,
    image: Option<NonNull<core_graphics::sys::CGImage>>,
}

impl Screenshot {
    fn new(screen: &Screen) -> Self {
        Self {
            display: screen.id,
            width: screen.pixels.width,
            height: screen.pixels.height,
            image: None,
        }
    }

    fn take_image(&mut self) -> Option<CGImage> {
        // A successful bridge call transfers one retained reference.
        self.image
            .take()
            .map(|image| unsafe { CGImage::from_ptr(image.as_ptr()) })
    }
}

impl Drop for Screenshot {
    fn drop(&mut self) {
        drop(self.take_image());
    }
}

unsafe extern "C" {
    fn dd_has_screenshots() -> bool;
    fn dd_screenshots(
        screens: *mut Screenshot,
        count: usize,
        canvas: u32,
        pill: u32,
        failed_display: *mut u32,
    ) -> i64;
}

fn screenshots(screens: &mut [Screenshot], [canvas, pill]: [u32; 2]) -> Result<(), DesktopError> {
    let mut failed_display = 0;
    // The bridge copies its inputs and transfers images only when the batch succeeds.
    let status = unsafe {
        dd_screenshots(
            screens.as_mut_ptr(),
            screens.len(),
            canvas,
            pill,
            &mut failed_display,
        )
    };
    let message = match (status, failed_display) {
        (i64::MIN, _) => "ScreenCaptureKit: incomplete HUD window exclusion".into(),
        (0, 0) => return Ok(()),
        (status, 0) => format!("ScreenCaptureKit capture (error {status})"),
        (status, display) => format!("ScreenCaptureKit display {display} (error {status})"),
    };
    Err(DesktopError::Backend(message))
}

pub(crate) fn capture_capabilities() -> (bool, bool) {
    if !ScreenCaptureAccess.preflight() {
        return (false, false);
    }
    // Do not synchronously capture on the AppKit thread during HUD setup.
    if unsafe { dd_has_screenshots() } {
        return (true, true);
    }
    let sample = CGRect::new(&CGPoint::default(), &CGSize::new(1., 1.));
    let direct = CGDisplay::main().image_for_rect(sample).is_some();
    let filtered = window::create_window_list(window::kCGWindowListOptionOnScreenOnly, 0)
        .and_then(|ids| {
            window::create_image_from_array(
                sample,
                ids.into_untyped(),
                window::kCGWindowImageBestResolution,
            )
        })
        .is_some();
    (direct, filtered)
}

pub(super) fn capture(screens: &[Screen], bounds: Rect) -> Result<RgbaImage, DesktopError> {
    if !ScreenCaptureAccess.preflight() {
        return Err(DesktopError::Unavailable(
            "CGPreflightScreenCaptureAccess".into(),
        ));
    }
    let selected = screens
        .iter()
        .filter(|s| bounds.contains(s.pixels.x, s.pixels.y));
    if unsafe { dd_has_screenshots() } {
        let (excluded, generation) = HUD.lock().unwrap().snapshot().ok_or_else(|| {
            DesktopError::Backend("HUD window IDs unavailable for ScreenCaptureKit capture".into())
        })?;
        let mut targets = selected.clone().map(Screenshot::new);
        let mut first = targets.next();
        let mut batch;
        let requests = if let Some(second) = targets.next() {
            batch = Vec::with_capacity(screens.len());
            batch.extend(first);
            batch.push(second);
            batch.extend(targets);
            batch.as_mut_slice()
        } else {
            first.as_mut_slice()
        };
        screenshots(requests, excluded)?;
        if HUD.lock().unwrap().generation != generation {
            return Err(DesktopError::Backend(
                "HUD windows changed during ScreenCaptureKit capture".into(),
            ));
        }
        return compose_screenshots(bounds, selected, requests);
    }

    let hud = HUD.lock().unwrap().visible;
    let windows = if let Some(hud) = hud {
        // Window IDs are stored as pointer-sized values, not CFNumbers.
        let mut ids = window::create_window_list(window::kCGWindowListOptionOnScreenOnly, 0)
            .ok_or_else(|| DesktopError::Backend("CGWindowListCreate".into()))?
            .get_all_values();
        ids.retain(|id| !hud.ids.contains(&(*id as usize as u32)));
        Some(CFArray::from_copyable(&ids))
    } else {
        None
    };
    compose(
        bounds,
        selected.map(|s| {
            let image = if let Some(windows) = &windows {
                window::create_image_from_array(
                    s.points,
                    windows.to_untyped(),
                    window::kCGWindowImageBestResolution,
                )
            } else {
                CGDisplay::new(s.id).image()
            }
            .ok_or_else(|| DesktopError::Backend(format!("Quartz display capture ({})", s.id)))?;
            Ok((s.pixels, image))
        }),
    )
}

fn compose_screenshots<'a>(
    bounds: Rect,
    screens: impl Iterator<Item = &'a Screen>,
    requests: &mut [Screenshot],
) -> Result<RgbaImage, DesktopError> {
    compose(
        bounds,
        screens.zip(requests).map(|(screen, request)| {
            let image = request.take_image().ok_or_else(|| {
                DesktopError::Backend(format!("Missing ScreenCaptureKit display {}", screen.id))
            })?;
            Ok((screen.pixels, image))
        }),
    )
}

unsafe extern "C" {
    fn CGImageGetBitmapInfo(image: core_graphics::sys::CGImageRef) -> u32;
    fn CGImageGetColorSpace(
        image: core_graphics::sys::CGImageRef,
    ) -> core_graphics::sys::CGColorSpaceRef;
    fn CGColorSpaceGetModel(space: core_graphics::sys::CGColorSpaceRef) -> i32;
}

const CG_BITMAP_ALPHA_INFO_MASK: u32 = 0x1F;
const CG_COLOR_SPACE_MODEL_RGB: i32 = 1;

#[derive(Clone, Copy)]
enum PixelLayout {
    RgbaDirect,
    RgbaSkip,
    BgraDirect,
    BgraSkip,
}

#[inline]
fn convert_rows(
    src: &[u8],
    stride: usize,
    row_bytes: usize,
    y0: usize,
    layout: PixelLayout,
    dst: &mut [std::mem::MaybeUninit<u8>],
) {
    for (dy, dst_row) in dst.chunks_exact_mut(row_bytes).enumerate() {
        let start = (y0 + dy) * stride;
        let src_row = &src[start..start + row_bytes];
        match layout {
            PixelLayout::RgbaDirect => {
                // SAFETY: `&[u8]` and `&[MaybeUninit<u8>]` have identical layout.
                let src_uninit = unsafe {
                    std::slice::from_raw_parts(
                        src_row.as_ptr().cast::<std::mem::MaybeUninit<u8>>(),
                        row_bytes,
                    )
                };
                dst_row.copy_from_slice(src_uninit);
            }
            PixelLayout::RgbaSkip => {
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0)
                {
                    d[0].write(s[0]);
                    d[1].write(s[1]);
                    d[2].write(s[2]);
                    d[3].write(255);
                }
            }
            PixelLayout::BgraDirect => {
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0)
                {
                    d[0].write(s[2]);
                    d[1].write(s[1]);
                    d[2].write(s[0]);
                    d[3].write(s[3]);
                }
            }
            PixelLayout::BgraSkip => {
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<4>().0)
                {
                    d[0].write(s[2]);
                    d[1].write(s[1]);
                    d[2].write(s[0]);
                    d[3].write(255);
                }
            }
        }
    }
}

/// Fast single-display pixel extraction avoiding zero-fill and `CGContext`
/// software compositing when the `CGImage` already matches `bounds` in 8-bit
/// 32-bpp RGB/RGBA or BGRA layout.
fn extract_direct(bounds: Rect, image: &CGImage) -> Option<RgbaImage> {
    let width = bounds.width as usize;
    let height = bounds.height as usize;
    if width == 0
        || height == 0
        || image.width() != width
        || image.height() != height
        || image.bits_per_component() != 8
        || image.bits_per_pixel() != 32
    {
        return None;
    }
    let (bitmap_info, color_model) = unsafe {
        let cs = CGImageGetColorSpace(image.as_ptr());
        let model = if cs.is_null() {
            -1
        } else {
            CGColorSpaceGetModel(cs)
        };
        (CGImageGetBitmapInfo(image.as_ptr()), model)
    };
    if color_model != CG_COLOR_SPACE_MODEL_RGB {
        return None;
    }
    let byte_order = bitmap_info & (CGImageByteOrderInfo::CGImageByteOrderMask as u32);
    let alpha = bitmap_info & CG_BITMAP_ALPHA_INFO_MASK;
    let row_bytes = width * 4;
    let stride = image.bytes_per_row();
    if stride < row_bytes {
        return None;
    }
    let is_rgba_order = byte_order == 0 || byte_order == kCGBitmapByteOrder32Big;
    let is_bgra_order = byte_order == (CGImageByteOrderInfo::CGImageByteOrder32Little as u32);
    let layout = if is_rgba_order
        && matches!(
            alpha,
            x if x == CGImageAlphaInfo::CGImageAlphaPremultipliedLast as u32
                || x == CGImageAlphaInfo::CGImageAlphaLast as u32
        ) {
        PixelLayout::RgbaDirect
    } else if is_rgba_order && alpha == CGImageAlphaInfo::CGImageAlphaNoneSkipLast as u32 {
        PixelLayout::RgbaSkip
    } else if is_bgra_order
        && matches!(
            alpha,
            x if x == CGImageAlphaInfo::CGImageAlphaPremultipliedFirst as u32
                || x == CGImageAlphaInfo::CGImageAlphaFirst as u32
        )
    {
        PixelLayout::BgraDirect
    } else if is_bgra_order && alpha == CGImageAlphaInfo::CGImageAlphaNoneSkipFirst as u32 {
        PixelLayout::BgraSkip
    } else {
        return None;
    };

    let data = image.data();
    let src = data.bytes();
    let needed = (height - 1).checked_mul(stride)?.checked_add(row_bytes)?;
    if src.len() < needed {
        return None;
    }

    let total = row_bytes.checked_mul(height)?;
    let mut out = Vec::<u8>::with_capacity(total);
    if matches!(layout, PixelLayout::RgbaDirect) && stride == row_bytes {
        out.extend_from_slice(&src[..total]);
        return RgbaImage::from_raw(bounds.width, bounds.height, out);
    }

    let threads = if width.saturating_mul(height) >= 500_000 && height >= 64 {
        static WORKERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        (*WORKERS.get_or_init(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
                .min(4)
        }))
        .min(height / 32)
        .max(1)
    } else {
        1
    };

    let spare = &mut out.spare_capacity_mut()[..total];
    if threads == 1 {
        convert_rows(src, stride, row_bytes, 0, layout, spare);
    } else {
        let rows_per_strip = height.div_ceil(threads);
        std::thread::scope(|s| {
            let mut strips = spare.chunks_mut(rows_per_strip * row_bytes).enumerate();
            let first = strips.next();
            for (idx, chunk) in strips {
                let y0 = idx * rows_per_strip;
                s.spawn(move || convert_rows(src, stride, row_bytes, y0, layout, chunk));
            }
            if let Some((_, chunk)) = first {
                convert_rows(src, stride, row_bytes, 0, layout, chunk);
            }
        });
    }
    // SAFETY: `spare` covers `0..total` in exact `row_bytes` rows and every
    // element was written by `convert_rows`.
    unsafe {
        out.set_len(total);
    }
    RgbaImage::from_raw(bounds.width, bounds.height, out)
}

fn compose(
    bounds: Rect,
    images: impl IntoIterator<Item = Result<(Rect, CGImage), DesktopError>>,
) -> Result<RgbaImage, DesktopError> {
    let mut iter = images.into_iter();
    let first = match iter.next() {
        Some(item) => item?,
        None => return Ok(RgbaImage::new(bounds.width, bounds.height)),
    };
    let second = match iter.next() {
        Some(item) => Some(item?),
        None => {
            if first.0 == bounds
                && let Some(frame) = extract_direct(bounds, &first.1)
            {
                return Ok(frame);
            }
            None
        }
    };
    compose_cgcontext(
        bounds,
        std::iter::once(Ok(first))
            .chain(second.into_iter().map(Ok))
            .chain(iter),
    )
}

fn compose_cgcontext(
    bounds: Rect,
    images: impl IntoIterator<Item = Result<(Rect, CGImage), DesktopError>>,
) -> Result<RgbaImage, DesktopError> {
    let mut frame = RgbaImage::new(bounds.width, bounds.height);
    // The context borrows the frame allocation, and is dropped before the frame is returned.
    let context = CGContext::create_bitmap_context(
        Some(frame.as_mut_ptr().cast()),
        bounds.width as usize,
        bounds.height as usize,
        8,
        bounds.width as usize * 4,
        &CGColorSpace::create_device_rgb(),
        kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast,
    );
    for image in images {
        let (b, image) = image?;
        let offset = CGPoint::new(
            f64::from(b.x - bounds.x),
            f64::from(bounds.height) - f64::from(b.y - bounds.y) - f64::from(b.height),
        );
        context.draw_image(
            CGRect::new(&offset, &CGSize::new(b.width.into(), b.height.into())),
            &image,
        );
    }
    drop(context);
    Ok(frame)
}

type Ref = *const c_void;
unsafe extern "C" {
    fn CFDictionaryGetValue(dict: Ref, key: Ref) -> Id;
    fn CGRectMakeWithDictionaryRepresentation(value: Ref, rect: *mut CGRect) -> bool;
}

pub(super) fn active_window(screens: &[Screen]) -> Option<WindowInfo> {
    let _pool = Pool::new();
    let pid = unsafe {
        let workspace = msg!(class(c"NSWorkspace"), c"sharedWorkspace", Id);
        let front = msg!(workspace, c"frontmostApplication", Id);
        msg!(front, c"processIdentifier", i32)
    };
    if pid <= 0 {
        return None;
    }
    let list = window::copy_window_info(
        window::kCGWindowListOptionOnScreenOnly | window::kCGWindowListExcludeDesktopElements,
        0,
    )?;
    // Quartz returns front-to-back dictionaries. CFNumber and CFString are
    // toll-free bridged to NSNumber and NSString and borrowed from the list.
    for dict in &list {
        unsafe {
            let value = |key| CFDictionaryGetValue(*dict, key);
            if msg!(value(window::kCGWindowOwnerPID.cast()), c"intValue", i32) != pid
                || msg!(value(window::kCGWindowLayer.cast()), c"intValue", i32) != 0
            {
                continue;
            }
            let string = |key| {
                let text = msg!(value(key), c"UTF8String", *const c_char);
                (!text.is_null()).then(|| CStr::from_ptr(text).to_string_lossy().into_owned())
            };
            let id = msg!(
                value(window::kCGWindowNumber.cast()),
                c"unsignedIntValue",
                u32
            );
            let value = value(window::kCGWindowBounds.cast());
            let mut rect = CGRect::default();
            let bounds =
                if !value.is_null() && CGRectMakeWithDictionaryRepresentation(value, &mut rect) {
                    screens
                        .iter()
                        .find(|s| s.points.is_intersects(&rect))
                        .map(|s| {
                            let (x, y) = s.to_pixels(rect.origin);
                            Rect {
                                x,
                                y,
                                width: (rect.size.width * s.scale).round() as u32,
                                height: (rect.size.height * s.scale).round() as u32,
                            }
                        })
                } else {
                    None
                };
            return Some(WindowInfo {
                id: id.to_string(),
                title: string(window::kCGWindowName.cast()).unwrap_or_default(),
                app: string(window::kCGWindowOwnerName.cast()),
                bounds,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_BOUNDS: Rect = Rect {
        x: -2,
        y: -1,
        width: 6,
        height: 4,
    };

    fn fixture_screens() -> [Screen; 2] {
        let left = Rect {
            width: 2,
            height: 2,
            ..FIXTURE_BOUNDS
        };
        let right = Rect {
            x: 1,
            y: 0,
            width: 3,
            height: 3,
        };
        [(1, left), (2, right)].map(|(id, pixels)| Screen {
            id,
            pixels,
            points: CGRect::default(),
            scale: 1.,
            primary: id == 1,
        })
    }

    #[repr(C)]
    #[derive(Default)]
    struct CaptureStats {
        lookups: u32,
        starts: u32,
        excluded: [u32; 2],
        completed: u32,
        late: u32,
        failure: u32,
    }

    #[repr(u32)]
    #[derive(Debug)]
    enum Scenario {
        Success,
        LateImage,
        LateSignal,
        DisplayError,
    }

    #[link(name = "deskdive_capture_fixture", kind = "static")]
    unsafe extern "C" {
        fn dd_test_capture(
            screens: *mut Screenshot,
            images: *const *mut core_graphics::sys::CGImage,
            canvas: u32,
            pill: u32,
            scenario: Scenario,
            stats: *mut CaptureStats,
        ) -> i64;
    }

    fn fixture_capture(
        [canvas, pill]: [u32; 2],
        scenario: Scenario,
    ) -> (i64, CaptureStats, [Screenshot; 2]) {
        let tile = |screen: &Screen, red, blue| {
            let width = screen.pixels.width as usize;
            let height = screen.pixels.height as usize;
            let context = CGContext::create_bitmap_context(
                None,
                width,
                height,
                8,
                width * 4,
                &CGColorSpace::create_device_rgb(),
                kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast,
            );
            context.set_rgb_fill_color(red, 0., blue, 1.);
            context.fill_rect(CGRect::new(
                &CGPoint::default(),
                &CGSize::new(width as f64, height as f64),
            ));
            context.create_image().unwrap()
        };
        let displays = fixture_screens();
        let images = [tile(&displays[0], 1., 0.), tile(&displays[1], 0., 1.)];
        let mut requests = displays.each_ref().map(Screenshot::new);
        let mut stats = CaptureStats::default();
        let status = unsafe {
            dd_test_capture(
                requests.as_mut_ptr(),
                images.each_ref().map(CGImage::as_ptr).as_ptr(),
                canvas,
                pill,
                scenario,
                &mut stats,
            )
        };
        (status, stats, requests)
    }

    #[test]
    fn capture_fixture_preserves_pixels_and_excludes_both_hud_windows() {
        let expected = RgbaImage::from_fn(6, 4, |x, y| {
            image::Rgba(if x < 2 && y < 2 {
                [255, 0, 0, 255]
            } else if x >= 3 && y >= 1 {
                [0, 0, 255, 255]
            } else {
                [0, 0, 0, 0]
            })
        });
        for scenario in [Scenario::Success, Scenario::LateSignal] {
            let (status, stats, mut requests) = fixture_capture([1, 2], scenario);
            assert_eq!(status, 0);
            assert_eq!((stats.lookups, stats.starts, stats.completed), (1, 2, 2));
            assert_eq!(stats.excluded, [0b011; 2]);
            let frame =
                compose_screenshots(FIXTURE_BOUNDS, fixture_screens().iter(), &mut requests)
                    .unwrap();
            assert_eq!(frame, expected);
        }
    }

    #[test]
    fn capture_fixture_rejects_incomplete_hud_exclusion_before_capturing() {
        for ids in [[1, u32::MAX], [u32::MAX, 2], [u32::MAX, u32::MAX - 1]] {
            let (status, stats, requests) = fixture_capture(ids, Scenario::Success);
            assert_eq!(status, i64::MIN);
            assert_eq!((stats.lookups, stats.starts), (1, 0));
            assert!(requests.iter().all(|request| request.image.is_none()));
        }
    }

    #[test]
    fn capture_fixture_discards_partial_batches() {
        for (scenario, expected) in [
            (Scenario::LateImage, (60, 0, 1, 1)),
            (Scenario::DisplayError, (42, 2, 2, 0)),
        ] {
            let (status, stats, requests) = fixture_capture([1, 2], scenario);
            // Darwin ETIMEDOUT is 60. The scripted display error is 42.
            assert_eq!(
                (status, stats.failure, stats.completed, stats.late),
                expected
            );
            assert_eq!((stats.lookups, stats.starts), (1, 2));
            assert!(requests.iter().all(|request| request.image.is_none()));
        }
    }

    #[test]
    #[ignore = "requires macOS 14+, screen recording permission and a visible window"]
    fn screen_capture_kit_requires_complete_hud_exclusion() {
        assert!(unsafe { dd_has_screenshots() });
        let display = screens().unwrap()[0];
        let grab = |ids| screenshots(&mut [Screenshot::new(&display)], ids);
        // Pick an ID that ScreenCaptureKit actually exposes. The Quartz
        // list can also include system windows that aren't shareable.
        let windows = window::create_window_list(window::kCGWindowListOptionOnScreenOnly, 0)
            .unwrap()
            .get_all_values();
        let visible = windows
            .into_iter()
            .map(|id| id as usize as u32)
            .filter(|&id| id != 0)
            .find(|&id| grab([id, 0]).is_ok())
            .expect("a shareable window");
        grab([0, visible]).unwrap();
        for ids in [
            [visible, u32::MAX],
            [u32::MAX, visible],
            [u32::MAX, u32::MAX - 1],
        ] {
            assert!(matches!(grab(ids), Err(DesktopError::Backend(msg))
                if msg.contains("incomplete HUD window exclusion")));
        }
    }

    // Opt in on a Mac with two active displays and screen recording permission.
    // No pixels leave this process.
    #[test]
    #[ignore = "requires macOS 14+, screen recording permission and two displays"]
    fn screen_capture_kit_multiple_displays() {
        assert!(unsafe { dd_has_screenshots() });
        let displays = screens().unwrap();
        assert!(displays.len() >= 2);
        let mapper =
            crate::desktop::CoordinateMapper::new(displays.iter().map(Screen::info).collect())
                .unwrap();
        let desktop = mapper.bounds(None).unwrap();
        let combined = capture(&displays, desktop).unwrap();
        assert_eq!(combined.dimensions(), (desktop.width, desktop.height));
        for display in &displays {
            let b = display.pixels;
            let single = capture(&displays, b).unwrap();
            assert_eq!(single.dimensions(), (b.width, b.height));
            let offset = (b.x.abs_diff(desktop.x), b.y.abs_diff(desktop.y));
            // A transparent region means this screen was skipped in composition.
            for (frame, (x, y)) in [(&single, (0, 0)), (&combined, offset)] {
                assert_ne!(frame.get_pixel(x + b.width / 2, y + b.height / 2)[3], 0);
            }
        }
    }

    #[test]
    fn backing_pixel_edges_survive_mixed_scales_and_negative_origins() {
        let display = |x: f64, y: f64, scale: f64| Screen {
            id: 0,
            primary: x == 0. && y == 0.,
            scale,
            points: CGRect::new(&CGPoint::new(x, y), &CGSize::new(1440., 900.)),
            pixels: Rect {
                x: 0,
                y: 0,
                width: (1440. * scale) as u32,
                height: (900. * scale) as u32,
            },
        };
        let mut screens = [
            display(-1440., 0., 2.),
            display(0., 0., 2.),
            display(1440., 0., 1.),
            display(0., -900., 1.),
        ];
        layout(&mut screens, true);
        layout(&mut screens, false);
        for screen in screens {
            let b = screen.pixels;
            let origin = screen.points.origin;
            assert_eq!(b.x, (origin.x * 2.) as i32);
            assert_eq!(b.y, origin.y as i32);
            let last = (b.x + b.width as i32 - 1, b.y + b.height as i32 - 1);
            assert_eq!(screen.to_pixels(screen.to_point(last.0, last.1)), last);
        }
    }

    #[test]
    fn direct_compose_matches_cgcontext_for_rgba_and_bgra() {
        use core_graphics::base::{kCGBitmapByteOrder32Little, kCGImageAlphaPremultipliedFirst};
        for bounds in [
            Rect {
                x: 0,
                y: 0,
                width: 64,
                height: 32,
            },
            // Exercise the parallel strip path (>= 500k pixels).
            Rect {
                x: 0,
                y: 0,
                width: 1000,
                height: 600,
            },
        ] {
            for info in [
                kCGBitmapByteOrder32Big | kCGImageAlphaPremultipliedLast,
                kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst,
            ] {
                let ctx = CGContext::create_bitmap_context(
                    None,
                    bounds.width as usize,
                    bounds.height as usize,
                    8,
                    // Deliberately pad bytes_per_row to exercise strided copies.
                    bounds.width as usize * 4 + 64,
                    &CGColorSpace::create_device_rgb(),
                    info,
                );
                ctx.set_rgb_fill_color(0.2, 0.6, 0.8, 1.0);
                ctx.fill_rect(CGRect::new(
                    &CGPoint::default(),
                    &CGSize::new(bounds.width.into(), bounds.height.into()),
                ));
                let image = ctx.create_image().unwrap();
                let direct = extract_direct(bounds, &image).expect("direct extraction");
                let fallback = compose_cgcontext(bounds, [Ok((bounds, image))]).unwrap();
                assert_eq!(direct, fallback, "bounds={bounds:?} bitmap_info={info:#x}");
            }
        }
    }
}
