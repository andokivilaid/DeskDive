use std::sync::{Arc, OnceLock};

use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ExtendedColorType, RgbaImage, codecs::jpeg::JpegEncoder};
use serde_json::{Value, json};

use crate::{control::ResultMsg, models::ModelError};

#[derive(Clone, Copy)]
struct Span {
    first: usize,
    first_w: u32,
    mid_start: usize,
    mid_end: usize,
    last: usize,
    last_w: u32,
}

fn area_spans(src: u32, dst: u32) -> Vec<Span> {
    let mut spans = Vec::with_capacity(dst as usize);
    let src_u64 = u64::from(src);
    let dst_u64 = u64::from(dst);
    for d in 0..dst_u64 {
        let start = d * src_u64;
        let end = (d + 1) * src_u64;
        let first = (start / dst_u64) as usize;
        let rem0 = (start % dst_u64) as u32;
        let first_w = (dst - rem0).min(src);
        let mid_start = first + 1;
        let mid_end = (end / dst_u64) as usize;
        let last_w = (end % dst_u64) as u32;
        spans.push(Span {
            first,
            first_w,
            mid_start,
            mid_end,
            last: mid_end,
            last_w,
        });
    }
    spans
}

#[inline]
fn downsample_row_rgba_to_rgb(src_row: &[u8], spans: &[Span], dst_w: u32, out: &mut [u32]) {
    for (span, dst) in spans.iter().zip(out.as_chunks_mut::<3>().0) {
        let p0 = span.first * 4;
        let w0 = span.first_w;
        let mut r = u32::from(src_row[p0]) * w0;
        let mut g = u32::from(src_row[p0 + 1]) * w0;
        let mut b = u32::from(src_row[p0 + 2]) * w0;

        if span.mid_start < span.mid_end {
            let mut mr = 0u32;
            let mut mg = 0u32;
            let mut mb = 0u32;
            let slice = &src_row[span.mid_start * 4..span.mid_end * 4];
            for px in slice.as_chunks::<4>().0 {
                mr += u32::from(px[0]);
                mg += u32::from(px[1]);
                mb += u32::from(px[2]);
            }
            r += mr * dst_w;
            g += mg * dst_w;
            b += mb * dst_w;
        }

        if span.last_w > 0 {
            let pl = span.last * 4;
            let wl = span.last_w;
            r += u32::from(src_row[pl]) * wl;
            g += u32::from(src_row[pl + 1]) * wl;
            b += u32::from(src_row[pl + 2]) * wl;
        }

        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
    }
}

#[inline]
fn downsample_row_rgba_to_rgba(
    src_row: &[u8],
    x_offset: usize,
    spans: &[Span],
    dst_w: u32,
    out: &mut [u32],
) {
    let base = x_offset * 4;
    for (span, dst) in spans.iter().zip(out.as_chunks_mut::<4>().0) {
        let p0 = base + span.first * 4;
        let w0 = span.first_w;
        let mut r = u32::from(src_row[p0]) * w0;
        let mut g = u32::from(src_row[p0 + 1]) * w0;
        let mut b = u32::from(src_row[p0 + 2]) * w0;
        let mut a = u32::from(src_row[p0 + 3]) * w0;

        if span.mid_start < span.mid_end {
            let mut mr = 0u32;
            let mut mg = 0u32;
            let mut mb = 0u32;
            let mut ma = 0u32;
            let slice = &src_row[base + span.mid_start * 4..base + span.mid_end * 4];
            for px in slice.as_chunks::<4>().0 {
                mr += u32::from(px[0]);
                mg += u32::from(px[1]);
                mb += u32::from(px[2]);
                ma += u32::from(px[3]);
            }
            r += mr * dst_w;
            g += mg * dst_w;
            b += mb * dst_w;
            a += ma * dst_w;
        }

        if span.last_w > 0 {
            let pl = base + span.last * 4;
            let wl = span.last_w;
            r += u32::from(src_row[pl]) * wl;
            g += u32::from(src_row[pl + 1]) * wl;
            b += u32::from(src_row[pl + 2]) * wl;
            a += u32::from(src_row[pl + 3]) * wl;
        }

        dst[0] = r;
        dst[1] = g;
        dst[2] = b;
        dst[3] = a;
    }
}

fn strip_threads(src_pixels: u64, dst_h: u32) -> usize {
    if src_pixels < 1_500_000 || dst_h < 64 {
        return 1;
    }
    static WORKERS: OnceLock<usize> = OnceLock::new();
    (*WORKERS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(4)
    }))
    .min(dst_h as usize / 32)
    .max(1)
}

#[allow(clippy::too_many_arguments)]
fn render_rgba_strip(
    raw: &[u8],
    row_stride: usize,
    roi_x: usize,
    roi_y: usize,
    x_spans: &[Span],
    y_spans: &[Span],
    dst_w: u32,
    dst_h: u32,
    total_w: u64,
    half: u64,
    use_recip: bool,
    recip: u128,
    out: &mut [u8],
) {
    let dst_comps = dst_w as usize * 4;
    let mut hrow = vec![0u32; dst_comps];
    let mut vacc = vec![0u64; dst_comps];
    let mut cached_sy = usize::MAX;

    for (y_span, dst_row) in y_spans.iter().zip(out.chunks_exact_mut(dst_comps)) {
        vacc.fill(0);

        let mut add_row = |sy: usize, wy: u64| {
            if cached_sy != sy {
                let start = (roi_y + sy) * row_stride;
                downsample_row_rgba_to_rgba(
                    &raw[start..start + row_stride],
                    roi_x,
                    x_spans,
                    dst_w,
                    &mut hrow,
                );
                cached_sy = sy;
            }
            for (acc, &val) in vacc.iter_mut().zip(&hrow) {
                *acc += u64::from(val) * wy;
            }
        };

        add_row(y_span.first, u64::from(y_span.first_w));
        for sy in y_span.mid_start..y_span.mid_end {
            add_row(sy, u64::from(dst_h));
        }
        if y_span.last_w > 0 {
            add_row(y_span.last, u64::from(y_span.last_w));
        }

        if use_recip {
            for (dst, &acc) in dst_row.iter_mut().zip(&vacc) {
                *dst = ((u128::from(acc + half) * recip) >> 64) as u8;
            }
        } else {
            for (dst, &acc) in dst_row.iter_mut().zip(&vacc) {
                *dst = ((acc + half) / total_w) as u8;
            }
        }
    }
}

/// Fused ROI crop and exact-area downscale for RGBA frames (`dst_w <= roi.w`,
/// `dst_h <= roi.h`), avoiding any intermediate cropped buffer.
pub(crate) fn downscale_rgba_roi(
    frame: &RgbaImage,
    (roi_x, roi_y, roi_w, roi_h): (u32, u32, u32, u32),
    dst_w: u32,
    dst_h: u32,
) -> RgbaImage {
    debug_assert!(dst_w > 0 && dst_h > 0 && dst_w <= roi_w && dst_h <= roi_h);
    let x_spans = area_spans(roi_w, dst_w);
    let y_spans = area_spans(roi_h, dst_h);
    let row_stride = frame.width() as usize * 4;
    let raw = frame.as_raw();
    let dst_comps = dst_w as usize * 4;
    let mut out = vec![0u8; dst_comps * dst_h as usize];

    let total_w = u64::from(roi_w) * u64::from(roi_h);
    let half = total_w / 2;
    let use_recip = total_w < (1u64 << 28);
    let recip = if use_recip {
        (1u128 << 64).div_ceil(u128::from(total_w))
    } else {
        0
    };

    let threads = strip_threads(total_w, dst_h);
    if threads == 1 {
        render_rgba_strip(
            raw,
            row_stride,
            roi_x as usize,
            roi_y as usize,
            &x_spans,
            &y_spans,
            dst_w,
            dst_h,
            total_w,
            half,
            use_recip,
            recip,
            &mut out,
        );
    } else {
        let rows_per_strip = (dst_h as usize).div_ceil(threads);
        let x_spans_ref = &x_spans;
        std::thread::scope(|s| {
            let mut pairs = y_spans
                .chunks(rows_per_strip)
                .zip(out.chunks_mut(rows_per_strip * dst_comps));
            let first = pairs.next();
            for (ys, chunk) in pairs {
                s.spawn(move || {
                    render_rgba_strip(
                        raw,
                        row_stride,
                        roi_x as usize,
                        roi_y as usize,
                        x_spans_ref,
                        ys,
                        dst_w,
                        dst_h,
                        total_w,
                        half,
                        use_recip,
                        recip,
                        chunk,
                    );
                });
            }
            if let Some((ys, chunk)) = first {
                render_rgba_strip(
                    raw,
                    row_stride,
                    roi_x as usize,
                    roi_y as usize,
                    x_spans_ref,
                    ys,
                    dst_w,
                    dst_h,
                    total_w,
                    half,
                    use_recip,
                    recip,
                    chunk,
                );
            }
        });
    }

    RgbaImage::from_raw(dst_w, dst_h, out).expect("exact RGBA output dimensions")
}

/// Strip alpha from an RGBA buffer without cloning the source `RgbaImage`.
pub(in crate::models) fn rgba_to_rgb(frame: &RgbaImage) -> Vec<u8> {
    let raw = frame.as_raw();
    let pixels = raw.len() / 4;
    let mut rgb = vec![0u8; pixels * 3];
    for (src, dst) in raw
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgb.as_chunks_mut::<3>().0)
    {
        *dst = [src[0], src[1], src[2]];
    }
    rgb
}

#[allow(clippy::too_many_arguments)]
fn render_rgb_strip(
    raw: &[u8],
    row_stride: usize,
    x_spans: &[Span],
    y_spans: &[Span],
    dst_w: u32,
    dst_h: u32,
    total_w: u64,
    half: u64,
    use_recip: bool,
    recip: u128,
    rgb: &mut [u8],
) {
    let dst_comps = dst_w as usize * 3;
    let mut hrow = vec![0u32; dst_comps];
    let mut vacc = vec![0u64; dst_comps];
    let mut cached_sy = usize::MAX;

    for (y_span, dst_row) in y_spans.iter().zip(rgb.chunks_exact_mut(dst_comps)) {
        vacc.fill(0);

        let mut add_row = |sy: usize, wy: u64| {
            if cached_sy != sy {
                let start = sy * row_stride;
                downsample_row_rgba_to_rgb(
                    &raw[start..start + row_stride],
                    x_spans,
                    dst_w,
                    &mut hrow,
                );
                cached_sy = sy;
            }
            for (acc, &val) in vacc.iter_mut().zip(&hrow) {
                *acc += u64::from(val) * wy;
            }
        };

        add_row(y_span.first, u64::from(y_span.first_w));
        for sy in y_span.mid_start..y_span.mid_end {
            add_row(sy, u64::from(dst_h));
        }
        if y_span.last_w > 0 {
            add_row(y_span.last, u64::from(y_span.last_w));
        }

        if use_recip {
            for (out, &acc) in dst_row.iter_mut().zip(&vacc) {
                *out = ((u128::from(acc + half) * recip) >> 64) as u8;
            }
        } else {
            for (out, &acc) in dst_row.iter_mut().zip(&vacc) {
                *out = ((acc + half) / total_w) as u8;
            }
        }
    }
}

/// Exact-area downscale directly from `&RgbaImage` into packed `Rgb8` bytes,
/// skipping alpha math and avoiding cloning the shared source frame.
fn downscale_rgba_to_rgb(frame: &RgbaImage, limit: u32) -> (Vec<u8>, u32, u32) {
    let (src_w, src_h) = frame.dimensions();
    let max_edge = src_w.max(src_h);
    if max_edge <= limit {
        return (rgba_to_rgb(frame), src_w, src_h);
    }

    let ratio = f64::from(limit) / f64::from(max_edge);
    let dst_w = ((f64::from(src_w) * ratio).round() as u32).clamp(1, src_w);
    let dst_h = ((f64::from(src_h) * ratio).round() as u32).clamp(1, src_h);

    let x_spans = area_spans(src_w, dst_w);
    let y_spans = area_spans(src_h, dst_h);
    let row_stride = src_w as usize * 4;
    let raw = frame.as_raw();
    let dst_comps = dst_w as usize * 3;
    let mut rgb = vec![0u8; dst_comps * dst_h as usize];

    let total_w = u64::from(src_w) * u64::from(src_h);
    let half = total_w / 2;
    let use_recip = total_w < (1u64 << 28);
    let recip = if use_recip {
        (1u128 << 64).div_ceil(u128::from(total_w))
    } else {
        0
    };

    let threads = strip_threads(total_w, dst_h);
    if threads == 1 {
        render_rgb_strip(
            raw, row_stride, &x_spans, &y_spans, dst_w, dst_h, total_w, half, use_recip, recip,
            &mut rgb,
        );
    } else {
        let rows_per_strip = (dst_h as usize).div_ceil(threads);
        let x_spans_ref = &x_spans;
        std::thread::scope(|s| {
            let mut pairs = y_spans
                .chunks(rows_per_strip)
                .zip(rgb.chunks_mut(rows_per_strip * dst_comps));
            let first = pairs.next();
            for (ys, chunk) in pairs {
                s.spawn(move || {
                    render_rgb_strip(
                        raw,
                        row_stride,
                        x_spans_ref,
                        ys,
                        dst_w,
                        dst_h,
                        total_w,
                        half,
                        use_recip,
                        recip,
                        chunk,
                    );
                });
            }
            if let Some((ys, chunk)) = first {
                render_rgb_strip(
                    raw,
                    row_stride,
                    x_spans_ref,
                    ys,
                    dst_w,
                    dst_h,
                    total_w,
                    half,
                    use_recip,
                    recip,
                    chunk,
                );
            }
        });
    }

    (rgb, dst_w, dst_h)
}

/// Encode off the async executor, preserving aspect ratio without upscaling.
pub async fn jpeg(frame: Arc<RgbaImage>, limit: u32) -> Result<String, ModelError> {
    tokio::task::spawn_blocking(move || {
        if frame.width() == 0 || frame.height() == 0 {
            return Err(ModelError::Protocol("Empty screen capture".into()));
        }
        let (rgb, width, height) = downscale_rgba_to_rgb(&frame, limit);
        let mut bytes = Vec::with_capacity(((width as usize * height as usize) / 6).max(4096));
        JpegEncoder::new_with_quality(&mut bytes, 85)
            .encode(&rgb, width, height, ExtendedColorType::Rgb8)
            .map_err(|_| ModelError::Protocol("Cannot encode screen capture".into()))?;
        Ok(STANDARD.encode(&bytes))
    })
    .await
    .map_err(|_| ModelError::Unavailable("Image encoder".into()))?
}

pub fn tool_result(result: ResultMsg) -> Value {
    match result {
        ResultMsg::Executed { receipt, timings } => json!({
            "status":"executed", "observation_id":receipt.observation_id,
            "queued_ms":timings.queued.as_millis(), "grounding_ms":timings.grounding.map(|t| t.as_millis()),
            "execution_ms":timings.execution.as_millis()
        }),
        ResultMsg::Verified(evidence) => json!({
            "status":"verified", "observation_id":evidence.observation_id,
            "verdict":evidence.verdict, "elapsed_ms":evidence.elapsed.as_millis()
        }),
        ResultMsg::Failed(reason) => json!({"status":"failed", "reason":reason}),
        ResultMsg::Nack {
            reason,
            current_generation,
            current_revision,
        } => json!({
            "status":"nack", "reason":reason, "current_generation":current_generation,
            "current_revision":current_revision
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn downscale_preserves_solid_colors_and_aspect_ratio() {
        let mut img = RgbaImage::from_pixel(1920, 1080, Rgba([42, 137, 211, 128]));
        let (rgb, w, h) = downscale_rgba_to_rgb(&img, 1024);
        assert_eq!((w, h), (1024, 576));
        assert_eq!(rgb.len(), 1024 * 576 * 3);
        assert!(
            rgb.as_chunks::<3>()
                .0
                .iter()
                .all(|px| *px == [42, 137, 211])
        );

        // Non-divisible aspect ratio and odd dimensions.
        img = RgbaImage::from_pixel(1337, 777, Rgba([255, 0, 127, 255]));
        let (rgb, w, h) = downscale_rgba_to_rgb(&img, 512);
        assert_eq!((w, h), (512, 298));
        assert!(rgb.as_chunks::<3>().0.iter().all(|px| *px == [255, 0, 127]));
    }

    #[test]
    fn downscale_maps_quadrants_accurately_and_skips_upscaling() {
        let img = RgbaImage::from_fn(200, 100, |x, y| {
            if x < 100 && y < 50 {
                Rgba([200, 0, 0, 255])
            } else if x >= 100 && y < 50 {
                Rgba([0, 200, 0, 255])
            } else if x < 100 {
                Rgba([0, 0, 200, 255])
            } else {
                Rgba([200, 200, 0, 255])
            }
        });
        let (rgb, w, h) = downscale_rgba_to_rgb(&img, 100);
        assert_eq!((w, h), (100, 50));
        let px = |x: usize, y: usize| &rgb[(y * w as usize + x) * 3..(y * w as usize + x) * 3 + 3];
        assert_eq!(px(10, 10), [200, 0, 0]);
        assert_eq!(px(80, 10), [0, 200, 0]);
        assert_eq!(px(10, 40), [0, 0, 200]);
        assert_eq!(px(80, 40), [200, 200, 0]);

        // No upscaling when already within limit.
        let (same, sw, sh) = downscale_rgba_to_rgb(&img, 1024);
        assert_eq!((sw, sh), (200, 100));
        assert_eq!(same.len(), 200 * 100 * 3);

        // Fused ROI crop + downscale preserves alpha and region colors.
        let cropped = downscale_rgba_roi(&img, (100, 50, 100, 50), 50, 25);
        assert_eq!(cropped.dimensions(), (50, 25));
        assert!(cropped.pixels().all(|p| p.0 == [200, 200, 0, 255]));
    }
}
