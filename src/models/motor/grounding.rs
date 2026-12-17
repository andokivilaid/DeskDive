use image::imageops;
use serde::Deserialize;
use serde_json::Value;

use super::{ModelError, NormPoint, Observation, Rect, center, valid_point, vision};

const MAX_EDGE: u32 = 1280;
type Location = (NormPoint, Option<Rect>);

#[derive(Clone, Copy)]
enum Space {
    Normalized,
    Pixel,
    Norm1000,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScopedQuery {
    query: String,
    roi: Rect,
}

pub(super) async fn locate(
    client: &vision::Http,
    obs: &Observation,
    query: &str,
) -> Result<Option<Location>, ModelError> {
    let scoped = query
        .trim_start()
        .starts_with('{')
        .then(|| serde_json::from_str::<ScopedQuery>(query))
        .transpose()
        .map_err(|_| ModelError::Config("Invalid scoped query".into()))?;
    let (query, roi) = scoped
        .as_ref()
        .map_or((query, obs.bounds), |q| (q.query.as_str(), q.roi));
    let (x, y, w, h) = vision::frame_roi(obs, roi)
        .ok_or_else(|| ModelError::Config("Invalid grounding region".into()))?;
    if query.trim().is_empty() {
        return Err(ModelError::Config("Empty grounding query".into()));
    }
    let frame = obs.frame.clone();
    let (url, size) = tokio::task::spawn_blocking(move || {
        let edge = w.max(h);
        let transformed;
        let image = if edge > MAX_EDGE {
            let scale = |n| (f64::from(n) * f64::from(MAX_EDGE) / f64::from(edge)).round() as u32;
            transformed = crate::models::brain::media::downscale_rgba_roi(
                &frame,
                (x, y, w, h),
                scale(w).clamp(1, w),
                scale(h).clamp(1, h),
            );
            &transformed
        } else if (w, h) == frame.dimensions() {
            &*frame
        } else {
            transformed = imageops::crop_imm(&*frame, x, y, w, h).to_image();
            &transformed
        };
        vision::png_url(image).map(|url| (url, image.dimensions()))
    })
    .await
    .map_err(|_| ModelError::Unavailable("Image encoder stopped".into()))??;
    let prompt = format!(
        "Localize the UI element {query:?}.\n\
         Only when no matching element is visible, set found to false and omit coordinates.\n\
         Return only JSON. For a visible match, choose a point inside the control and return \
         {{\"x\":<int 0-1000>,\"y\":<int 0-1000>,\"space\":\"norm1000\"}}.\n\
         Coordinates are relative to this image, from top left to bottom right."
    );
    let result = client.structured(prompt, vec![url]).await?;
    let Some((mut point, bounds)) = parse(&result, size, roi)? else {
        return Ok(None);
    };
    if roi != obs.bounds {
        point.x = (f64::from(roi.x - obs.bounds.x) + point.x * f64::from(roi.width - 1))
            / f64::from((obs.bounds.width - 1).max(1));
        point.y = (f64::from(roi.y - obs.bounds.y) + point.y * f64::from(roi.height - 1))
            / f64::from((obs.bounds.height - 1).max(1));
    }
    Ok(Some((point, bounds)))
}

fn invalid() -> ModelError {
    ModelError::Protocol("Invalid grounding coordinates".into())
}

fn parse(reply: &Value, size: (u32, u32), screen: Rect) -> Result<Option<Location>, ModelError> {
    if reply.get("found") == Some(&Value::Bool(false)) {
        return Ok(None);
    }
    let point = reply
        .get("point")
        .or_else(|| (reply.is_array() || reply.get("x").is_some()).then_some(reply))
        .filter(|v| !v.is_null())
        .map(|p| {
            if p.is_object() {
                Ok([
                    p["x"].as_f64().ok_or_else(invalid)?,
                    p["y"].as_f64().ok_or_else(invalid)?,
                ])
            } else {
                serde_json::from_value::<[f64; 2]>(p.clone()).map_err(|_| invalid())
            }
        })
        .transpose()?;
    let raw_bounds = reply
        .get("bounds")
        .or_else(|| reply.get("bbox"))
        .filter(|v| !v.is_null());
    let bounds = raw_bounds
        .map(|v| {
            if v.is_object() {
                Ok([
                    v["x"].as_f64().ok_or_else(invalid)?,
                    v["y"].as_f64().ok_or_else(invalid)?,
                    v["width"].as_f64().ok_or_else(invalid)?,
                    v["height"].as_f64().ok_or_else(invalid)?,
                ])
            } else {
                serde_json::from_value::<[f64; 4]>(v.clone()).map_err(|_| invalid())
            }
        })
        .transpose()?;
    let space = match reply.get("space").or_else(|| reply.get("coordinate_space")) {
        Some(Value::String(s)) => match s.as_str() {
            "pixel" | "pixels" => Space::Pixel,
            "normalized" => Space::Normalized,
            "norm1000" | "thousand" | "0-1000" => Space::Norm1000,
            _ => return Err(invalid()),
        },
        None => match reply.get("normalized") {
            Some(Value::Bool(true)) => Space::Normalized,
            Some(Value::Bool(false)) => Space::Pixel,
            None if point
                .iter()
                .flatten()
                .chain(bounds.iter().flatten())
                .any(|&n| n > 1.) =>
            {
                Space::Pixel
            }
            None => Space::Normalized,
            _ => return Err(invalid()),
        },
        _ => return Err(invalid()),
    };
    let normalize = |x: f64, y: f64| {
        let point = match space {
            Space::Pixel => {
                if x > f64::from(size.0 - 1) || y > f64::from(size.1 - 1) {
                    return Err(invalid());
                }
                NormPoint {
                    x: x / f64::from((size.0 - 1).max(1)),
                    y: y / f64::from((size.1 - 1).max(1)),
                }
            }
            Space::Norm1000 => {
                if ![x, y]
                    .into_iter()
                    .all(|n| n.is_finite() && (0.0..=1000.0).contains(&n))
                {
                    return Err(invalid());
                }
                NormPoint {
                    x: x / 1000.,
                    y: y / 1000.,
                }
            }
            Space::Normalized => NormPoint { x, y },
        };
        valid_point(point).then_some(point).ok_or_else(invalid)
    };
    let rect = bounds
        .map(|[x0, y0, mut x1, mut y1]| {
            if raw_bounds.is_some_and(Value::is_object) {
                // A pixel Rect uses a count, while corner coordinates are inclusive.
                let adjustment = if matches!(space, Space::Pixel) {
                    1.
                } else {
                    0.
                };
                if x1 <= 0. || y1 <= 0. {
                    return Err(invalid());
                }
                x1 += x0 - adjustment;
                y1 += y0 - adjustment;
            }
            if x0 > x1 || y0 > y1 {
                return Err(invalid());
            }
            let a = normalize(x0, y0)?;
            let b = normalize(x1, y1)?;
            let axis = |start: f64, end: f64, origin: i32, length: u32| {
                let scale = f64::from(length - 1);
                let start = (start * scale).round() as u32;
                let end = (end * scale).round() as u32;
                Ok((
                    origin.checked_add_unsigned(start).ok_or_else(invalid)?,
                    end - start + 1,
                ))
            };
            let (x, width) = axis(a.x, b.x, screen.x, screen.width)?;
            let (y, height) = axis(a.y, b.y, screen.y, screen.height)?;
            Ok(Rect {
                x,
                y,
                width,
                height,
            })
        })
        .transpose()?;
    let point = match point {
        Some([x, y]) => normalize(x, y)?,
        None => center(rect.ok_or_else(invalid)?, screen)?,
    };
    Ok(Some((point, rect)))
}
