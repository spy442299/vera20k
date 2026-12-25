//! Glyphs with smooth outlines, for text drawn larger than native while VERA's
//! HD art draws the interface.
//!
//! GAME.FNT's letters are pixels, 16 rows of them. [`outline`] follows the
//! edge of a letter's pixels and draws what they stand for: a staircase
//! becomes the slope it steps along, a corner cut by one pixel a curve, and a
//! corner whose sides are both two pixels or longer stays a corner. Letters
//! keep their size, weight and place, so a line of text does. The bundled
//! fonts' letters (Thai, Arabic) have outlines of their own. [`filled`] then
//! covers each window pixel by how much of it lies inside.

use std::collections::{BTreeMap, HashSet};

use super::RasterGlyph;
use super::pixels::inside;

/// A side of a staircase or of a rounded corner: at most this much of it goes
/// into the slope or the curve, in native pixels.
const REACH: f32 = 1.5;
/// How far a curve bends from the straight line across its corner towards the
/// corner.
const BEND: f32 = 0.5;
/// Straight segments a curve is drawn with.
const CURVE_STEPS: u8 = 5;
/// Both sides of a corner this long, in native pixels: a corner of the letter.
const CORNER: i32 = 2;
/// Lines through each pixel row that [`filled`] measures the letter on.
const LINES: usize = 8;

/// The smooth outline of the `lit` pixels, `(column, row)` with rows down, as
/// segments `[x0, y0, x1, y1]` with y up from row 0's top edge.
pub(super) fn outline(lit: &HashSet<(i32, i32)>) -> Vec<[f32; 4]> {
    let mut segments = Vec::new();
    for corners in contours(lit) {
        let points = rounded(&corners);
        for (at, &[x0, y0]) in points.iter().enumerate() {
            let [x1, y1] = points[(at + 1) % points.len()];
            segments.push([x0, -y0, x1, -y1]);
        }
    }
    segments
}

/// The edges of `lit` as closed paths over pixel corners, only the corners
/// they turn at, each with the pixels on the right of its way. Pixels that
/// meet at a corner are one stroke.
fn contours(lit: &HashSet<(i32, i32)>) -> Vec<Vec<[i32; 2]>> {
    // Each edge between a lit pixel and one that is not, from its start.
    let mut edges: BTreeMap<[i32; 2], Vec<[i32; 2]>> = BTreeMap::new();
    for &(x, y) in lit {
        let dark = |dx: i32, dy: i32| !lit.contains(&(x + dx, y + dy));
        for (open, from, to) in [
            (dark(0, -1), [x, y], [x + 1, y]),
            (dark(1, 0), [x + 1, y], [x + 1, y + 1]),
            (dark(0, 1), [x + 1, y + 1], [x, y + 1]),
            (dark(-1, 0), [x, y + 1], [x, y]),
        ] {
            if open {
                edges.entry(from).or_default().push(to);
            }
        }
    }
    let mut contours = Vec::new();
    while let Some(start) = edges.keys().next().copied() {
        let (mut path, mut at, mut way) = (Vec::new(), start, [0, 0]);
        while let Some(ends) = edges.get_mut(&at) {
            // Where two pixels meet at a corner, on round both: the left turn.
            let left = [at[0] + way[1], at[1] - way[0]];
            let next = ends.iter().position(|end| *end == left).unwrap_or(0);
            let end = ends.swap_remove(next);
            if ends.is_empty() {
                edges.remove(&at);
            }
            let on = [end[0] - at[0], end[1] - at[1]];
            if on != way {
                path.push(at);
            }
            (at, way) = (end, on);
        }
        // The start turned nothing if the path comes back the way it left.
        if let [first, second, ..] = path[..]
            && way == [second[0] - first[0], second[1] - first[1]].map(i32::signum)
        {
            path.remove(0);
        }
        contours.push(path);
    }
    contours
}

/// The points of the smooth outline through a contour's `corners`.
fn rounded(corners: &[[i32; 2]]) -> Vec<[f32; 2]> {
    let count = corners.len();
    let side = |at: usize| -> [i32; 2] {
        let (from, to) = (corners[at % count], corners[(at + 1) % count]);
        [to[0] - from[0], to[1] - from[1]]
    };
    let length = |side: [i32; 2]| side[0].abs() + side[1].abs();
    // Which way the contour turns at a corner.
    let turn = |at: usize| {
        let (before, after) = (side(at + count - 1), side(at));
        (before[0] * after[1] - before[1] * after[0]).signum()
    };
    let mut points = Vec::with_capacity(count * 2);
    for (at, corner) in corners.iter().enumerate() {
        let corner = corner.map(|v| v as f32);
        let (before, after) = (side(at + count - 1), side(at));
        if length(before).min(length(after)) >= CORNER {
            points.push(corner);
            continue;
        }
        let along = |side: [i32; 2], way: f32| -> [f32; 2] {
            let whole = length(side) as f32;
            let part = way * (whole / 2.0).min(REACH) / whole;
            std::array::from_fn(|axis| corner[axis] + side[axis] as f32 * part)
        };
        let (from, to) = (along(before, -1.0), along(after, 1.0));
        let here = turn(at);
        // Steps turn one way and back: a slope runs through their middles.
        if turn(at + count - 1) != here && turn(at + 1) != here {
            points.extend([from, to]);
            continue;
        }
        let bend: [f32; 2] = std::array::from_fn(|axis| {
            (from[axis] + to[axis]) / 2.0 * (1.0 - BEND) + corner[axis] * BEND
        });
        points.extend((0..=CURVE_STEPS).map(|step| {
            let t = f32::from(step) / f32::from(CURVE_STEPS);
            let u = 1.0 - t;
            std::array::from_fn(|axis| {
                u * u * from[axis] + 2.0 * u * t * bend[axis] + t * t * to[axis]
            })
        }));
    }
    points
}

/// `segments` in native pixels, y up, their pen `phase` right of and below a
/// pixel's corner, as window pixels, y down: `scale` to a native one, the
/// corner `subpixel` right of the anchor the glyph hangs from.
pub(super) fn scaled(
    segments: Vec<[f32; 4]>,
    phase: [f32; 2],
    scale: f32,
    subpixel: f32,
) -> Vec<[f32; 4]> {
    let x = |x: f32| (x + phase[0]) * scale + subpixel;
    let y = |y: f32| (phase[1] - y) * scale;
    segments
        .into_iter()
        .map(|[x0, y0, x1, y1]| [x(x0), y(y0), x(x1), y(y1)])
        .collect()
}

/// How much of each window pixel lies inside `segments` (window pixels, y
/// down). None without any.
pub(super) fn filled(segments: &[[f32; 4]]) -> Option<RasterGlyph> {
    let bounds = |axis: usize| {
        let ends = segments.iter().flat_map(|s| [s[axis], s[axis + 2]]);
        ends.fold((f32::MAX, f32::MIN), |(low, high), v| {
            (low.min(v), high.max(v))
        })
    };
    let ((left, right), (top, bottom)) = (bounds(0), bounds(1));
    if left >= right || top >= bottom {
        return None;
    }
    let (left, top) = (left.floor(), top.floor());
    let (width, height) = (
        (right.ceil() - left) as usize,
        (bottom.ceil() - top) as usize,
    );
    let mut cover = vec![0.0f32; width * height];
    for (row, pixels) in cover.chunks_exact_mut(width).enumerate() {
        for line in 0..LINES {
            let y = top + row as f32 + (line as f32 + 0.5) / LINES as f32;
            for [start, end] in inside(segments, y, true) {
                let (start, end) = (start - left, end - left);
                for x in start.floor() as usize..(end.ceil() as usize).min(width) {
                    let part = end.min(x as f32 + 1.0) - start.max(x as f32);
                    pixels[x] += part / LINES as f32;
                }
            }
        }
    }
    Some(RasterGlyph {
        size: [width as u32, height as u32],
        offset: [left as i32, top as i32],
        alpha: cover
            .iter()
            .map(|a| (a.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
    })
}

#[cfg(all(test, tests_render_s_z))]
mod tests {
    use super::*;

    fn lit(rows: &[&str]) -> HashSet<(i32, i32)> {
        rows.iter()
            .enumerate()
            .flat_map(|(y, row)| {
                row.bytes()
                    .enumerate()
                    .filter(|(_, pixel)| *pixel == b'#')
                    .map(move |(x, _)| (x as i32, y as i32))
            })
            .collect()
    }

    fn drawn(rows: &[&str], scale: f32) -> RasterGlyph {
        filled(&scaled(outline(&lit(rows)), [0.0; 2], scale, 0.0)).expect("pixels")
    }

    /// A box with sides of two pixels and more keeps its corners: at a whole
    /// scale it is the blocks it was, hole included.
    #[test]
    fn a_letter_of_straight_strokes_keeps_its_corners() {
        let rows = ["######", "######", "##..##", "##..##", "######", "######"];
        let glyph = drawn(&rows, 3.0);
        assert_eq!((glyph.size, glyph.offset), ([18, 18], [0, 0]));
        for (at, &alpha) in glyph.alpha.iter().enumerate() {
            let (x, y) = (at % 18 / 3, at / 18 / 3);
            let on = rows[y].as_bytes()[x] == b'#';
            assert_eq!(alpha, if on { 255 } else { 0 }, "{x}, {y}");
        }
    }

    /// Steps of a pixel become a slope: across its middle the edge runs
    /// evenly, a window pixel a line, with no step left.
    #[test]
    fn a_staircase_becomes_a_slope() {
        let rows: Vec<String> = (0..12)
            .map(|y| format!("{}{}", "#".repeat(y + 1), ".".repeat(12 - y)))
            .collect();
        let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
        let glyph = drawn(&rows, 4.0);
        let width = glyph.size[0] as usize;
        let edges: Vec<f32> = (16..32)
            .map(|y| {
                let row = &glyph.alpha[y * width..(y + 1) * width];
                row.iter().map(|&a| f32::from(a) / 255.0).sum()
            })
            .collect();
        for pair in edges.windows(2) {
            assert!((pair[1] - pair[0] - 1.0).abs() < 0.05, "{edges:?}");
        }
    }

    /// A diagonal of single pixels, which only touch at corners, stays one
    /// unbroken stroke of the area it had.
    #[test]
    fn a_diagonal_of_single_pixels_stays_whole() {
        let rows = ["#....", ".#...", "..#..", "...#.", "....#"];
        assert_eq!(contours(&lit(&rows)).len(), 1);
        let glyph = drawn(&rows, 6.0);
        let width = glyph.size[0] as usize;
        for y in 3..27 {
            let row = &glyph.alpha[y * width..(y + 1) * width];
            assert!(row.iter().any(|&a| a > 200), "row {y}");
        }
        let area: f32 = glyph.alpha.iter().map(|&a| f32::from(a) / 255.0).sum();
        assert!((area / 36.0 - 5.0).abs() < 0.8, "{}", area / 36.0);
    }
}
