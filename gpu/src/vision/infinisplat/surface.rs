//! Where InfiniSplat puts its Gaussians: points on the surface the depth
//! map makes, as its authors' sampler picks them (deterministic, on the
//! CPU).
//!
//! The depth map's pixels are a mesh's vertices, each 2 × 2 of them two
//! triangles; a triangle across a step in depth (its farthest corner more
//! than 5 to 10 % farther than its nearest, the more the farther it is) is
//! dropped. Of the vertices some triangle still holds, about two thirds of
//! the points are taken: the best of each 2 × 2 first (a scaffold), then
//! the best of the rest, "best" being where the picture's edges are
//! strong and the surface near. The rest of the points fall inside the
//! triangles, more in larger and farther ones, spread by a fixed sequence
//! (stratified over the triangles' weights, golden-ratio steps inside
//! each).

/// The vertices' share of the points.
const VERTEX_SHARE: f64 = 0.65;
/// The weights of the picture's edges and of nearness in a vertex's
/// priority.
const EDGE_WEIGHT: f32 = 0.7;
const NEAR_WEIGHT: f32 = 0.3;
/// The quantile of the edges' strength that counts as full strength.
const EDGE_QUANTILE: f64 = 0.9;
/// A triangle's largest step in depth, near (up to 1) and far (100 on).
const STEP_NEAR: f32 = 1.05;
const STEP_FAR: f32 = 1.10;

/// What a point stands for: a vertex of the mesh, or a point inside one of
/// its triangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Vertex,
    Face,
}

/// The points picked: where each is (y, x in -1..1 over the picture, the
/// pixels' centres at ±(1 - 1/side)), what it stands for, and the area of
/// the surface it stands for (in the depth's units squared).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Points {
    pub yx: Vec<[f32; 2]>,
    pub kind: Vec<Kind>,
    pub area: Vec<f32>,
}

impl Points {
    pub fn len(&self) -> usize {
        self.yx.len()
    }

    pub fn is_empty(&self) -> bool {
        self.yx.is_empty()
    }

    fn push(&mut self, yx: [f32; 2], kind: Kind, area: f32) {
        self.yx.push(yx);
        self.kind.push(kind);
        self.area.push(area);
    }
}

/// A camera's focal lengths and principal point (pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

/// The depth map (`w × h`, rows top to bottom) as the sampler sees it.
struct Mesh<'a> {
    depth: &'a [f32],
    w: usize,
    h: usize,
    k: Intrinsics,
}

impl Mesh<'_> {
    fn valid(&self, i: usize) -> bool {
        let d = self.depth[i];
        d.is_finite() && d > 0.0
    }

    /// Vertex `i` in the camera's frame.
    fn vertex(&self, i: usize) -> [f32; 3] {
        let z = self.depth[i];
        let (row, col) = ((i / self.w) as f32, (i % self.w) as f32);
        [
            (col - self.k.cx) / self.k.fx * z,
            (row - self.k.cy) / self.k.fy * z,
            z,
        ]
    }

    /// Every triangle's corners, the first of each 2 × 2 (top left, below
    /// it, right of it) for every 2 × 2, then the second (bottom right,
    /// above it, left of it): those not across a step in depth.
    fn faces(&self) -> Vec<[u32; 3]> {
        let (w, h) = (self.w, self.h);
        let at = |r: usize, c: usize| (r * w + c) as u32;
        let first = (0..h - 1)
            .flat_map(|r| (0..w - 1).map(move |c| [at(r, c), at(r + 1, c), at(r, c + 1)]));
        let second = (0..h - 1)
            .flat_map(|r| (0..w - 1).map(move |c| [at(r + 1, c + 1), at(r, c + 1), at(r + 1, c)]));
        first.chain(second).filter(|f| self.smooth(f)).collect()
    }

    /// Whether the triangle `f` lies on one surface: its corners in front
    /// of the camera, the farthest within the step allowed at its depth.
    fn smooth(&self, f: &[u32; 3]) -> bool {
        let z = f.map(|i| self.depth[i as usize]);
        let (least, most) = (z[0].min(z[1]).min(z[2]), z[0].max(z[1]).max(z[2]));
        let mean = (z[0] + z[1] + z[2]) / 3.0;
        let far = (mean.max(1.0).log10() / 2.0).clamp(0.0, 1.0);
        let step = STEP_NEAR + (STEP_FAR - STEP_NEAR) * far;
        least > 0.0 && most / least.max(1e-9) < step
    }
}

/// The median of `values` as PyTorch takes it (the lower of the middle two).
fn median(mut values: Vec<f32>) -> f32 {
    let mid = (values.len() - 1) / 2;
    *values.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// The `q` quantile of `values`, interpolated linearly between the two
/// nearest (PyTorch's default).
fn quantile(mut values: Vec<f32>, q: f64) -> f32 {
    values.sort_unstable_by(f32::total_cmp);
    let at = q * (values.len() - 1) as f64;
    let (low, frac) = (at.floor() as usize, at - at.floor());
    let high = (low + 1).min(values.len() - 1);
    let (a, b) = (f64::from(values[low]), f64::from(values[high]));
    (a + (b - a) * frac) as f32
}

/// The strength of the picture's edges at each pixel: Sobel on its grey
/// (the edge repeated past the border), over its [`EDGE_QUANTILE`] among
/// the `kept` pixels, held to 0..1.
fn edges(picture: &[f32], (w, h): (usize, usize), kept: &[bool]) -> Vec<f32> {
    let grey: Vec<f32> = (picture.as_chunks::<3>().0.iter())
        .map(|p| p[0] * 0.299 + p[1] * 0.587 + p[2] * 0.114)
        .collect();
    let g = |r: isize, c: isize| {
        let r = r.clamp(0, h as isize - 1) as usize;
        let c = c.clamp(0, w as isize - 1) as usize;
        grey[r * w + c]
    };
    let mut strength = Vec::with_capacity(w * h);
    for r in 0..h as isize {
        for c in 0..w as isize {
            let gx = (g(r - 1, c - 1) - g(r - 1, c + 1) + 2.0 * g(r, c - 1) - 2.0 * g(r, c + 1)
                + g(r + 1, c - 1)
                - g(r + 1, c + 1))
                / 8.0;
            let gy = (g(r - 1, c - 1) + 2.0 * g(r - 1, c) + g(r - 1, c + 1)
                - g(r + 1, c - 1)
                - 2.0 * g(r + 1, c)
                - g(r + 1, c + 1))
                / 8.0;
            strength.push((gx * gx + gy * gy + 1e-12).sqrt());
        }
    }
    let among: Vec<f32> = (strength.iter().zip(kept))
        .filter(|(_, &k)| k)
        .map(|(&s, _)| s)
        .collect();
    if among.is_empty() {
        return vec![0.0; w * h];
    }
    let full = quantile(among, EDGE_QUANTILE).max(1e-6);
    strength
        .iter()
        .map(|s| (s / full).clamp(0.0, 1.0))
        .collect()
}

/// Each vertex's priority: its edges' strength and its nearness (the
/// kept vertices' median depth over its own, held to 0..4, over 4); a
/// vertex not kept never picked (-∞).
fn priorities(mesh: &Mesh, picture: &[f32], kept: &[bool]) -> Vec<f32> {
    let edge = edges(picture, (mesh.w, mesh.h), kept);
    let depths: Vec<f32> = (mesh.depth.iter().zip(kept))
        .filter(|(_, &k)| k)
        .map(|(&d, _)| d)
        .collect();
    let near = if depths.is_empty() {
        1e-6
    } else {
        median(depths).max(1e-6)
    };
    (0..mesh.depth.len())
        .map(|i| match kept[i] {
            true => {
                let nearness = (near / mesh.depth[i].max(1e-6)).clamp(0.0, 4.0) / 4.0;
                EDGE_WEIGHT * edge[i] + NEAR_WEIGHT * nearness
            }
            false => f32::NEG_INFINITY,
        })
        .collect()
}

/// `a` before `b`: the higher priority first, then the lower index.
fn better(priority: &[f32], a: u32, b: u32) -> std::cmp::Ordering {
    (priority[b as usize].total_cmp(&priority[a as usize])).then(a.cmp(&b))
}

/// The vertices picked: the best of each 2 × 2 cell (in the cells' order),
/// the best of those if they are more than `target`; then the best of the
/// rest up to `target`.
fn vertices(priority: &[f32], kept: &[bool], (w, h): (usize, usize), target: usize) -> Vec<u32> {
    let cells_w = w.div_ceil(2);
    let mut best: Vec<Option<u32>> = vec![None; cells_w * h.div_ceil(2)];
    for i in (0..w * h).filter(|&i| kept[i]) {
        let cell = (i / w / 2) * cells_w + (i % w) / 2;
        let i = i as u32;
        best[cell] = match best[cell] {
            Some(b) if better(priority, b, i).is_le() => Some(b),
            _ => Some(i),
        };
    }
    let mut scaffold: Vec<u32> = best.into_iter().flatten().collect();
    if scaffold.len() > target {
        scaffold.sort_by(|&a, &b| priority[b as usize].total_cmp(&priority[a as usize]));
        scaffold.truncate(target);
    }
    let mut taken = vec![false; w * h];
    for &i in &scaffold {
        taken[i as usize] = true;
    }
    let mut rest: Vec<u32> = (0..(w * h) as u32)
        .filter(|&i| kept[i as usize] && !taken[i as usize])
        .collect();
    let more = (target - scaffold.len()).min(rest.len());
    if more > 0 && more < rest.len() {
        rest.select_nth_unstable_by(more - 1, |&a, &b| better(priority, a, b));
    }
    rest.truncate(more);
    rest.sort_by(|&a, &b| better(priority, a, b));
    scaffold.extend(rest);
    scaffold
}

/// Where pixel (`row`, `col`), or a point between pixels, lies in -1..1.
fn yx(row: f32, col: f32, (w, h): (usize, usize)) -> [f32; 2] {
    [
        2.0 * ((row + 0.5) / h as f32) - 1.0,
        2.0 * ((col + 0.5) / w as f32) - 1.0,
    ]
}

/// `count` points inside `faces`, each triangle taken in proportion to its
/// area times its depth against the median (held to a quarter to four
/// times): stratified (the i-th point at (i + ½) / count of the weights),
/// spread inside its triangle by golden-ratio steps; each standing for its
/// triangle's area shared among its points.
fn inside(
    mesh: &Mesh,
    faces: &[[u32; 3]],
    count: usize,
    points: &mut Points,
) -> Result<(), String> {
    let depths: Vec<f32> = (0..mesh.depth.len())
        .filter(|&i| mesh.valid(i))
        .map(|i| mesh.depth[i])
        .collect();
    if depths.is_empty() {
        return Err("no depth to weigh the triangles by".into());
    }
    let reference = median(depths).max(1e-6);
    let (areas, weights): (Vec<f32>, Vec<f32>) = faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| mesh.vertex(i as usize));
            let (u, v) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            );
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area = (0.5
                * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt())
            .max(0.0);
            let scale = ((a[2] + b[2] + c[2]) / 3.0 / reference).clamp(0.25, 4.0);
            let weight = area * scale;
            (area, if weight.is_finite() { weight } else { 0.0 })
        })
        .unzip();
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    if !(total.is_finite() && total > 0.0) {
        return Err("the triangles weigh nothing".into());
    }
    // Each point's triangle: the first whose running share reaches the
    // point's place (the shares summed in f64, the last held to 1).
    let mut chosen = Vec::with_capacity(count);
    let (mut face, mut sum) = (0, f64::from(weights[0]) / total);
    for i in 0..count {
        let place = f64::from((i as f32 + 0.5) / count as f32);
        while face + 1 < faces.len() && sum < place {
            face += 1;
            sum += f64::from(weights[face]) / total;
        }
        chosen.push(face);
    }
    let mut shared = vec![0u32; faces.len()];
    for &f in &chosen {
        shared[f] += 1;
    }
    let phi = ((5.0f64.sqrt() - 1.0) / 2.0) as f32;
    let psi = (2.0f64.sqrt() - 1.0) as f32;
    let frac = |x: f32| x - x.trunc();
    let mut nth = 0u32;
    for (k, &f) in chosen.iter().enumerate() {
        // The point's place among its triangle's points (they come in a
        // run: the triangles' order is the shares').
        nth = if k > 0 && chosen[k - 1] == f {
            nth + 1
        } else {
            0
        };
        let step = nth as f32 + 1.0;
        let (mut u, mut v) = (frac(0.5 + step * phi), frac(0.5 + step * psi));
        if u + v > 1.0 {
            (u, v) = (1.0 - u, 1.0 - v);
        }
        let corner = faces[f].map(|i| ((i as usize / mesh.w) as f32, (i as usize % mesh.w) as f32));
        let w0 = 1.0 - u - v;
        let row = w0 * corner[0].0 + u * corner[1].0 + v * corner[2].0;
        let col = w0 * corner[0].1 + u * corner[1].1 + v * corner[2].1;
        points.push(
            yx(row, col, (mesh.w, mesh.h)),
            Kind::Face,
            areas[f] / shared[f] as f32,
        );
    }
    Ok(())
}

/// `count` points on the surface of `depth` (`w × h`, the camera `k`'s),
/// the picture (`w × h × 3` in 0..1) saying where its detail is: the
/// vertices first, then the points inside triangles; fewer only where
/// fewer vertices hold and no triangle is left.
pub fn sample(
    depth: &[f32],
    picture: &[f32],
    (w, h): (usize, usize),
    k: Intrinsics,
    count: usize,
) -> Result<Points, String> {
    if depth.len() != w * h || picture.len() != w * h * 3 || w < 2 || h < 2 {
        return Err(format!(
            "a depth map of {} and a picture of {} values for {w} × {h}",
            depth.len(),
            picture.len()
        ));
    }
    let mesh = Mesh { depth, w, h, k };
    let faces = mesh.faces();
    if faces.is_empty() {
        return Err("no surface in the depth map".into());
    }
    let mut kept = vec![false; w * h];
    for f in &faces {
        for &i in f {
            kept[i as usize] = mesh.valid(i as usize);
        }
    }
    let held = kept.iter().filter(|&&k| k).count();
    let priority = priorities(&mesh, picture, &kept);
    let scaffold = {
        let cells = (0..w * h)
            .filter(|&i| kept[i])
            .map(|i| (i / w / 2) * w.div_ceil(2) + (i % w) / 2);
        let mut seen = vec![false; w.div_ceil(2) * h.div_ceil(2)];
        cells
            .filter(|&c| !std::mem::replace(&mut seen[c], true))
            .count()
    };
    let share = (count as f64 * VERTEX_SHARE).round_ties_even() as usize;
    let target = scaffold.max(share).min(held).min(count);
    let mut points = Points::default();
    let focal = (k.fx * k.fy).max(1e-6);
    for i in vertices(&priority, &kept, (w, h), target) {
        let i = i as usize;
        let d = depth[i].max(1e-6);
        points.push(
            yx((i / w) as f32, (i % w) as f32, (w, h)),
            Kind::Vertex,
            d * d / focal,
        );
    }
    let left = count - points.len();
    if left > 0 {
        inside(&mesh, &faces, left, &mut points)?;
    }
    Ok(points)
}

/// `map` (`w × h` pixels of `c` channels) at each of `yx`, bilinear with
/// the pixels' centres at ±(1 - 1/side) and zeros past the edge (PyTorch's
/// `grid_sample`, corners not aligned).
pub fn sampled(map: &[f32], (w, h, c): (usize, usize, usize), yx: &[[f32; 2]]) -> Vec<f32> {
    let mut out = Vec::with_capacity(yx.len() * c);
    for &[y, x] in yx {
        let fx = ((x + 1.0) * w as f32 - 1.0) / 2.0;
        let fy = ((y + 1.0) * h as f32 - 1.0) / 2.0;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (ax, ay) = (fx - x0, fy - y0);
        let corners = [
            (0, 0, (1.0 - ax) * (1.0 - ay)),
            (1, 0, ax * (1.0 - ay)),
            (0, 1, (1.0 - ax) * ay),
            (1, 1, ax * ay),
        ];
        let start = out.len();
        out.resize(start + c, 0.0);
        for (dx, dy, weight) in corners {
            let (xx, yy) = (x0 as isize + dx, y0 as isize + dy);
            if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                continue;
            }
            let at = (yy as usize * w + xx as usize) * c;
            for (o, v) in out[start..].iter_mut().zip(&map[at..at + c]) {
                *o += weight * v;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, z: f32) -> (Vec<f32>, Vec<f32>) {
        let picture = (0..w * h * 3).map(|i| ((i / 3) % 7) as f32 / 7.0).collect();
        (vec![z; w * h], picture)
    }

    const K: Intrinsics = Intrinsics {
        fx: 20.0,
        fy: 20.0,
        cx: 7.5,
        cy: 5.5,
    };

    #[test]
    fn a_flat_wall_gets_every_point_asked_for_vertices_first() {
        let (depth, picture) = flat(16, 12, 3.0);
        let p = sample(&depth, &picture, (16, 12), K, 400).unwrap();
        assert_eq!(p.len(), 400);
        // 192 vertices hold, fewer than two thirds of 400: all of them.
        let vertices = p.kind.iter().filter(|&&k| k == Kind::Vertex).count();
        assert_eq!(vertices, 192);
        assert!(p.kind[..vertices].iter().all(|&k| k == Kind::Vertex));
        assert!(p.yx.iter().flatten().all(|v| v.abs() < 1.0));
        // A vertex stands for its pixel's area at its depth.
        assert!((p.area[0] - 9.0 / 400.0).abs() < 1e-6);
    }

    #[test]
    fn a_step_in_depth_cuts_the_triangles_across_it() {
        let (mut depth, _) = flat(8, 8, 2.0);
        for r in 0..8 {
            for c in 4..8 {
                depth[r * 8 + c] = 4.0;
            }
        }
        let mesh = Mesh {
            depth: &depth,
            w: 8,
            h: 8,
            k: K,
        };
        // 2 × 7 × 7 triangles, the 14 across the step dropped.
        assert_eq!(mesh.faces().len(), 98 - 14);
    }

    #[test]
    fn sampling_a_map_at_its_pixels_gives_them_back() {
        let map: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let at = [
            yx(0.0, 0.0, (3, 2)),
            yx(1.0, 2.0, (3, 2)),
            yx(0.5, 0.5, (3, 2)),
        ];
        let got = sampled(&map, (3, 2, 1), &at);
        for (got, want) in got.iter().zip([0.0, 5.0, 2.0]) {
            assert!((got - want).abs() < 1e-5, "{got} {want}");
        }
    }

    #[test]
    fn the_median_and_quantile_are_pytorchs() {
        assert_eq!(median(vec![4.0, 1.0, 3.0, 2.0]), 2.0);
        assert!((quantile(vec![0.0, 10.0], 0.9) - 9.0).abs() < 1e-6);
    }
}
