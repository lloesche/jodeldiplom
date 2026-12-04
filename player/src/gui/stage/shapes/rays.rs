//! The burst of soft rays turning out from behind the result diploma once
//! a medal is stamped down, on the GPU in the stage's shader: light, a
//! cosine's petals round its middle falling off outwards. The processor
//! gives the GPU where it is, its reach, how many rays and how far they
//! have turned, nothing more.
//!
//! This function is the shader's reference ([`wgsl`]), held to it on the
//! GPU (`crate::gui::shader_check`).

/// A burst of rays at `(x, y)` from its middle, `radius` its reach, `n`
/// of them, turned by `turn` (radians of each ray's cycle): its light, 0
/// to 1, falling off outwards.
pub fn rays_at(x: f32, y: f32, radius: f32, n: f32, turn: f32) -> f32 {
    let r = (x * x + y * y).sqrt();
    let a = if r < 0.5 { 0.0 } else { y.atan2(x) };
    let s = 0.5 + 0.5 * (n * a + turn).cos();
    let fall = (-r / radius.max(1.0) * 2.5).exp();
    (0.15 + 0.85 * s * s * s) * fall
}

/// The function above in WGSL, and the rays drawn with it: for the
/// stage's shader (which gives them `out_rgb`).
pub fn wgsl() -> &'static str {
    SHADER
}

const SHADER: &str = r"
fn rays_at(x: f32, y: f32, radius: f32, n: f32, turn: f32) -> f32 {
    let r = sqrt(x * x + y * y);
    var a = 0.0;
    if r >= 0.5 {
        a = atan2(y, x);
    }
    let s = 0.5 + 0.5 * cos(n * a + turn);
    let fall = exp(-r / max(radius, 1.0) * 2.5);
    return (0.15 + 0.85 * s * s * s) * fall;
}

// Rays round `shape.xy`, `shape.z` their reach, `shape.w` of them, turned
// `params.y`, in `color`: light.
fn rays_shape(o: Out, p: vec2<f32>) -> vec4<f32> {
    let q = p - o.shape.xy;
    let light = rays_at(q.x, q.y, o.shape.z, o.shape.w, o.params.y);
    return vec4<f32>(out_rgb(o.color.rgb) * light * o.color.a, 0.0);
}
";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rays_turn_and_fall_off() {
        let a = rays_at(100.0, 0.0, 300.0, 12.0, 0.0);
        let b = rays_at(100.0, 0.0, 300.0, 12.0, std::f32::consts::PI);
        assert!(a > 0.4 && b < a * 0.3, "{a} {b}");
        assert!(rays_at(600.0, 0.0, 300.0, 12.0, 0.0) < a * 0.3);
        assert!(rays_at(0.0, 0.0, 300.0, 12.0, 0.0).is_finite());
    }
}
