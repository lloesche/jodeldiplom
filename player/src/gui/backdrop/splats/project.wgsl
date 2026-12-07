// Each Gaussian projected (after `splats.wgsl`'s types and the view).

@group(0) @binding(1) var<storage, read> gauss: array<Gauss>;
@group(0) @binding(2) var<storage, read_write> proj: array<Proj>;
@group(0) @binding(3) var<storage, read_write> pairs: array<Pair>;

// What every Gaussian is widened by, pixels squared.
const LOW_PASS: f32 = 0.3;
// The nearest a Gaussian is drawn.
const NEAREST: f32 = 0.01;
// How far past the frame the Jacobian is worked out, a share of it.
const GUARD: f32 = 0.3;
// The key of one not drawn: after every depth.
const LAST: u32 = 0xffffffu;
// A depth's key: its float's bits, the lowest eight dropped.
const KEY_SHIFT: u32 = 8u;

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= view.size.z {
        return;
    }
    let g = gauss[i];
    let m = vec3<f32>(g.mx, g.my, g.mz);
    let p = vec3<f32>(
        dot(view.r0.xyz, m) + view.r0.w,
        dot(view.r1.xyz, m) + view.r1.w,
        dot(view.r2.xyz, m) + view.r2.w,
    );
    var out = Proj(0.0, 0.0, 0.0, 0.0, 0.0, 0u, 0u, 0u);
    var key = LAST;
    if p.z > NEAREST && g.opacity >= FAINTEST {
        let w = f32(view.size.x);
        let h = f32(view.size.y);
        let fx = view.k.x;
        let fy = view.k.y;
        let cx = view.k.z;
        let cy = view.k.w;
        let z = p.z;
        let tx = clamp(p.x / z, -(cx + GUARD * w) / fx, (w - cx + GUARD * w) / fx) * z;
        let ty = clamp(p.y / z, -(cy + GUARD * h) / fy, (h - cy + GUARD * h) / fy) * z;
        let j0 = vec3<f32>(fx / z, 0.0, -fx * tx / (z * z));
        let j1 = vec3<f32>(0.0, fy / z, -fy * ty / (z * z));
        // The Jacobian times the turn: the scene to the picture.
        let t0 = j0.x * view.r0.xyz + j0.y * view.r1.xyz + j0.z * view.r2.xyz;
        let t1 = j1.x * view.r0.xyz + j1.y * view.r1.xyz + j1.z * view.r2.xyz;
        let s = mat3x3<f32>(
            vec3<f32>(g.c0, g.c1, g.c2),
            vec3<f32>(g.c1, g.c3, g.c4),
            vec3<f32>(g.c2, g.c4, g.c5),
        );
        let s0 = s * t0;
        let s1 = s * t1;
        let a = dot(t0, s0) + LOW_PASS;
        let b = dot(t0, s1);
        let c = dot(t1, s1) + LOW_PASS;
        let det = a * c - b * b;
        if det > 1e-12 {
            let u = fx * p.x / z + cx;
            let v = fy * p.y / z + cy;
            // How far out (squared, in its own spread) its alpha stays
            // 1/255 or more; its box that far.
            let reach = 2.0 * log(255.0 * g.opacity);
            let most = 2.0 * max(w, h);
            let ex = min(ceil(sqrt(reach * a)), most);
            let ey = min(ceil(sqrt(reach * c)), most);
            if ex >= 1.0 && ey >= 1.0 && u + ex > 0.0 && u - ex < w && v + ey > 0.0 && v - ey < h {
                let blue = unpack2x16float(g.b).x;
                out = Proj(
                    u,
                    v,
                    c / det,
                    -b / det,
                    a / det,
                    u32(ex) | (u32(ey) << 16u),
                    g.rg,
                    pack2x16float(vec2<f32>(blue, g.opacity)),
                );
                key = bitcast<u32>(z) >> KEY_SHIFT;
            }
        }
    }
    proj[i] = out;
    pairs[i] = Pair(key, i);
}

