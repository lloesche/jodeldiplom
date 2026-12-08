// Attention's softmax (its two matrix multiplies, the scores q · kᵀ · scale
// and the scores times the values, are the shared multiply's: `tail.wgsl`).
// Each row's softmax in place (its exponentials held, `exp_held`: a
// score far below the row's largest is 0 on Metal too), a workgroup a row:
// rows of n scores from f2. f0 rows, f1 n, f2 off.
@compute @workgroup_size(64)
fn softmax(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let r = wid.x + wid.y * groups.x;
    let t = lid.x;
    let live = r < p.f0;
    let rr = min(r, p.f0 - 1u);
    let n = p.f1;
    let base = p.f2 + rr * n;
    var best = -3.0e38;
    for (var j = t; j < n; j += 64u) {
        best = max(best, dst[base + j]);
    }
    let most = max64(t, best);
    var sum = 0.0;
    for (var j = t; j < n; j += 64u) {
        sum += exp_held(dst[base + j] - most);
    }
    let total = sum64(t, sum);
    if (!live) {
        return;
    }
    let inv = 1.0 / total;
    for (var j = t; j < n; j += 64u) {
        dst[base + j] = exp_held(dst[base + j] - most) * inv;
    }
}
