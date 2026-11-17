
struct Params {
    atomCount : u32,
    qCount : u32,
    L : u32,
    positiveCount : u32,
};

@group(0) @binding(0)
var<storage, read> positions : array<f32>;

@group(0) @binding(1)
var<storage, read> qValues : array<f32>;

@group(0) @binding(2)
var<storage, read_write> besselOutput : array<f32>;

@group(0) @binding(3)
var<uniform> params : Params;


// Small-x power series for spherical Bessel j_l(x).
fn spherical_bessel_series(l: u32, x: f32) -> f32 {
    if (abs(x) < 1.0e-12) {
        if (l == 0u) {
            return 1.0;
        }
        return 0.0;
    }

    var prefactor = 1.0;

    for (var k = 1u; k <= l; k++) {
        prefactor *= x / f32(2u * k + 1u);
    }

    var sum = 1.0;
    var term = 1.0;
    let x2 = x * x;

    for (var k = 1u; k <= 32u; k++) {
        term *= -x2 /
            (2.0 * f32(k) * f32(2u * l + 2u * k + 1u));

        sum += term;

        if (abs(term) < abs(sum) * 1.0e-7) {
            break;
        }
    }

    return prefactor * sum;
}


// Stable downward recurrence for all orders 0..L.
//
// The recurrence is rescaled if intermediate values become
// large. The final normalisation uses j_0(x) = sin(x)/x.
fn spherical_bessel_all(
    x: f32,
    maxL: u32,
    result: ptr<function, array<f32, 65>>
) {
    if (abs(x) < 1.0e-12) {
        for (var l = 0u; l <= maxL; l++) {
            (*result)[l] = 0.0;
        }

        (*result)[0] = 1.0;
        return;
    }

    if (abs(x) < 1.0) {
        for (var l = 0u; l <= maxL; l++) {
            (*result)[l] = spherical_bessel_series(l, x);
        }

        return;
    }

    for (var l = 0u; l <= maxL; l++) {
        (*result)[l] = 0.0;
    }

    let nmax = maxL + 40u;

    var jp1 = 0.0;
    var jn = 1.0;

    for (var n = nmax; n > 0u; n--) {
        var jm1 =
            (f32(2u * n + 1u) / x) * jn - jp1;

        // Keep the downward recurrence within f32 range.
        if (abs(jm1) > 1.0e10) {
            jp1 *= 1.0e-10;
            jn *= 1.0e-10;
            jm1 *= 1.0e-10;

            for (var k = 0u; k <= maxL; k++) {
                (*result)[k] *= 1.0e-10;
            }
        }

        let order = n - 1u;

        if (order <= maxL) {
            (*result)[order] = jm1;
        }

        jp1 = jn;
        jn = jm1;
    }

    let j0 = sin(x) / x;
    let normalisation = j0 / (*result)[0];

    for (var l = 0u; l <= maxL; l++) {
        (*result)[l] *= normalisation;
    }
}


@compute @workgroup_size(64)
fn main(
    @builtin(global_invocation_id) gid : vec3<u32>
) {
    let atomIndex = gid.x;
    let qIndex = gid.y;

    if (atomIndex >= params.atomCount ||
        qIndex >= params.qCount) {
        return;
    }

    let px = positions[atomIndex * 3u + 0u];
    let py = positions[atomIndex * 3u + 1u];
    let pz = positions[atomIndex * 3u + 2u];

    let r = sqrt(px * px + py * py + pz * pz);
    let x = qValues[qIndex] * r;

    var bessel : array<f32, 65>;

    spherical_bessel_all(
        x,
        params.L,
        &bessel
    );

    let nOrders = params.L + 1u;

    for (var l = 0u; l <= params.L; l++) {
        let outputIndex =
            (qIndex * nOrders + l) * params.atomCount
            + atomIndex;

        besselOutput[outputIndex] = bessel[l];
    }
}
