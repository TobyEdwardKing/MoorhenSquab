
struct Params {
    atomCount : u32,
    qCount : u32,
    L : u32,
    positiveCount : u32,
    qOffset : u32,
    amplitudeQOffset : u32,
};

const WORKGROUP_SIZE : u32 = 256u;
const M_TILE_SIZE : u32 = 8u;
const MAX_ORDERS : u32 = 65u;

@group(0) @binding(0)
var<storage, read> harmonics : array<f32>;

@group(0) @binding(1)
var<storage, read> besselValues : array<f32>;

@group(0) @binding(2)
var<storage, read> amplitudes : array<f32>;

@group(0) @binding(3)
var<storage, read_write> coefficientOutput : array<f32>;

@group(0) @binding(4)
var<uniform> params : Params;

// Shared memory is unchanged from the original shader: 16 KB.
var<workgroup> partialReal : array<array<f32, 256>, 8>;
var<workgroup> partialImag : array<array<f32, 256>, 8>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) workgroupId : vec3<u32>,
    @builtin(local_invocation_id) localId : vec3<u32>
) {
    let qIndex = workgroupId.y;
    let l = workgroupId.z;
    let threadIndex = localId.x;

    if (qIndex >= params.qCount || l > params.L) {
        return;
    }

    let nOrders = params.L + 1u;

    // Retain all m accumulators locally while processing atoms.
    // This allows each atom's amplitude and Bessel value to be
    // loaded only once, regardless of the number of m-tiles.
    var sums : array<vec2<f32>, 65>;

    for (var m = 0u; m <= l; m++) {
        sums[m] = vec2<f32>(0.0, 0.0);
    }

    // Process each thread's subset of atoms.
    for (
        var atomIndex = threadIndex;
        atomIndex < params.atomCount;
        atomIndex += WORKGROUP_SIZE
    ) {
        let amplitudeIndex =
            (params.amplitudeQOffset + qIndex) *
            params.atomCount + atomIndex;

        let f = amplitudes[amplitudeIndex];

        let besselIndex =
            (qIndex * (params.L + 1u) + l) *
            params.atomCount + atomIndex;

        let jl = besselValues[besselIndex];

        let commonFactor = f * jl;

        // Reuse commonFactor for every m belonging to this l.
        for (var m = 0u; m <= l; m++) {
            let coefficientIndex =
                l * (l + 1u) / 2u + m;

            let harmonicIndex =
                (coefficientIndex * params.atomCount +
                atomIndex) * 2u;

            let yReal = harmonics[harmonicIndex];
            let yImag = harmonics[harmonicIndex + 1u];

            sums[m].x += commonFactor * yReal;
            sums[m].y -= commonFactor * yImag;
        }
    }

    // Now reduce the accumulated m coefficients in tiles of eight.
    // The shared-memory arrays are reused for each tile.
    for (
        var mStart = 0u;
        mStart <= l;
        mStart += M_TILE_SIZE
    ) {
        // Copy this tile's local accumulators into shared memory.
        for (var t = 0u; t < M_TILE_SIZE; t++) {
            let m = mStart + t;

            if (m <= l) {
                partialReal[t][threadIndex] = sums[m].x;
                partialImag[t][threadIndex] = sums[m].y;
            } else {
                partialReal[t][threadIndex] = 0.0;
                partialImag[t][threadIndex] = 0.0;
            }
        }

        workgroupBarrier();

        // Parallel reduction.
        var stride = WORKGROUP_SIZE / 2u;

        loop {
            if (stride == 0u) {
                break;
            }

            if (threadIndex < stride) {
                for (var t = 0u; t < M_TILE_SIZE; t++) {
                    partialReal[t][threadIndex] +=
                        partialReal[t][threadIndex + stride];

                    partialImag[t][threadIndex] +=
                        partialImag[t][threadIndex + stride];
                }
            }

            workgroupBarrier();
            stride /= 2u;
        }

        // Write the final coefficients for this tile.
        if (threadIndex == 0u) {
            let fourPi = 12.566370614359172;

            for (var t = 0u; t < M_TILE_SIZE; t++) {
                let m = mStart + t;

                if (m <= l) {
                    let coefficientIndex =
                        l * (l + 1u) / 2u + m;

                    let outputIndex =
                        ((params.qOffset + qIndex) * params.positiveCount +
                        coefficientIndex) * 2u;

                    let realSum = partialReal[t][0];
                    let imagSum = partialImag[t][0];

                    var outputReal = 0.0;
                    var outputImag = 0.0;

                    switch (l % 4u) {
                        case 0u: {
                            outputReal = realSum;
                            outputImag = imagSum;
                        }
                        case 1u: {
                            outputReal = -imagSum;
                            outputImag = realSum;
                        }
                        case 2u: {
                            outputReal = -realSum;
                            outputImag = -imagSum;
                        }
                        default: {
                            outputReal = imagSum;
                            outputImag = -realSum;
                        }
                    }

                    coefficientOutput[outputIndex] =
                        outputReal * fourPi;

                    coefficientOutput[outputIndex + 1u] =
                        outputImag * fourPi;
                }
            }
        }

        // Ensure all threads have finished reading shared memory
        // before it is overwritten by the next m-tile.
        workgroupBarrier();
    }
}
