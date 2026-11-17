
struct Params {
    atomCount : u32,
    qCount : u32,
    L : u32,
    positiveCount : u32,
    qOffset : u32,
    originalAtomCount : u32,
};

const WORKGROUP_SIZE : u32 = 256u;
const M_TILE_SIZE : u32 = 8u;
const MAX_ORDERS : u32 = 65u;

@group(0) @binding(0)
var<storage, read> harmonics : array<f32>;

@group(0) @binding(1)
var<storage, read> weightedBessel : array<f32>;

@group(0) @binding(2)
var<storage, read_write> coefficientOutput : array<f32>;

@group(0) @binding(3)
var<uniform> params : Params;

@group(0) @binding(4)
var<storage, read> atomIndices : array<u32>;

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

    var sums : array<vec2<f32>, 65>;

    for (var m = 0u; m < MAX_ORDERS; m++) {
        sums[m] = vec2<f32>(0.0, 0.0);
    }

    let nOrders = params.L + 1u;

    for (
        var atomIndex = threadIndex;
        atomIndex < params.atomCount;
        atomIndex += WORKGROUP_SIZE
    ) {
        let besselIndex =
            (qIndex * nOrders + l) *
            params.atomCount + atomIndex;

        let commonFactor = weightedBessel[besselIndex];

        // Map the filtered excluded-volume atom back to
        // its original position in the atomic GPU arrays.
        let originalAtomIndex = atomIndices[atomIndex];

        for (var m = 0u; m <= l; m++) {
            let coefficientIndex =
                l * (l + 1u) / 2u + m;

            // The harmonic buffer uses the ORIGINAL atom count.
            let harmonicIndex =
                (coefficientIndex * params.originalAtomCount +
                originalAtomIndex) * 2u;

            let yReal = harmonics[harmonicIndex];
            let yImag = harmonics[harmonicIndex + 1u];

            // Multiply by conjugate(Y_lm).
            sums[m].x += commonFactor * yReal;
            sums[m].y -= commonFactor * yImag;
        }
    }

    for (
        var mStart = 0u;
        mStart <= l;
        mStart += M_TILE_SIZE
    ) {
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

        if (threadIndex == 0u) {
            let fourPi = 12.566370614359172;

            for (var t = 0u; t < M_TILE_SIZE; t++) {
                let m = mStart + t;

                if (m <= l) {
                    let coefficientIndex =
                        l * (l + 1u) / 2u + m;

                    let outputIndex =
                        ((params.qOffset + qIndex) *
                        params.positiveCount +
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

        workgroupBarrier();
    }
}
