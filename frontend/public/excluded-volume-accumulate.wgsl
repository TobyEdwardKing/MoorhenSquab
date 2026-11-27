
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
    let threadIndex = localId.x;

    if (qIndex >= params.qCount) {
        return;
    }

    // ------------------------------------------------------------
    // Decode workgroupId.z into an l value and an m-tile index.
    //
    // Each l has ceil((l + 1) / M_TILE_SIZE) tiles.
    // ------------------------------------------------------------

    var remaining = workgroupId.z;
    var l = 0u;
    var tileIndex = 0u;
    var found = false;

    loop {
        if (l > params.L) {
            break;
        }

        let tilesForL = (l + M_TILE_SIZE) / M_TILE_SIZE;

        if (remaining < tilesForL) {
            tileIndex = remaining;
            found = true;
            break;
        }

        remaining -= tilesForL;
        l++;
    }

    if (!found) {
        return;
    }

    let mStart = tileIndex * M_TILE_SIZE;
    let nOrders = params.L + 1u;

    // ------------------------------------------------------------
    // Accumulate this tile's m coefficients over all atoms.
    //
    // Each thread holds only eight complex accumulators.
    // ------------------------------------------------------------

    var sums : array<vec2<f32>, 8>;

    for (var t = 0u; t < M_TILE_SIZE; t++) {
        sums[t] = vec2<f32>(0.0, 0.0);
    }

    for (
        var atomIndex = threadIndex;
        atomIndex < params.atomCount;
        atomIndex += WORKGROUP_SIZE
    ) {
        let besselIndex =
            (qIndex * nOrders + l) * params.atomCount + atomIndex;

        let commonFactor = weightedBessel[besselIndex];
        let originalAtomIndex = atomIndices[atomIndex];

        for (var t = 0u; t < M_TILE_SIZE; t++) {
            let m = mStart + t;

            if (m <= l) {
                let coefficientIndex = l * (l + 1u) / 2u + m;

                let harmonicIndex =
                    (coefficientIndex * params.originalAtomCount
                    + originalAtomIndex) * 2u;

                let yReal = harmonics[harmonicIndex];
                let yImag = harmonics[harmonicIndex + 1u];

                sums[t].x += commonFactor * yReal;
                sums[t].y -= commonFactor * yImag;
            }
        }
    }

    // ------------------------------------------------------------
    // Reduce the eight m accumulators across the workgroup.
    // ------------------------------------------------------------

    for (var t = 0u; t < M_TILE_SIZE; t++) {
        partialReal[t][threadIndex] = sums[t].x;
        partialImag[t][threadIndex] = sums[t].y;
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

    // ------------------------------------------------------------
    // Write the completed coefficients.
    // ------------------------------------------------------------

    if (threadIndex == 0u) {
        let fourPi = 12.566370614359172;

        for (var t = 0u; t < M_TILE_SIZE; t++) {
            let m = mStart + t;

            if (m <= l) {
                let coefficientIndex = l * (l + 1u) / 2u + m;

                let outputIndex =
                    ((params.qOffset + qIndex) * params.positiveCount
                    + coefficientIndex) * 2u;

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

                coefficientOutput[outputIndex] = outputReal * fourPi;
                coefficientOutput[outputIndex + 1u] = outputImag * fourPi;
            }
        }
    }
}
