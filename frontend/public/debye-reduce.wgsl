struct Params {
    atomCount : u32,
    qCount : u32,
    qOffset : u32,
    iTileCount : u32,
};

@group(0) @binding(0)
var<storage, read> partialInput : array<f32>;

@group(0) @binding(1)
var<storage, read_write> output : array<f32>;

@group(0) @binding(2)
var<uniform> params : Params;

var<workgroup> partial : array<f32, 64>;


@compute
@workgroup_size(64)
fn main(
    @builtin(workgroup_id) workgroupId : vec3<u32>,
    @builtin(local_invocation_id) localId : vec3<u32>
) {
    let qIndex = workgroupId.x;
    let localIndex = localId.x;

    if (qIndex >= params.qCount) {
        return;
    }

    var total : f32 = 0.0;

    // Each lane sums a subset of the atom-block results.
    for (
        var i : u32 = localIndex;
        i < params.iTileCount;
        i += 64u
    ) {
        let index = qIndex * params.iTileCount + i;
        total += partialInput[index];
    }

    partial[localIndex] = total;

    workgroupBarrier();

    var stride : u32 = 32u;

    while (stride > 0u) {
        if (localIndex < stride) {
            partial[localIndex] += partial[localIndex + stride];
        }

        workgroupBarrier();

        stride = stride / 2u;
    }

    if (localIndex == 0u) {
        output[qIndex] = partial[0];
    }
}