
/**
 * WebGPU implementation of the atomic multipole calculation.
 *
 * The CPU prepares:
 * - Centred atomic coordinates
 * - Positive-m spherical harmonics
 * - q-dependent atomic form-factor amplitudes
 *
 * The GPU calculates:
 * - Spherical Bessel functions j_l(qr)
 * - Positive-m multipole coefficients
 *
 * Negative-m coefficients are reconstructed in C++.
 */

export class MultipoleGPU {

    async calculateCoefficients(
        qValues: Float32Array,
        positions: Float32Array,
        harmonics: Float32Array,
        amplitudes: Float32Array,
        L: number
    ): Promise<Float32Array> {

        if (!this.device) {
            throw new Error("MultipoleGPU has not been initialised.");
        }

        if (L < 0 || L > 64 || !Number.isInteger(L)) {
            throw new Error("Multipole L must be an integer between 0 and 64.");
        }

        if (qValues.length === 0) {
            throw new Error("No q values supplied.");
        }

        if (positions.length === 0 || positions.length % 3 !== 0) {
            throw new Error("Invalid position array.");
        }

        this.atomCount = positions.length / 3;
        this.L = L;
        this.positiveCount = ((L + 1) * (L + 2)) / 2;

        const expectedHarmonicFloats =
            this.atomCount * this.positiveCount * 2;

        if (harmonics.length !== expectedHarmonicFloats) {
            throw new Error(
                `Harmonic array has wrong size. Expected ${expectedHarmonicFloats}, got ${harmonics.length}.`
            );
        }

        const expectedAmplitudeFloats =
            this.atomCount * qValues.length;

        if (amplitudes.length !== expectedAmplitudeFloats) {
            throw new Error(
                `Amplitude array has wrong size. Expected ${expectedAmplitudeFloats}, got ${amplitudes.length}.`
            );
        }

        const maxStorageBytes =
            this.device.limits.maxStorageBufferBindingSize;

        const maxBufferBytes =
            this.device.limits.maxBufferSize;

        const positionBytes = positions.byteLength;
        const harmonicBytes = harmonics.byteLength;

        if (positionBytes > maxStorageBytes) {
            throw new Error("Multipole position buffer exceeds the GPU storage-buffer limit.");
        }

        if (harmonicBytes > maxStorageBytes) {
            throw new Error("Multipole harmonic buffer exceeds the GPU storage-buffer limit.");
        }

        const nOrders = L + 1;

        // Each q point contains one amplitude per atom.
        const bytesPerQ =
            this.atomCount * Float32Array.BYTES_PER_ELEMENT;

        // Leave enough room for the GPU's storage-buffer binding limit.
        const maxAmplitudeBufferBytes =
            Math.min(maxStorageBytes, maxBufferBytes);

        const maxQPerChunk =
            Math.floor(maxAmplitudeBufferBytes / bytesPerQ);

        // Align chunk boundaries with the q batch size so that
        // an individual batch never crosses between amplitude buffers.
        const qPerAmplitudeChunk =
            Math.floor(maxQPerChunk / this.qBatchSize) *
            this.qBatchSize;

        if (qPerAmplitudeChunk < this.qBatchSize) {
            throw new Error(
                "GPU storage-buffer limit is too small for the amplitude data."
            );
        }

        const amplitudeChunkCount =
            Math.ceil(qValues.length / qPerAmplitudeChunk);

        const batchCount =
            Math.ceil(qValues.length / this.qBatchSize);

        const submissionCount =
            Math.ceil(batchCount / this.batchesPerSubmission);

        console.log(
            `[MultipoleGPU] Amplitude chunks: ${amplitudeChunkCount}, ` +
            `q points per chunk: ${qPerAmplitudeChunk}`
        );

        const outputFloatCount =
            qValues.length * this.positiveCount * 2;

        const outputBytes =
            outputFloatCount * Float32Array.BYTES_PER_ELEMENT;

        if (outputBytes > maxStorageBytes || outputBytes > maxBufferBytes) {
            throw new Error(
                `Full multipole output buffer (${outputBytes} bytes) exceeds the GPU buffer limit.`
            );
        }

        const result = new Float32Array(outputFloatCount);

        const timings = {
            persistentBufferCreation: 0,
            persistentUploads: 0,
            batchBufferCreation: 0,
            batchUploads: 0,
            bindGroupCreation: 0,
            commandEncoding: 0,
            gpuAndReadback: 0,
            besselGpu: 0,
            accumulationGpu: 0,
            resultCopy: 0
        };

        const calculationStart = performance.now();

        // Four timestamps per batch:
        // Bessel start/end, accumulation start/end.
        const timestampQueryCount = batchCount * 4;

        const timestampQuerySet =
            this.timestampQueriesSupported
                ? this.device.createQuerySet({
                    type: "timestamp",
                    count: timestampQueryCount
                })
                : null;

        // Query resolve and readback buffer sizes must be multiples of 256.
        const timestampDataBytes =
            timestampQueryCount * 8;

        const timestampBufferBytes =
            Math.ceil(timestampDataBytes / 256) * 256;

        const timestampResolveBuffer =
            timestampQuerySet
                ? this.device.createBuffer({
                    size: timestampBufferBytes,
                    usage:
                        GPUBufferUsage.QUERY_RESOLVE |
                        GPUBufferUsage.COPY_SRC
                })
                : null;

        const timestampReadBuffer =
            timestampQuerySet
                ? this.device.createBuffer({
                    size: timestampBufferBytes,
                    usage:
                        GPUBufferUsage.COPY_DST |
                        GPUBufferUsage.MAP_READ
                })
                : null;

        console.log(
            `[MultipoleGPU] Atoms: ${this.atomCount}, q points: ${qValues.length}, L: ${L}`
        );

        console.log(
            `[MultipoleGPU] Positive-m coefficients: ${this.positiveCount}`
        );

        console.log(
            `[MultipoleGPU] q batch size: ${this.qBatchSize}, batches: ${batchCount}`
        );

        console.log(
            `[MultipoleGPU] Batches per submission: ${this.batchesPerSubmission}, ` +
            `submissions: ${submissionCount}`
        );

        let positionBuffer: GPUBuffer | undefined;
        let harmonicBuffer: GPUBuffer | undefined;
        let outputBuffer: GPUBuffer | undefined;
        let readBuffer: GPUBuffer | undefined;

        // Keep transient buffers alive until all submitted GPU work has finished.
        const batchBuffers: GPUBuffer[] = [];
        const amplitudeBuffers: GPUBuffer[] = [];

        try {

            // -------------------------------------------------
            // Persistent buffers.
            // -------------------------------------------------

            let t = performance.now();

            positionBuffer = this.device.createBuffer({
                size: Math.max(4, positionBytes),
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.COPY_DST
            });

            harmonicBuffer = this.device.createBuffer({
                size: Math.max(4, harmonicBytes),
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.COPY_DST
            });

            // One output buffer for every q value.
            outputBuffer = this.device.createBuffer({
                size: outputBytes,
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.COPY_SRC
            });

            // One readback buffer for the complete result.
            readBuffer = this.device.createBuffer({
                size: outputBytes,
                usage:
                    GPUBufferUsage.COPY_DST |
                    GPUBufferUsage.MAP_READ
            });

            timings.persistentBufferCreation += performance.now() - t;

            t = performance.now();

            this.device.queue.writeBuffer(
                positionBuffer,
                0,
                positions
            );

            this.device.queue.writeBuffer(
                harmonicBuffer,
                0,
                harmonics
            );

            // Upload the complete amplitude array in GPU-compatible chunks.
            // Each chunk is uploaded exactly once.
            for (
                let chunkIndex = 0;
                chunkIndex < amplitudeChunkCount;
                chunkIndex++
            ) {
                const chunkStart =
                    chunkIndex * qPerAmplitudeChunk;

                const chunkEnd =
                    Math.min(
                        chunkStart + qPerAmplitudeChunk,
                        qValues.length
                    );

                const amplitudeStart =
                    chunkStart * this.atomCount;

                const amplitudeEnd =
                    chunkEnd * this.atomCount;

                const amplitudeChunk =
                    amplitudes.subarray(amplitudeStart, amplitudeEnd);

                const amplitudeBuffer =
                    this.device.createBuffer({
                        size: amplitudeChunk.byteLength,
                        usage:
                            GPUBufferUsage.STORAGE |
                            GPUBufferUsage.COPY_DST
                    });

                this.device.queue.writeBuffer(
                    amplitudeBuffer,
                    0,
                    amplitudeChunk
                );

                amplitudeBuffers.push(amplitudeBuffer);
            }

            timings.persistentUploads += performance.now() - t;


            // -------------------------------------------------
            // Submit q batches in groups.
            // -------------------------------------------------

            const qPointsPerSubmission =
                this.qBatchSize * this.batchesPerSubmission;

            let batchNumber = 0;

            for (
                let groupStart = 0;
                groupStart < qValues.length;
                groupStart += qPointsPerSubmission
            ) {

                const encoder =
                    this.device.createCommandEncoder();

                const groupEnd =
                    Math.min(
                        groupStart + qPointsPerSubmission,
                        qValues.length
                    );

                for (
                    let start = groupStart;
                    start < groupEnd;
                    start += this.qBatchSize, batchNumber++
                ) {

                    const batchStart = performance.now();

                    const end = Math.min(
                        start + this.qBatchSize,
                        qValues.length
                    );

                    const qBatch = qValues.subarray(start, end);

                    const qCount = qBatch.length;

                    // Select the persistent amplitude buffer containing this q batch.
                    const amplitudeChunkIndex =
                        Math.floor(start / qPerAmplitudeChunk);

                    const amplitudeBuffer =
                        amplitudeBuffers[amplitudeChunkIndex];

                    // q index relative to the beginning of this amplitude buffer.
                    const amplitudeQOffset =
                        start % qPerAmplitudeChunk;

                    const besselFloatCount =
                        qCount * this.atomCount * nOrders;

                    const besselBytes =
                        besselFloatCount * Float32Array.BYTES_PER_ELEMENT;

                    if (besselBytes > maxStorageBytes) {
                        throw new Error(
                            "Bessel intermediate buffer exceeds the GPU storage-buffer limit."
                        );
                    }

                    // -------------------------------------------------
                    // Allocate transient batch buffers.
                    // -------------------------------------------------

                    t = performance.now();

                    const qBuffer = this.device.createBuffer({
                        size: Math.max(4, qBatch.byteLength),
                        usage:
                            GPUBufferUsage.STORAGE |
                            GPUBufferUsage.COPY_DST
                    });

                    const besselBuffer = this.device.createBuffer({
                        size: besselBytes,
                        usage: GPUBufferUsage.STORAGE
                    });

                    // The shared output buffer is used by every batch.
                    const paramsBuffer = this.device.createBuffer({
                        size: 32,
                        usage:
                            GPUBufferUsage.UNIFORM |
                            GPUBufferUsage.COPY_DST
                    });

                    batchBuffers.push(
                        qBuffer,
                        besselBuffer,
                        paramsBuffer
                    );

                    timings.batchBufferCreation += performance.now() - t;

                    // -------------------------------------------------
                    // Upload this batch's data and parameters.
                    // -------------------------------------------------

                    t = performance.now();

                    this.device.queue.writeBuffer(
                        qBuffer,
                        0,
                        qBatch
                    );

                    const paramsData = new Uint32Array([
                        this.atomCount,
                        qCount,
                        L,
                        this.positiveCount,
                        start,
                        amplitudeQOffset
                    ]);

                    this.device.queue.writeBuffer(
                        paramsBuffer,
                        0,
                        paramsData
                    );

                    timings.batchUploads += performance.now() - t;

                    // -------------------------------------------------
                    // Bind groups.
                    // -------------------------------------------------

                    t = performance.now();

                    const besselBindGroup =
                        this.device.createBindGroup({
                            layout:
                                this.besselPipeline.getBindGroupLayout(0),

                            entries: [
                                {
                                    binding: 0,
                                    resource: { buffer: positionBuffer }
                                },
                                {
                                    binding: 1,
                                    resource: { buffer: qBuffer }
                                },
                                {
                                    binding: 2,
                                    resource: { buffer: besselBuffer }
                                },
                                {
                                    binding: 3,
                                    resource: { buffer: paramsBuffer }
                                }
                            ]
                        });

                    const accumulationBindGroup =
                        this.device.createBindGroup({
                            layout:
                                this.accumulatePipeline.getBindGroupLayout(0),

                            entries: [
                                {
                                    binding: 0,
                                    resource: { buffer: harmonicBuffer }
                                },
                                {
                                    binding: 1,
                                    resource: { buffer: besselBuffer }
                                },
                                {
                                    binding: 2,
                                    resource: { buffer: amplitudeBuffer }
                                },
                                {
                                    binding: 3,
                                    resource: { buffer: outputBuffer }
                                },
                                {
                                    binding: 4,
                                    resource: { buffer: paramsBuffer }
                                }
                            ]
                        });

                    timings.bindGroupCreation += performance.now() - t;

                    // -------------------------------------------------
                    // Encode this batch into the group's encoder.
                    // -------------------------------------------------

                    t = performance.now();

                    const queryBase = batchNumber * 4;

                    const besselPass = encoder.beginComputePass({
                        timestampWrites: timestampQuerySet
                            ? {
                                querySet: timestampQuerySet,
                                beginningOfPassWriteIndex: queryBase,
                                endOfPassWriteIndex: queryBase + 1
                            }
                            : undefined
                    });

                    besselPass.setPipeline(this.besselPipeline);
                    besselPass.setBindGroup(0, besselBindGroup);

                    besselPass.dispatchWorkgroups(
                        Math.ceil(this.atomCount / 64),
                        qCount
                    );

                    besselPass.end();

                    const accumulatePass = encoder.beginComputePass({
                        timestampWrites: timestampQuerySet
                            ? {
                                querySet: timestampQuerySet,
                                beginningOfPassWriteIndex: queryBase + 2,
                                endOfPassWriteIndex: queryBase + 3
                            }
                            : undefined
                    });

                    accumulatePass.setPipeline(this.accumulatePipeline);
                    accumulatePass.setBindGroup(0, accumulationBindGroup);

                    accumulatePass.dispatchWorkgroups(
                        1,
                        qCount,
                        L + 1
                    );

                    accumulatePass.end();

                    timings.commandEncoding += performance.now() - t;

                    if (
                        batchNumber === 0 ||
                        (batchNumber + 1) % 50 === 0 ||
                        end === qValues.length
                    ) {
                        console.log(
                            `[MultipoleGPU] Encoded batch ${batchNumber + 1}/${batchCount}: ` +
                            `q ${start}-${end - 1}, ` +
                            `encoding ${(performance.now() - batchStart).toFixed(2)} ms`
                        );
                    }
                }

                // Submit the complete group of batches together.
                this.device.queue.submit([
                    encoder.finish()
                ]);
            }


            // -------------------------------------------------
            // One final readback after every group has been submitted.
            // -------------------------------------------------

            t = performance.now();

            const finalEncoder = this.device.createCommandEncoder();

            finalEncoder.copyBufferToBuffer(
                outputBuffer,
                0,
                readBuffer,
                0,
                outputBytes
            );

            if (
                timestampQuerySet &&
                timestampResolveBuffer &&
                timestampReadBuffer
            ) {
                finalEncoder.resolveQuerySet(
                    timestampQuerySet,
                    0,
                    timestampQueryCount,
                    timestampResolveBuffer,
                    0
                );

                finalEncoder.copyBufferToBuffer(
                    timestampResolveBuffer,
                    0,
                    timestampReadBuffer,
                    0,
                    timestampDataBytes
                );
            }

            this.device.queue.submit([
                finalEncoder.finish()
            ]);

            // Wait for the complete output and all timestamps together.
            const mapPromises: Promise<void>[] = [
                readBuffer.mapAsync(GPUMapMode.READ)
            ];

            if (timestampReadBuffer) {
                mapPromises.push(
                    timestampReadBuffer.mapAsync(
                        GPUMapMode.READ,
                        0,
                        timestampBufferBytes
                    )
                );
            }

            await Promise.all(mapPromises);

            timings.gpuAndReadback += performance.now() - t;

            // -------------------------------------------------
            // Collect GPU timings.
            // -------------------------------------------------

            if (timestampReadBuffer) {

                const timestampData =
                    new BigUint64Array(
                        timestampReadBuffer.getMappedRange().slice(0)
                    );

                for (
                    let i = 0;
                    i < batchCount;
                    i++
                ) {
                    const base = i * 4;

                    timings.besselGpu +=
                        Number(
                            timestampData[base + 1] -
                            timestampData[base]
                        ) / 1e6;

                    timings.accumulationGpu +=
                        Number(
                            timestampData[base + 3] -
                            timestampData[base + 2]
                        ) / 1e6;
                }

                timestampReadBuffer.unmap();
            }

            // -------------------------------------------------
            // Copy the complete result into the returned array.
            // -------------------------------------------------

            t = performance.now();

            const mappedResult =
                new Float32Array(readBuffer.getMappedRange());

            result.set(mappedResult);

            readBuffer.unmap();

            timings.resultCopy += performance.now() - t;

        } finally {

            // All submitted work has completed by the time the
            // final readback mapping has completed.
            for (const buffer of batchBuffers) {
                buffer.destroy();
            }

            for (const buffer of amplitudeBuffers) {
                buffer.destroy();
            }

            positionBuffer?.destroy();
            harmonicBuffer?.destroy();
            outputBuffer?.destroy();
            readBuffer?.destroy();

            timestampResolveBuffer?.destroy();
            timestampReadBuffer?.destroy();
            timestampQuerySet?.destroy();
        }

        // -------------------------------------------------
        // Timing breakdown.
        // -------------------------------------------------

        const elapsed = performance.now() - calculationStart;

        const totalMeasured =
            timings.persistentBufferCreation +
            timings.persistentUploads +
            timings.batchBufferCreation +
            timings.batchUploads +
            timings.bindGroupCreation +
            timings.commandEncoding +
            timings.gpuAndReadback +
            timings.resultCopy;

        console.log("[MultipoleGPU] Timing breakdown:");

        console.table({
            persistentBufferCreation:
                `${timings.persistentBufferCreation.toFixed(2)} ms`,

            persistentUploads:
                `${timings.persistentUploads.toFixed(2)} ms`,

            batchBufferCreation:
                `${timings.batchBufferCreation.toFixed(2)} ms`,

            batchUploads:
                `${timings.batchUploads.toFixed(2)} ms`,

            bindGroupCreation:
                `${timings.bindGroupCreation.toFixed(2)} ms`,

            commandEncoding:
                `${timings.commandEncoding.toFixed(2)} ms`,

            gpuAndReadback:
                `${timings.gpuAndReadback.toFixed(2)} ms`,

            besselGpu:
                `${timings.besselGpu.toFixed(2)} ms`,

            accumulationGpu:
                `${timings.accumulationGpu.toFixed(2)} ms`,

            resultCopy:
                `${timings.resultCopy.toFixed(2)} ms`,

            totalMeasured:
                `${totalMeasured.toFixed(2)} ms`,

            totalElapsed:
                `${elapsed.toFixed(2)} ms`
        });

        console.log(
            `[MultipoleGPU] Completed ${qValues.length} q values ` +
            `in ${elapsed.toFixed(2)} ms`
        );

        return result;
    }


    device!: GPUDevice;

    besselPipeline!: GPUComputePipeline;
    accumulatePipeline!: GPUComputePipeline;

    atomCount = 0;
    L = 0;
    positiveCount = 0;

    timestampQueriesSupported = false;

    private readonly qBatchSize = 4;
    private readonly batchesPerSubmission = 8;


    async initialise() {

        if (!navigator.gpu) {
            throw new Error("WebGPU not supported.");
        }

        const adapter =
            await navigator.gpu.requestAdapter();

        if (!adapter) {
            throw new Error("No GPU adapter.");
        }

        const timestampSupported =
            adapter.features.has("timestamp-query");

        this.device = await adapter.requestDevice({
            requiredFeatures: timestampSupported
                ? ["timestamp-query"]
                : [],
        });

        this.timestampQueriesSupported = timestampSupported;

        const besselShader =
            await fetch("/multipole-bessel.wgsl")
                .then(r => {
                    if (!r.ok) {
                        throw new Error(
                            "Could not load multipole-bessel.wgsl."
                        );
                    }

                    return r.text();
                });

        const besselModule =
            this.device.createShaderModule({
                code: besselShader
            });

        this.besselPipeline =
            this.device.createComputePipeline({
                layout: "auto",
                compute: {
                    module: besselModule,
                    entryPoint: "main"
                }
            });

        const accumulateShader =
            await fetch("/multipole-accumulate.wgsl")
                .then(r => {
                    if (!r.ok) {
                        throw new Error(
                            "Could not load multipole-accumulate.wgsl."
                        );
                    }

                    return r.text();
                });

        const accumulateModule =
            this.device.createShaderModule({
                code: accumulateShader
            });

        this.accumulatePipeline =
            this.device.createComputePipeline({
                layout: "auto",
                compute: {
                    module: accumulateModule,
                    entryPoint: "main"
                }
            });

        console.log("[MultipoleGPU] Initialised.");
    }


    private createStorageBuffer(
        data: Float32Array,
        extraUsage = 0
    ): GPUBuffer {

        const buffer =
            this.device.createBuffer({
                size: Math.max(4, data.byteLength),
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.COPY_DST |
                    extraUsage
            });

        if (data.byteLength > 0) {
            this.device.queue.writeBuffer(
                buffer,
                0,
                data
            );
        }

        return buffer;
    }
}
