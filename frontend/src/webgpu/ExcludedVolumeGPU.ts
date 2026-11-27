
export class ExcludedVolumeGPU {

    device!: GPUDevice;

    besselPipeline!: GPUComputePipeline;
    accumulatePipeline!: GPUComputePipeline;

    atomCount = 0;
    L = 0;
    positiveCount = 0;

    private readonly qBatchSize = 4;
    private timestampQuerySet?: GPUQuerySet;
    private timestampResolveBuffer?: GPUBuffer;
    private timestampReadBuffer?: GPUBuffer;
    async initialise() {

        if (!navigator.gpu) {
            throw new Error("WebGPU not supported.");
        }

        const adapter = await navigator.gpu.requestAdapter();

        if (!adapter) {
            throw new Error("No GPU adapter.");
        }

        const requiredFeatures: GPUFeatureName[] = [];

        if (adapter.features.has("timestamp-query")) {
            requiredFeatures.push("timestamp-query");
        }

        this.device = await adapter.requestDevice({
            requiredFeatures,
        });

        const besselShader = await fetch(
            "/excluded-volume-bessel.wgsl"
        ).then(r => {
            if (!r.ok) {
                throw new Error(
                    "Could not load excluded-volume-bessel.wgsl."
                );
            }
            return r.text();
        });

        const besselModule = this.device.createShaderModule({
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

        const accumulateShader = await fetch(
            "/excluded-volume-accumulate.wgsl"
        ).then(r => {
            if (!r.ok) {
                throw new Error(
                    "Could not load excluded-volume-accumulate.wgsl."
                );
            }
            return r.text();
        });

        const accumulateModule = this.device.createShaderModule({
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

        console.log("[ExcludedVolumeGPU] Initialised.");
    }


    async calculateCoefficients(
        qValues: Float32Array,
        radialDistances: Float32Array,
        volumes: Float32Array,
        volumeCoefficients: Float32Array,
        harmonics: Float32Array,
        atomIndices: Uint32Array,
        originalAtomCount: number,
        L: number
    ): Promise<Float32Array> {

        if (!this.device) {
            throw new Error(
                "ExcludedVolumeGPU has not been initialised."
            );
        }

        if (!Number.isInteger(L) || L < 0 || L > 64) {
            throw new Error(
                "Excluded-volume L must be between 0 and 64."
            );
        }

        if (qValues.length === 0) {
            throw new Error("No q values supplied.");
        }

        this.atomCount = radialDistances.length;
        this.L = L;
        this.positiveCount = ((L + 1) * (L + 2)) / 2;

        if (this.atomCount === 0) {
            throw new Error("No valid excluded-volume atoms.");
        }

        if (volumes.length !== this.atomCount ||
            volumeCoefficients.length !== this.atomCount) {
            throw new Error(
                "Excluded-volume atom input arrays have inconsistent lengths."
            );
        }

        if (atomIndices.length !== this.atomCount) {
        throw new Error(
            "Excluded-volume atom index array has an inconsistent length."
            );
        }

        if (!Number.isInteger(originalAtomCount) ||
            originalAtomCount <= 0) {
            throw new Error("Invalid original atomic GPU atom count.");
        }

        for (const index of atomIndices) {
            if (index >= originalAtomCount) {
                throw new Error(
                    `Excluded-volume atom index ${index} exceeds original atom count ${originalAtomCount}.`
                );
            }
        }

        const expectedHarmonics =
            originalAtomCount * this.positiveCount * 2;

        if (harmonics.length !== expectedHarmonics) {
            throw new Error(
                `Expected ${expectedHarmonics} atomic harmonic floats, ` +
                `received ${harmonics.length}.`
            );
        }
        const maxStorageBytes =
            this.device.limits.maxStorageBufferBindingSize;

        const maxBufferBytes =
            this.device.limits.maxBufferSize;

        const atomInputBytes = [
            radialDistances.byteLength,
            volumes.byteLength,
            volumeCoefficients.byteLength,
            harmonics.byteLength,
            atomIndices.byteLength
        ];

        if (atomInputBytes.some(n => n > maxStorageBytes)) {
            throw new Error(
                "An excluded-volume input buffer exceeds the GPU storage-buffer limit."
            );
        }

        const outputFloatCount =
            qValues.length * this.positiveCount * 2;

        const outputBytes =
            outputFloatCount * Float32Array.BYTES_PER_ELEMENT;

        if (outputBytes > maxStorageBytes ||
            outputBytes > maxBufferBytes) {
            throw new Error(
                "Excluded-volume output buffer exceeds the GPU buffer limit."
            );
        }

        const nOrders = L + 1;
        const batchCount =
            Math.ceil(qValues.length / this.qBatchSize);
        const supportsTimestampQuery =
            this.device.features.has("timestamp-query");

        const timestampCount = batchCount * 4;

        if (supportsTimestampQuery) {
            this.timestampQuerySet = this.device.createQuerySet({
                type: "timestamp",
                count: timestampCount,
            });

            this.timestampResolveBuffer = this.device.createBuffer({
                size: timestampCount * 8,
                usage:
                    GPUBufferUsage.QUERY_RESOLVE |
                    GPUBufferUsage.COPY_SRC,
            });

            this.timestampReadBuffer = this.device.createBuffer({
                size: timestampCount * 8,
                usage:
                    GPUBufferUsage.COPY_DST |
                    GPUBufferUsage.MAP_READ,
            });
        }
        const mTileSize = 8;
        // let mTileWorkgroupCount = 0;

        // for (let l = 0; l <= L; l++) {
        //     mTileWorkgroupCount += Math.ceil((l + 1) / mTileSize);
        // }
        const result = new Float32Array(outputFloatCount);

        const timings = {
            persistentBufferCreation: 0,
            persistentUploads: 0,
            batchBufferCreation: 0,
            batchUploads: 0,
            bindGroupCreation: 0,
            commandEncoding: 0,
            gpuAndReadback: 0,
            resultCopy: 0
        };

        const startTime = performance.now();

        let radialBuffer: GPUBuffer | undefined;
        let volumeBuffer: GPUBuffer | undefined;
        let volumeCoefficientBuffer: GPUBuffer | undefined;
        let harmonicBuffer: GPUBuffer | undefined;
        let atomIndexBuffer: GPUBuffer | undefined;
        let outputBuffer: GPUBuffer | undefined;
        let readBuffer: GPUBuffer | undefined;

        const transientBuffers: GPUBuffer[] = [];

        try {

            // Persistent buffers.
            let t = performance.now();

            const makeStorageBuffer = (size: number) =>
                this.device.createBuffer({
                    size: Math.max(4, size),
                    usage:
                        GPUBufferUsage.STORAGE |
                        GPUBufferUsage.COPY_DST
                });

            radialBuffer = makeStorageBuffer(
                radialDistances.byteLength
            );

            volumeBuffer = makeStorageBuffer(
                volumes.byteLength
            );

            volumeCoefficientBuffer = makeStorageBuffer(
                volumeCoefficients.byteLength
            );
            harmonicBuffer = makeStorageBuffer(
                harmonics.byteLength
            );
            atomIndexBuffer = makeStorageBuffer(
                atomIndices.byteLength
            );
            

            outputBuffer = this.device.createBuffer({
                size: outputBytes,
                usage:
                    GPUBufferUsage.STORAGE |
                    GPUBufferUsage.COPY_SRC
            });

            readBuffer = this.device.createBuffer({
                size: outputBytes,
                usage:
                    GPUBufferUsage.COPY_DST |
                    GPUBufferUsage.MAP_READ
            });

            timings.persistentBufferCreation =
                performance.now() - t;


            // Upload atom-specific data once.
            t = performance.now();

            this.device.queue.writeBuffer(
                radialBuffer, 0, radialDistances
            );

            this.device.queue.writeBuffer(
                volumeBuffer, 0, volumes
            );

            this.device.queue.writeBuffer(
                volumeCoefficientBuffer, 0, volumeCoefficients
            );
            this.device.queue.writeBuffer(
                harmonicBuffer, 0, harmonics
            );

            this.device.queue.writeBuffer(
                atomIndexBuffer, 0, atomIndices
            );

            timings.persistentUploads =
                performance.now() - t;


            // Submit q batches.
            for (
                let start = 0, batchNumber = 0;
                start < qValues.length;
                start += this.qBatchSize, batchNumber++
            ) {

                const end = Math.min(
                    start + this.qBatchSize,
                    qValues.length
                );

                const qBatch = qValues.subarray(start, end);
                const qCount = qBatch.length;

                const besselFloatCount =
                    qCount * this.atomCount * nOrders;

                const besselBytes =
                    besselFloatCount * Float32Array.BYTES_PER_ELEMENT;

                if (besselBytes > maxStorageBytes) {
                    throw new Error(
                        "Excluded-volume weighted-Bessel buffer exceeds the GPU storage-buffer limit."
                    );
                }

                t = performance.now();

                const qBuffer = this.device.createBuffer({
                    size: qBatch.byteLength,
                    usage:
                        GPUBufferUsage.STORAGE |
                        GPUBufferUsage.COPY_DST
                });

                const weightedBesselBuffer =
                    this.device.createBuffer({
                        size: besselBytes,
                        usage: GPUBufferUsage.STORAGE
                    });

                const paramsBuffer = this.device.createBuffer({
                    size: 32,
                    usage:
                        GPUBufferUsage.UNIFORM |
                        GPUBufferUsage.COPY_DST
                });

                transientBuffers.push(
                    qBuffer,
                    weightedBesselBuffer,
                    paramsBuffer
                );

                timings.batchBufferCreation +=
                    performance.now() - t;


                // Upload q values and parameters.
                t = performance.now();

                this.device.queue.writeBuffer(
                    qBuffer, 0, qBatch
                );

                const params = new Uint32Array([
                    this.atomCount,
                    qCount,
                    L,
                    this.positiveCount,
                    start,
                    originalAtomCount
                ]);

                this.device.queue.writeBuffer(
                    paramsBuffer, 0, params
                );

                timings.batchUploads +=
                    performance.now() - t;


                // Bind groups.
                t = performance.now();

                const besselBindGroup =
                    this.device.createBindGroup({
                        layout:
                            this.besselPipeline.getBindGroupLayout(0),
                        entries: [
                            {
                                binding: 0,
                                resource: { buffer: radialBuffer }
                            },
                            {
                                binding: 1,
                                resource: { buffer: volumeBuffer }
                            },
                            {
                                binding: 2,
                                resource: {
                                    buffer: volumeCoefficientBuffer
                                }
                            },
                            {
                                binding: 3,
                                resource: { buffer: qBuffer }
                            },
                            {
                                binding: 4,
                                resource: {
                                    buffer: weightedBesselBuffer
                                }
                            },
                            {
                                binding: 5,
                                resource: { buffer: paramsBuffer }
                            }
                        ]
                    });

                const accumulateBindGroup =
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
                                resource: {
                                    buffer: weightedBesselBuffer
                                }
                            },
                            {
                                binding: 2,
                                resource: { buffer: outputBuffer }
                            },
                            {
                                binding: 3,
                                resource: { buffer: paramsBuffer }
                            },
                            {
                                binding: 4,
                                resource: { buffer: atomIndexBuffer }
                            }
                        ]
                    });

                timings.bindGroupCreation +=
                    performance.now() - t;


                // Encode both GPU passes.
                t = performance.now();

                const encoder =
                    this.device.createCommandEncoder();

                const besselPass = encoder.beginComputePass(
                    supportsTimestampQuery
                        ? {
                            timestampWrites: {
                                querySet: this.timestampQuerySet!,
                                beginningOfPassWriteIndex: batchNumber * 4,
                                endOfPassWriteIndex: batchNumber * 4 + 1,
                            },
                        }
                        : {}
                );

                besselPass.setPipeline(this.besselPipeline);
                besselPass.setBindGroup(0, besselBindGroup);

                besselPass.dispatchWorkgroups(
                    Math.ceil(this.atomCount / 64),
                    qCount
                );

                besselPass.end();

                const accumulatePass = encoder.beginComputePass(
                    supportsTimestampQuery
                        ? {
                            timestampWrites: {
                                querySet: this.timestampQuerySet!,
                                beginningOfPassWriteIndex: batchNumber * 4 + 2,
                                endOfPassWriteIndex: batchNumber * 4 + 3,
                            },
                        }
                        : {}
                );

                accumulatePass.setPipeline(
                    this.accumulatePipeline
                );

                accumulatePass.setBindGroup(
                    0,
                    accumulateBindGroup
                );

                accumulatePass.dispatchWorkgroups(
                    1,
                    qCount,
                    L + 1
                );

                accumulatePass.end();

                this.device.queue.submit([
                    encoder.finish()
                ]);

                timings.commandEncoding +=
                    performance.now() - t;

                if (
                    batchNumber === 0 ||
                    (batchNumber + 1) % 50 === 0 ||
                    end === qValues.length
                ) {
                    console.log(
                        `[ExcludedVolumeGPU] Submitted batch ` +
                        `${batchNumber + 1}/${batchCount}: ` +
                        `q ${start}-${end - 1}`
                    );
                }
            }


            // One readback after all q batches have been submitted.
            const finalEncoder =
                this.device.createCommandEncoder();

            finalEncoder.copyBufferToBuffer(
                outputBuffer,
                0,
                readBuffer,
                0,
                outputBytes
            );

            this.device.queue.submit([
                finalEncoder.finish()
            ]);

            // ------------------------------------------------------------
            // Resolve GPU timestamps after all batches have been submitted.
            // ------------------------------------------------------------

            if (
                supportsTimestampQuery &&
                this.timestampQuerySet &&
                this.timestampResolveBuffer &&
                this.timestampReadBuffer
            ) {
                const timingEncoder =
                    this.device.createCommandEncoder();

                timingEncoder.resolveQuerySet(
                    this.timestampQuerySet,
                    0,
                    timestampCount,
                    this.timestampResolveBuffer,
                    0
                );

                timingEncoder.copyBufferToBuffer(
                    this.timestampResolveBuffer,
                    0,
                    this.timestampReadBuffer,
                    0,
                    timestampCount * 8
                );

                this.device.queue.submit([
                    timingEncoder.finish()
                ]);

                await this.timestampReadBuffer.mapAsync(
                    GPUMapMode.READ
                );

                const timestamps = new BigUint64Array(
                    this.timestampReadBuffer.getMappedRange()
                );

                let besselNanoseconds = 0n;
                let accumulationNanoseconds = 0n;

                for (let batch = 0; batch < batchCount; batch++) {
                    const offset = batch * 4;

                    besselNanoseconds +=
                        timestamps[offset + 1] - timestamps[offset];

                    accumulationNanoseconds +=
                        timestamps[offset + 3] - timestamps[offset + 2];
                }

                this.timestampReadBuffer.unmap();

                console.log("[ExcludedVolumeGPU] GPU stage timings:", {
                    besselGpu:
                        `${(Number(besselNanoseconds) / 1e6).toFixed(2)} ms`,

                    accumulationGpu:
                        `${(Number(accumulationNanoseconds) / 1e6).toFixed(2)} ms`,

                    combinedGpu:
                        `${(Number(besselNanoseconds + accumulationNanoseconds) / 1e6).toFixed(2)} ms`,
                });
            }

            t = performance.now();

            await readBuffer.mapAsync(GPUMapMode.READ);

            timings.gpuAndReadback =
                performance.now() - t;

            t = performance.now();

            result.set(
                new Float32Array(readBuffer.getMappedRange())
            );

            readBuffer.unmap();

            timings.resultCopy =
                performance.now() - t;

        } finally {

            for (const buffer of transientBuffers) {
                buffer.destroy();
            }

            radialBuffer?.destroy();
            volumeBuffer?.destroy();
            volumeCoefficientBuffer?.destroy();
            harmonicBuffer?.destroy();
            atomIndexBuffer?.destroy();
            outputBuffer?.destroy();
            readBuffer?.destroy();
            this.timestampQuerySet?.destroy();
            this.timestampResolveBuffer?.destroy();
            this.timestampReadBuffer?.destroy();

            this.timestampQuerySet = undefined;
            this.timestampResolveBuffer = undefined;
            this.timestampReadBuffer = undefined;
        }

        console.log("[ExcludedVolumeGPU] Timing breakdown:");

        console.table({
            ...Object.fromEntries(
                Object.entries(timings).map(([key, value]) => [
                    key,
                    `${value.toFixed(2)} ms`
                ])
            ),
            totalElapsed:
                `${(performance.now() - startTime).toFixed(2)} ms`
        });

        return result;
    }
}
