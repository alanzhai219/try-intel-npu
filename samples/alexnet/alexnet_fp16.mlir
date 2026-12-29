// Full AlexNet FP16 topology in Intel NPU IE MLIR dialect.
// Note: Constant weights use small uniform values (0.01) for standalone compilation
// & performance benchmarking without external weight files.
module @AlexNetFP16 {
  IE.CNNNetwork entryPoint : @main inputsInfo : {
    DataInfo "input" : tensor<1x3x224x224xf16>
  } outputsInfo : {
    DataInfo "prob" : tensor<1x1000xf16>
  }

  func.func @main(%input: tensor<1x3x224x224xf16>) -> tensor<1x1000xf16> {
    // --- Stage 1: Conv1 (11x11, s=4, p=2) -> ReLU -> MaxPool (3x3, s=2) ---
    %w1 = const.Declare tensor<64x3x11x11xf16> = dense<1.000000e-02> : tensor<64x3x11x11xf16>
    %c1 = IE.Convolution(%input, %w1) {
      dilations = [1, 1],
      pads_begin = [2, 2],
      pads_end = [2, 2],
      strides = [4, 4]
    } : tensor<1x3x224x224xf16>, tensor<64x3x11x11xf16> -> tensor<1x64x55x55xf16>
    %r1 = IE.ReLU(%c1) : tensor<1x64x55x55xf16> -> tensor<1x64x55x55xf16>
    %p1 = IE.MaxPool(%r1) {
      kernel_size = [3, 3],
      pads_begin = [0, 0],
      pads_end = [0, 0],
      rounding_type = #IE.rounding_type<FLOOR>,
      strides = [2, 2]
    } : tensor<1x64x55x55xf16> -> tensor<1x64x27x27xf16>

    // --- Stage 2: Conv2 (5x5, s=1, p=2) -> ReLU -> MaxPool (3x3, s=2) ---
    %w2 = const.Declare tensor<192x64x5x5xf16> = dense<1.000000e-02> : tensor<192x64x5x5xf16>
    %c2 = IE.Convolution(%p1, %w2) {
      dilations = [1, 1],
      pads_begin = [2, 2],
      pads_end = [2, 2],
      strides = [1, 1]
    } : tensor<1x64x27x27xf16>, tensor<192x64x5x5xf16> -> tensor<1x192x27x27xf16>
    %r2 = IE.ReLU(%c2) : tensor<1x192x27x27xf16> -> tensor<1x192x27x27xf16>
    %p2 = IE.MaxPool(%r2) {
      kernel_size = [3, 3],
      pads_begin = [0, 0],
      pads_end = [0, 0],
      rounding_type = #IE.rounding_type<FLOOR>,
      strides = [2, 2]
    } : tensor<1x192x27x27xf16> -> tensor<1x192x13x13xf16>

    // --- Stage 3: Conv3 -> ReLU -> Conv4 -> ReLU -> Conv5 -> ReLU -> MaxPool ---
    %w3 = const.Declare tensor<384x192x3x3xf16> = dense<1.000000e-02> : tensor<384x192x3x3xf16>
    %c3 = IE.Convolution(%p2, %w3) {
      dilations = [1, 1],
      pads_begin = [1, 1],
      pads_end = [1, 1],
      strides = [1, 1]
    } : tensor<1x192x13x13xf16>, tensor<384x192x3x3xf16> -> tensor<1x384x13x13xf16>
    %r3 = IE.ReLU(%c3) : tensor<1x384x13x13xf16> -> tensor<1x384x13x13xf16>

    %w4 = const.Declare tensor<256x384x3x3xf16> = dense<1.000000e-02> : tensor<256x384x3x3xf16>
    %c4 = IE.Convolution(%r3, %w4) {
      dilations = [1, 1],
      pads_begin = [1, 1],
      pads_end = [1, 1],
      strides = [1, 1]
    } : tensor<1x384x13x13xf16>, tensor<256x384x3x3xf16> -> tensor<1x256x13x13xf16>
    %r4 = IE.ReLU(%c4) : tensor<1x256x13x13xf16> -> tensor<1x256x13x13xf16>

    %w5 = const.Declare tensor<256x256x3x3xf16> = dense<1.000000e-02> : tensor<256x256x3x3xf16>
    %c5 = IE.Convolution(%r4, %w5) {
      dilations = [1, 1],
      pads_begin = [1, 1],
      pads_end = [1, 1],
      strides = [1, 1]
    } : tensor<1x256x13x13xf16>, tensor<256x256x3x3xf16> -> tensor<1x256x13x13xf16>
    %r5 = IE.ReLU(%c5) : tensor<1x256x13x13xf16> -> tensor<1x256x13x13xf16>

    %p3 = IE.MaxPool(%r5) {
      kernel_size = [3, 3],
      pads_begin = [0, 0],
      pads_end = [0, 0],
      rounding_type = #IE.rounding_type<FLOOR>,
      strides = [2, 2]
    } : tensor<1x256x13x13xf16> -> tensor<1x256x6x6xf16>

    // --- Stage 4: Flatten -> FC6 -> ReLU -> FC7 -> ReLU -> FC8 -> SoftMax ---
    %flat = IE.Reshape(%p3) {
      shape_value = [1, 9216]
    } : tensor<1x256x6x6xf16> -> tensor<1x9216xf16>

    %w6 = const.Declare tensor<4096x9216xf16> = dense<1.000000e-03> : tensor<4096x9216xf16>
    %fc6 = IE.MatMul(%flat, %w6) {
      transpose_a = false,
      transpose_b = true
    } : tensor<1x9216xf16>, tensor<4096x9216xf16> -> tensor<1x4096xf16>
    %r6 = IE.ReLU(%fc6) : tensor<1x4096xf16> -> tensor<1x4096xf16>

    %w7 = const.Declare tensor<4096x4096xf16> = dense<1.000000e-03> : tensor<4096x4096xf16>
    %fc7 = IE.MatMul(%r6, %w7) {
      transpose_a = false,
      transpose_b = true
    } : tensor<1x4096xf16>, tensor<4096x4096xf16> -> tensor<1x4096xf16>
    %r7 = IE.ReLU(%fc7) : tensor<1x4096xf16> -> tensor<1x4096xf16>

    %w8 = const.Declare tensor<1000x4096xf16> = dense<1.000000e-03> : tensor<1000x4096xf16>
    %fc8 = IE.MatMul(%r7, %w8) {
      transpose_a = false,
      transpose_b = true
    } : tensor<1x4096xf16>, tensor<1000x4096xf16> -> tensor<1x1000xf16>

    %prob = IE.SoftMax(%fc8) {
      axisInd = 1 : i64
    } : tensor<1x1000xf16> -> tensor<1x1000xf16>

    return %prob : tensor<1x1000xf16>
  }
}
