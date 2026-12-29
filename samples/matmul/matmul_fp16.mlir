module @MatMulDirect {
  IE.CNNNetwork entryPoint : @main inputsInfo : {
    DataInfo "A" : tensor<1x64x64xf16>
    DataInfo "B" : tensor<1x64x64xf16>
  } outputsInfo : {
    DataInfo "C" : tensor<1x64x64xf16>
  }

  func.func @main(%arg0: tensor<1x64x64xf16>, %arg1: tensor<1x64x64xf16>) -> tensor<1x64x64xf16> {
    %0 = IE.MatMul(%arg0, %arg1) {
      transpose_a = false,
      transpose_b = false
    } : tensor<1x64x64xf16>, tensor<1x64x64xf16> -> tensor<1x64x64xf16>
    return %0 : tensor<1x64x64xf16>
  }
}
