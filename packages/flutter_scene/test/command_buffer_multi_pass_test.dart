// A submitted command buffer holding two or more render passes (the render
// graph's shared frame buffer, the sky bake's equirect mip chain) used to
// crash `flutter_tester`'s built-in Vulkan on its GPU worker thread. The
// Impeller backend now gives each extra pass its own Flutter GPU command
// buffer when it runs under `flutter test` (see `splitRenderPasses`). Each case
// would segfault the whole test process without that.
@TestOn('vm')
library;

import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_world_3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene_world_3d/src/render/uniform_slots.dart';
import 'package:vector_math/vector_math.dart';

gpu.Texture _tex(
  int n, {
  gpu.PixelFormat format = gpu.PixelFormat.r8g8b8a8UNormInt,
}) => gpu.gpuContext.createTexture(
  gpu.StorageMode.devicePrivate,
  n,
  n,
  format: format,
  enableRenderTargetUsage: true,
  enableShaderReadUsage: true,
);

Future<void> _submit(gpu.CommandBuffer cb) async {
  final done = Completer<void>();
  cb.submit(completionCallback: (_) => done.complete());
  await done.future.timeout(const Duration(seconds: 20));
  // Give the engine's completion thread time to crash if it is going to.
  await Future<void>.delayed(const Duration(milliseconds: 300));
}

void _drawCopy(gpu.RenderPass pass, gpu.Texture source, gpu.BufferView quad) {
  final v = baseShaderLibrary['FullscreenVertex']!;
  final f = baseShaderLibrary['CopyFragment']!;
  pass.bindPipeline(resolvePipeline(v, f));
  pass.setColorBlendEnable(false);
  pass.setCullMode(gpu.CullMode.none);
  pass.setPrimitiveType(gpu.PrimitiveType.triangle);
  pass.bindVertexBuffer(quad, slot: 0);
  pass.bindTexture(
    f.cachedUniformSlot('source_texture'),
    source,
    sampler: gpu.SamplerOptions(),
  );
  pass.draw(6);
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  late gpu.BufferView quad;
  setUpAll(() async {
    await Scene.initializeStaticResources();
    final buf = gpu.gpuContext.createDeviceBufferWithCopy(
      ByteData.sublistView(
        Float32List.fromList(<double>[
          -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, //
          -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, //
        ]),
      ),
    );
    quad = gpu.BufferView(buf, offsetInBytes: 0, lengthInBytes: 48);
  });

  gpu.RenderTarget rt(gpu.Texture t) => gpu.RenderTarget.singleColor(
    gpu.ColorAttachment(texture: t, clearValue: Vector4.zero()),
  );

  test('T-SF2b-1 one pass, draw', () async {
    final src = _tex(8), a = _tex(8);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(rt(a)), src, quad);
    await _submit(cb);
  });
  test('T-SF2b-2 two passes, clear only, separate targets', () async {
    final a = _tex(8), b = _tex(8);
    final cb = gpu.gpuContext.createCommandBuffer();
    cb.createRenderPass(rt(a));
    cb.createRenderPass(rt(b));
    await _submit(cb);
  });
  test('T-SF2b-3 two passes, draw, independent', () async {
    final src = _tex(8), a = _tex(8), b = _tex(8);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(rt(b)), src, quad);
    await _submit(cb);
  });
  test('T-SF2b-4 two passes, second samples first output', () async {
    final src = _tex(8), a = _tex(8), b = _tex(8);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(rt(b)), a, quad);
    await _submit(cb);
  });
  test('T-SF2b-5 three chained passes sharing one command buffer', () async {
    final src = _tex(8), a = _tex(8), b = _tex(8), c = _tex(8);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(rt(b)), a, quad);
    _drawCopy(cb.createRenderPass(rt(c)), b, quad);
    await _submit(cb);
  });
}
