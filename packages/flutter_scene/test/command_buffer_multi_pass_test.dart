// A submitted command buffer holding two or more render passes (the render
// graph's shared frame buffer, the sky bake's equirect mip chain) used to
// crash `flutter_tester`'s built-in Vulkan on its GPU worker thread. The
// Impeller backend now gives each extra pass its own Flutter GPU command
// buffer when it runs under `flutter test` (see `splitRenderPasses`). Each case
// would segfault the whole test process without that.
@TestOn('vm')
library;

// ignore_for_file: avoid_dynamic_calls, implementation_imports

import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_scene/scene.dart';
import 'package:flutter_scene_core/src/gpu/impeller/impeller_backend.dart'
    show ImpellerCommandBuffer, ImpellerGpuContext, splitRenderPasses;
import 'package:flutter_test/flutter_test.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene_world_3d/src/scene_encoder.dart' show resolvePipeline;
import 'package:scene_world_3d/src/render/uniform_slots.dart';
import 'package:vector_math/vector_math.dart';

import 'support/gpu_available.dart';

const _size = 8;

/// The colour the source texture is filled with: every copy in a chain has to
/// carry it to the end, so a pass that ran too early (or never) shows.
final _color = Vector4(0.2, 0.8, 0.4, 1.0);
const _expected = <int>[51, 204, 102, 255];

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

gpu.RenderTarget _rt(gpu.Texture t, {Vector4? clear}) =>
    gpu.RenderTarget.singleColor(
      gpu.ColorAttachment(texture: t, clearValue: clear ?? Vector4.zero()),
    );

/// Submits [cb], waits for its completion callback and returns the status the
/// callback reported (exactly one callback is expected). Gives the engine's
/// completion thread time to crash if it is going to.
Future<gpu.CompletionStatus> _submit(
  gpu.CommandBuffer cb, {
  Stopwatch? elapsed,
}) async {
  final done = Completer<gpu.CompletionStatus>();
  var calls = 0;
  cb.submit(
    completionCallback: (status) {
      calls++;
      elapsed?.stop();
      if (!done.isCompleted) done.complete(status);
    },
  );
  final status = await done.future.timeout(const Duration(seconds: 20));
  await Future<void>.delayed(const Duration(milliseconds: 300));
  expect(calls, 1, reason: 'the completion callback fires exactly once');
  return status;
}

/// A texture of one [_color], made in its own command buffer so it is
/// finished before the case under test records anything.
Future<gpu.Texture> _filled() async {
  final t = _tex(_size);
  final cb = gpu.gpuContext.createCommandBuffer();
  cb.createRenderPass(_rt(t, clear: _color));
  expect(await _submit(cb), gpu.CompletionStatus.successful);
  return t;
}

Future<Uint8List> _pixels(gpu.Texture t) async {
  final image = t.asImage();
  final bytes = (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
  image.dispose();
  return bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes);
}

/// Every pixel of [t] is [_expected] (within one step of rounding).
Future<void> _expectFilled(gpu.Texture t, String what) async {
  final p = await _pixels(t);
  expect(p.length, _size * _size * 4);
  for (var i = 0; i < p.length; i += 4) {
    for (var c = 0; c < 4; c++) {
      if ((p[i + c] - _expected[c]).abs() > 1) {
        fail(
          '$what: pixel ${i ~/ 4} is ${p.sublist(i, i + 4)}, '
          'expected $_expected',
        );
      }
    }
  }
}

void _drawCopy(
  gpu.RenderPass pass,
  gpu.Texture source,
  gpu.BufferView quad, {
  int repeat = 1,
}) {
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
  for (var i = 0; i < repeat; i++) {
    pass.draw(6);
  }
}

/// An [ImpellerCommandBuffer] over real Flutter GPU command buffers, with the
/// factory the backend hands it counted: [extra] holds every raw buffer the
/// factory made after [first], in creation order. (`fg.CommandBuffer` is a
/// `base class` with a private constructor, so a fake cannot stand in for it.)
class _Counted {
  _Counted({required bool split}) {
    final raw = (gpu.gpuContext as ImpellerGpuContext).raw;
    first = raw.createCommandBuffer();
    cb = ImpellerCommandBuffer(
      first,
      newRawCommandBuffer: () {
        final fresh = raw.createCommandBuffer();
        extra.add(fresh);
        return fresh;
      },
      split: split,
    );
  }

  late final dynamic first;
  late final ImpellerCommandBuffer cb;
  final List<dynamic> extra = [];

  List<dynamic> get all => [first, ...extra];
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  if (!gpuAvailable()) {
    test('command buffer multi pass (GPU)', () {}, skip: _noGpu);
    return;
  }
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

  test('T-SF2b-1 one pass, draw', () async {
    final src = await _filled(), a = _tex(_size);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(_rt(a)), src, quad);
    expect(await _submit(cb), gpu.CompletionStatus.successful);
    await _expectFilled(a, 'a');
  });
  test('T-SF2b-2 two passes, clear only, separate targets', () async {
    final a = _tex(_size), b = _tex(_size);
    final cb = gpu.gpuContext.createCommandBuffer();
    cb.createRenderPass(_rt(a, clear: _color));
    cb.createRenderPass(_rt(b, clear: _color));
    expect(await _submit(cb), gpu.CompletionStatus.successful);
    await _expectFilled(a, 'a');
    await _expectFilled(b, 'b');
  });
  test('T-SF2b-3 two passes, draw, independent', () async {
    final src = await _filled(), a = _tex(_size), b = _tex(_size);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(_rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(_rt(b)), src, quad);
    expect(await _submit(cb), gpu.CompletionStatus.successful);
    await _expectFilled(a, 'a');
    await _expectFilled(b, 'b');
  });
  test('T-SF2b-4 two passes, second samples first output', () async {
    final src = await _filled(), a = _tex(_size), b = _tex(_size);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(_rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(_rt(b)), a, quad);
    expect(await _submit(cb), gpu.CompletionStatus.successful);
    await _expectFilled(a, 'a');
    await _expectFilled(b, 'b');
  });
  test('T-SF2b-5 three chained passes sharing one command buffer', () async {
    final src = await _filled();
    final a = _tex(_size), b = _tex(_size), c = _tex(_size);
    final cb = gpu.gpuContext.createCommandBuffer();
    _drawCopy(cb.createRenderPass(_rt(a)), src, quad);
    _drawCopy(cb.createRenderPass(_rt(b)), a, quad);
    _drawCopy(cb.createRenderPass(_rt(c)), b, quad);
    expect(await _submit(cb), gpu.CompletionStatus.successful);
    await _expectFilled(a, 'a');
    await _expectFilled(b, 'b');
    await _expectFilled(c, 'c');
  });

  group('ImpellerCommandBuffer over counted raw buffers', () {
    test(
      'T-SF2b-6 split on: one raw buffer per pass, submitted in order',
      () async {
        final src = await _filled();
        final a = _tex(_size), b = _tex(_size), c = _tex(_size);
        final k = _Counted(split: true);
        expect(identical(k.cb.raw, k.first), isTrue);
        _drawCopy(k.cb.createRenderPass(_rt(a)), src, quad);
        expect(
          k.extra,
          isEmpty,
          reason: 'the first pass stays on the first buffer',
        );
        _drawCopy(k.cb.createRenderPass(_rt(b)), a, quad);
        _drawCopy(k.cb.createRenderPass(_rt(c)), b, quad);
        expect(k.extra, hasLength(2));
        expect(identical(k.cb.raw, k.extra.last), isTrue);
        expect([for (final r in k.all) r.submitted], everyElement(isFalse));
        expect(await _submit(k.cb), gpu.CompletionStatus.successful);
        expect([for (final r in k.all) r.submitted], everyElement(isTrue));
        // The chain only reaches `c` if the buffers ran in recording order.
        await _expectFilled(a, 'a');
        await _expectFilled(b, 'b');
        await _expectFilled(c, 'c');
      },
    );

    test('T-SF2b-7 split on, one pass: no extra buffer', () async {
      final src = await _filled(), a = _tex(_size);
      final k = _Counted(split: true);
      _drawCopy(k.cb.createRenderPass(_rt(a)), src, quad);
      expect(await _submit(k.cb), gpu.CompletionStatus.successful);
      expect(k.extra, isEmpty);
      expect(k.first.submitted, isTrue);
      await _expectFilled(a, 'a');
    });

    test(
      'T-SF2b-8 split off (production path): one list, one buffer',
      () async {
        final src = await _filled();
        final a = _tex(_size), b = _tex(_size), c = _tex(_size);
        final k = _Counted(split: false);
        // Recording alone is safe; submitting two passes in one buffer is what
        // crashes flutter_tester, so the multi-pass half stays unsubmitted.
        _drawCopy(k.cb.createRenderPass(_rt(a)), src, quad);
        _drawCopy(k.cb.createRenderPass(_rt(b)), a, quad);
        _drawCopy(k.cb.createRenderPass(_rt(c)), b, quad);
        expect(k.extra, isEmpty, reason: 'no new raw command buffers');
        expect(identical(k.cb.raw, k.first), isTrue);
        expect(k.first.submitted, isFalse);
        // The single-pass half does go through submit(): one buffer, completed.
        final single = _Counted(split: false);
        final d = _tex(_size);
        _drawCopy(single.cb.createRenderPass(_rt(d)), src, quad);
        expect(await _submit(single.cb), gpu.CompletionStatus.successful);
        expect(single.extra, isEmpty);
        expect(single.first.submitted, isTrue);
        await _expectFilled(d, 'd');
      },
    );

    test(
      'T-SF2b-9 the completion callback waits for the last buffer',
      () async {
        // Heavy work in the last pass only: a callback that fired when the
        // first (trivial) buffer finished would arrive long before the last one
        // does. Timing-based, so it can only miss, never fail a correct build.
        const big = 1024;
        final src = _tex(big), mid = _tex(big), out = _tex(big);
        Future<int> chain({required bool split, required int repeat}) async {
          final k = _Counted(split: split);
          _drawCopy(k.cb.createRenderPass(_rt(mid)), src, quad);
          _drawCopy(k.cb.createRenderPass(_rt(out)), mid, quad, repeat: repeat);
          final sw = Stopwatch()..start();
          expect(
            await _submit(k.cb, elapsed: sw),
            gpu.CompletionStatus.successful,
          );
          return sw.elapsedMilliseconds;
        }

        // Calibration: the heavy pass alone.
        final alone = _Counted(split: false);
        _drawCopy(alone.cb.createRenderPass(_rt(out)), src, quad, repeat: 300);
        final sw = Stopwatch()..start();
        await _submit(alone.cb, elapsed: sw);
        final heavy = sw.elapsedMilliseconds;
        final chained = await chain(split: true, repeat: 300);
        expect(
          chained,
          greaterThanOrEqualTo(heavy ~/ 2),
          reason:
              'callback came after $chained ms; the last buffer alone takes '
              '$heavy ms',
        );
      },
    );

    test('splitRenderPasses is on under flutter test unless forced off', () {
      // The default constructor argument: `flutter test` sets FLUTTER_TEST.
      expect(splitRenderPasses, isTrue);
    });
  });
}

const _noGpu = 'Requires a GPU device: --enable-impeller --enable-flutter-gpu.';
