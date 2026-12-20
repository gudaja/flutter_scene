// Covers the frame binding sets of lean materials: one set per shader and
// block content in an epoch, the per-shader latch, the completed-submission
// guard, and the counters. No GPU work; `create` returns a fake set.

import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:scene3d/src/render/frame_transients.dart';
import 'package:scene3d/src/render/frame_uniform_sets.dart';
import 'package:scene3d/src/render/render_stats.dart';
import 'package:scene_core/src/gpu/gpu.dart' as gpu;

final class _FakeSet extends gpu.BindingSet {}

/// A shader stand-in: the sets key on its identity only.
final class _Shader {}

Uint32List _words(
  int seed, {
  int length = 8,
  int? lastDiffers,
  int? firstDiffers,
}) {
  final words = Uint32List(length);
  for (var i = 0; i < length; i++) {
    words[i] = seed;
  }
  if (lastDiffers != null) words[length - 1] = lastDiffers;
  if (firstDiffers != null) words[0] = firstDiffers;
  return words;
}

/// Calls `resolve` and counts the `create` calls it makes.
final class _Harness {
  int creates = 0;

  gpu.BindingSet? resolve(
    Object shader,
    Uint32List words, {
    bool keepAlive = true,
    int completed = 1,
  }) => FrameUniformSets.resolve(
    shader,
    words,
    keepAlive: keepAlive,
    completed: completed,
    create: () {
      creates++;
      return _FakeSet();
    },
  );
}

void main() {
  late _Harness h;
  late _Shader shaderA;
  late _Shader shaderB;

  setUp(() {
    FrameUniformSets.debugReset();
    activeRenderCounters.reset();
    h = _Harness();
    shaderA = _Shader();
    shaderB = _Shader();
  });

  test(
    'T-OPT12b-F1 · the same shader, keepAlive and words in an epoch give one set',
    () {
      final first = h.resolve(shaderA, _words(7));
      final again = h.resolve(shaderA, _words(7));
      expect(first, isNotNull);
      expect(identical(first, again), isTrue);
      expect(h.creates, 1);
      expect(activeRenderCounters.setCreates, 1);
    },
  );

  test(
    'T-OPT12b-F2 · words that differ only in the last or only in the first position give separate sets',
    () {
      final base = h.resolve(shaderA, _words(7));
      final lastOnly = h.resolve(shaderA, _words(7, lastDiffers: 8));
      final firstOnly = h.resolve(shaderA, _words(7, firstDiffers: 8));
      expect(identical(base, lastOnly), isFalse);
      expect(identical(base, firstOnly), isFalse);
      expect(identical(lastOnly, firstOnly), isFalse);
      expect(h.creates, 3);
      // The stored copy is not the caller's scratch: mutating the scratch
      // after the call does not change what the set answers to.
      final scratch = _words(7);
      final kept = h.resolve(shaderB, scratch);
      scratch[3] = 99;
      expect(identical(h.resolve(shaderB, _words(7)), kept), isTrue);
    },
  );

  test(
    'T-OPT12b-F3 · two shaders with equal words, and keepAlive on and off with equal words, give separate sets',
    () {
      final a = h.resolve(shaderA, _words(7));
      final b = h.resolve(shaderB, _words(7));
      expect(identical(a, b), isFalse);
      final withKeepAlive = h.resolve(shaderA, _words(9));
      final without = h.resolve(shaderA, _words(9), keepAlive: false);
      expect(identical(withKeepAlive, without), isFalse);
      expect(h.creates, 4);
    },
  );

  test('T-OPT12b-F4 · after beginEpoch the same words are built again', () {
    final before = h.resolve(shaderA, _words(7));
    FrameUniformSets.beginEpoch();
    final after = h.resolve(shaderA, _words(7));
    expect(identical(before, after), isFalse);
    expect(h.creates, 2);
  });

  test(
    'T-OPT12b-F5 · a ninth content latches the shader for the epoch and the backoff, the other shaders keep their sets',
    () {
      for (var i = 0; i < FrameUniformSets.maxPerShader; i++) {
        expect(h.resolve(shaderA, _words(100 + i)), isNotNull);
      }
      expect(h.creates, FrameUniformSets.maxPerShader);
      // The ninth content: no set, no create.
      expect(h.resolve(shaderA, _words(999)), isNull);
      expect(h.creates, FrameUniformSets.maxPerShader);
      // Content one is in the table, yet the latch answers null for it too:
      // a block bound alone overrides the set in the same pipeline.
      expect(h.resolve(shaderA, _words(100)), isNull);
      // Another shader in the same epoch is untouched.
      expect(h.resolve(shaderB, _words(100)), isNotNull);
      final createsAfterLatch = h.creates;
      // The backoff: null and no create for backoffEpochs epochs.
      for (var e = 0; e < FrameUniformSets.backoffEpochs; e++) {
        FrameUniformSets.beginEpoch();
        expect(
          h.resolve(shaderA, _words(100)),
          isNull,
          reason: 'epoch +${e + 1}',
        );
      }
      expect(h.creates, createsAfterLatch);
      // The next epoch builds a set again.
      FrameUniformSets.beginEpoch();
      expect(h.resolve(shaderA, _words(100)), isNotNull);
      expect(h.creates, createsAfterLatch + 1);
    },
  );

  test(
    'T-OPT12b-F6 · with enabled false resolve returns null and builds nothing',
    () {
      FrameUniformSets.enabled = false;
      expect(h.resolve(shaderA, _words(7)), isNull);
      expect(h.creates, 0);
      expect(activeRenderCounters.setCreates, 0);
    },
  );

  test(
    'T-OPT12b-F7 · RenderCounters carries materialBinds, setBinds, setCreates',
    () {
      final a = RenderCounters()
        ..materialBinds = 5
        ..setBinds = 3
        ..setCreates = 2;
      final copy = RenderCounters()..copyFrom(a);
      expect([copy.materialBinds, copy.setBinds, copy.setCreates], [5, 3, 2]);
      final b = RenderCounters()
        ..materialBinds = 9
        ..setBinds = 4
        ..setCreates = 2;
      final delta = RenderCounters()..setDelta(a, b);
      expect(
        [delta.materialBinds, delta.setBinds, delta.setCreates],
        [4, 1, 0],
      );
      final json = a.toJson();
      expect(json['materialBinds'], 5);
      expect(json['setBinds'], 3);
      expect(json['setCreates'], 2);
      a.reset();
      expect([a.materialBinds, a.setBinds, a.setCreates], [0, 0, 0]);
    },
  );

  test(
    'T-OPT12b-F8 · another completed count drops the sets, the latch survives it',
    () {
      final before = h.resolve(shaderA, _words(7), completed: 5);
      expect(
        identical(h.resolve(shaderA, _words(7), completed: 5), before),
        isTrue,
      );
      final after = h.resolve(shaderA, _words(7), completed: 6);
      expect(identical(before, after), isFalse);
      expect(h.creates, 2);
      // Latch shader B, then change the completed count.
      for (var i = 0; i < FrameUniformSets.maxPerShader; i++) {
        h.resolve(shaderB, _words(200 + i), completed: 6);
      }
      expect(h.resolve(shaderB, _words(999), completed: 6), isNull);
      final created = h.creates;
      expect(h.resolve(shaderB, _words(200), completed: 7), isNull);
      expect(h.creates, created);
      // The sets of shader A were dropped by the same change.
      expect(
        identical(h.resolve(shaderA, _words(7), completed: 7), after),
        isFalse,
      );
    },
  );

  group('T-OPT12b-F9 · beginFrame of an arena starts an epoch', () {
    test('the native arena', () {
      final tracker = GpuSubmissionTracker();
      final arena = TransientArena(tracker, alignment: 256);
      final before = h.resolve(shaderA, _words(7));
      arena.beginFrame();
      final after = h.resolve(shaderA, _words(7));
      expect(identical(before, after), isFalse);
      expect(h.creates, 2);
    });

    test('the immediate pool of the web backends', () {
      final tracker = GpuSubmissionTracker();
      final pool = ImmediatePoolTransients(tracker);
      final before = h.resolve(shaderA, _words(7));
      pool.beginFrame();
      final after = h.resolve(shaderA, _words(7));
      expect(identical(before, after), isFalse);
      expect(h.creates, 2);
    });
  });
}
