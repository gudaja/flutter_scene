import 'dart:collection';
import 'dart:typed_data';

import 'package:meta/meta.dart' show visibleForTesting;
import 'package:scene_core/src/gpu/gpu.dart' as gpu;
import 'package:scene3d/src/render/render_stats.dart';

/// Frame binding sets for the uniform blocks of lean materials.
///
/// Binding a uniform block one by one makes the backend copy the block's
/// description on every draw. A binding set holds the resolved description, so
/// a draw that binds one avoids the copy. Drawn materials repeat the same
/// block content many times a frame, so this keeps one set per shader and
/// block content for the current epoch and hands it to every draw that packs
/// the same words.
///
/// An epoch is one arena frame ([beginEpoch]). A set lives in views of the
/// uniform arena, and the arena reuses a block once the GPU is done with it,
/// so the sets are also dropped whenever the completed submission count
/// changes.
abstract final class FrameUniformSets {
  /// Turns the sets off: [resolve] then returns null and the caller binds
  /// each block alone.
  static bool enabled = true;

  /// The binding set slot the frame sets use (the texture sets take 0 and 1).
  static const int slot = 2;

  /// The most distinct block contents kept per shader in one epoch. A shader
  /// that exceeds it is latched off, see [backoffEpochs].
  static const int maxPerShader = 8;

  /// How many epochs after the epoch that latched it a shader stays unbound
  /// by sets.
  static const int backoffEpochs = 120;

  static int _epoch = 0;
  // Bumped by every epoch start and every change of the completed count: the
  // sets of an older generation are dropped on first use.
  static int _generation = 0;
  static int _lastCompleted = -1;
  static final HashMap<Object, _ShaderSets> _byShader =
      HashMap<Object, _ShaderSets>(
        equals: identical,
        hashCode: identityHashCode,
      );

  /// Starts a new epoch: every set made so far is dropped on first use.
  /// Latches stay.
  static void beginEpoch() {
    _epoch++;
    _generation++;
  }

  /// The set for [shader] and the block [words] (the packed block, compared
  /// bit by bit), or null when the caller must bind the block alone.
  ///
  /// [keepAlive] says the set also carries the `FragmentKeepAlive` block.
  /// [completed] is the renderer's completed submission count. [create] builds
  /// the set; it runs once per shader and content in an epoch.
  ///
  /// Null means: the sets are off; or [shader] already holds [maxPerShader]
  /// contents and met a new one, which latches it. A latched shader gets null
  /// for the rest of the epoch, its contents already in the table included,
  /// because a block bound alone overrides the set in the same pipeline and
  /// only `clearBindings` removes the override. It then gets null, without
  /// calling [create], for [backoffEpochs] more epochs.
  static gpu.BindingSet? resolve(
    Object shader,
    Uint32List words, {
    required bool keepAlive,
    required int completed,
    required gpu.BindingSet Function() create,
  }) {
    if (!enabled) return null;
    if (completed != _lastCompleted) {
      _lastCompleted = completed;
      _generation++;
    }
    final sets = _byShader[shader] ??= _ShaderSets();
    final latchedAt = sets.latchedEpoch;
    if (latchedAt >= 0) {
      if (_epoch <= latchedAt + backoffEpochs) return null;
      sets.latchedEpoch = -1;
    }
    if (sets.generation != _generation) {
      sets.generation = _generation;
      sets.clear();
    }
    final found = sets.find(words, keepAlive);
    if (found != null) return found;
    if (sets.length >= maxPerShader) {
      sets.latchedEpoch = _epoch;
      return null;
    }
    final set = create();
    activeRenderCounters.setCreates++;
    sets.add(words, keepAlive, set);
    return set;
  }

  /// Forgets every set, latch and counter.
  @visibleForTesting
  static void debugReset() {
    enabled = true;
    _epoch = 0;
    _generation = 0;
    _lastCompleted = -1;
    _byShader.clear();
  }
}

/// The sets of one shader in the current generation.
final class _ShaderSets {
  int generation = -1;
  int latchedEpoch = -1;
  final List<Uint32List> _words = [];
  final List<bool> _keepAlive = [];
  final List<gpu.BindingSet> _sets = [];

  int get length => _sets.length;

  void clear() {
    _words.clear();
    _keepAlive.clear();
    _sets.clear();
  }

  gpu.BindingSet? find(Uint32List words, bool keepAlive) {
    final n = words.length;
    outer:
    for (var i = 0; i < _sets.length; i++) {
      if (_keepAlive[i] != keepAlive) continue;
      final own = _words[i];
      if (own.length != n) continue;
      for (var k = 0; k < n; k++) {
        if (own[k] != words[k]) continue outer;
      }
      return _sets[i];
    }
    return null;
  }

  void add(Uint32List words, bool keepAlive, gpu.BindingSet set) {
    _words.add(Uint32List.fromList(words));
    _keepAlive.add(keepAlive);
    _sets.add(set);
  }
}
