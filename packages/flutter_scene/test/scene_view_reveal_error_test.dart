// A SceneView whose resources loaded can still fail before its first frame,
// most often in the warm-up (a device that refuses a render target). The view
// has to hand that error to the app instead of losing it. GPU-gated.

import 'package:flutter/widgets.dart';
import 'package:flutter_scene/scene.dart';
import 'package:flutter_test/flutter_test.dart';

import 'support/gpu_available.dart';

/// Throws from the scene's update, which the warm-up frames run, while [fail].
class _FailingComponent extends Component {
  bool fail = true;
  int failures = 0;

  @override
  void update(double deltaSeconds) {
    if (!fail) return;
    failures++;
    throw StateError('no render target');
  }
}

Widget _sized(Widget child) => Directionality(
  textDirection: TextDirection.ltr,
  child: Center(child: SizedBox(width: 64, height: 64, child: child)),
);

/// Pumps in real time until [done], as the warm-up awaits the raster thread.
Future<void> _pumpUntil(WidgetTester tester, bool Function() done) async {
  for (var i = 0; i < 200 && !done(); i++) {
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 10)),
    );
    await tester.pump(const Duration(milliseconds: 16));
  }
}

bool _revealed(WidgetTester tester) => find
    .descendant(of: find.byType(SceneView), matching: find.byType(Listener))
    .evaluate()
    .isNotEmpty;

void main() {
  final hasGpu = gpuAvailable();

  Future<(Scene, _FailingComponent)> failingScene(WidgetTester tester) async {
    await tester.runAsync(Scene.initializeStaticResources);
    final component = _FailingComponent();
    final scene = Scene()..root.add(Node()..addComponent(component));
    addTearDown(scene.dispose);
    return (scene, component);
  }

  testWidgets('onError gets a failed warm-up once, with its stack', (
    tester,
  ) async {
    final (scene, _) = await failingScene(tester);
    final errors = <(Object, StackTrace)>[];
    await tester.pumpWidget(
      _sized(
        SceneView(
          scene,
          camera: PerspectiveCamera(),
          warmUp: true,
          loadingBuilder: (_, _) => const Text('loading'),
          onError: (error, stack) => errors.add((error, stack)),
        ),
      ),
    );
    await _pumpUntil(tester, () => errors.isNotEmpty);
    await tester.pump(const Duration(seconds: 1));

    expect(errors, hasLength(1));
    expect('${errors.single.$1}', contains('no render target'));
    expect('${errors.single.$2}', contains('_FailingComponent.update'));
    expect(_revealed(tester), isFalse);
    expect(find.text('loading'), findsOneWidget);
    // Handed to the app, not reported.
    expect(tester.takeException(), isNull);
  }, skip: !hasGpu);

  testWidgets('errorBuilder shows a failed warm-up and retry recovers', (
    tester,
  ) async {
    final (scene, component) = await failingScene(tester);
    VoidCallback? retry;
    await tester.pumpWidget(
      _sized(
        SceneView(
          scene,
          camera: PerspectiveCamera(),
          warmUp: true,
          loadingBuilder: (_, _) => const Text('loading'),
          errorBuilder: (context, error, onRetry) {
            retry = onRetry;
            return Text('failed: $error');
          },
        ),
      ),
    );
    await _pumpUntil(tester, () => retry != null);
    expect(find.textContaining('no render target'), findsOneWidget);
    expect(tester.takeException(), isNull);

    component.fail = false;
    retry!();
    await tester.pump();
    expect(find.text('loading'), findsOneWidget);
    await _pumpUntil(tester, () => _revealed(tester));
    expect(_revealed(tester), isTrue);
    expect(tester.takeException(), isNull);
  }, skip: !hasGpu);

  testWidgets('without a handler a failed warm-up is reported', (tester) async {
    final (scene, _) = await failingScene(tester);
    FlutterErrorDetails? details;
    final previous = FlutterError.onError;
    FlutterError.onError = (d) => details = d;
    try {
      await tester.pumpWidget(
        _sized(
          SceneView(
            scene,
            camera: PerspectiveCamera(),
            warmUp: true,
            loadingBuilder: (_, _) => const Text('loading'),
          ),
        ),
      );
      await _pumpUntil(tester, () => details != null);
    } finally {
      FlutterError.onError = previous;
    }
    expect(details?.exception, isA<StateError>());
    expect(details?.library, 'flutter_scene');
    expect(find.text('loading'), findsOneWidget);
  }, skip: !hasGpu);

  testWidgets('a failure after the view is gone does not reach the app', (
    tester,
  ) async {
    final (scene, component) = await failingScene(tester);
    final errors = <Object>[];
    // Asked for once for the pending loads, then once for the warm-up.
    var asked = 0;
    await tester.pumpWidget(
      _sized(
        SceneView(
          scene,
          viewsBuilder: (_) {
            asked++;
            return [RenderView(camera: PerspectiveCamera())];
          },
          warmUp: true,
          onError: (error, _) => errors.add(error),
        ),
      ),
    );
    await _pumpUntil(tester, () => asked == 2);
    expect(component.failures, 0);
    await tester.pumpWidget(_sized(const SizedBox()));
    await _pumpUntil(tester, () => component.failures > 0);
    await tester.pump();
    expect(component.failures, 1);
    expect(errors, isEmpty);
    expect(tester.takeException(), isNull);
  }, skip: !hasGpu);

  testWidgets('onError gets a failed static load', (tester) async {
    await tester.runAsync(Scene.initializeStaticResources);
    final scene = Scene();
    addTearDown(scene.dispose);
    Scene.debugFailNextStaticResourcesLoad(StateError('offline'));
    addTearDown(() => tester.runAsync(Scene.initializeStaticResources));
    final errors = <Object>[];
    await tester.pumpWidget(
      _sized(
        SceneView(
          scene,
          camera: PerspectiveCamera(),
          loadingBuilder: (_, _) => const Text('loading'),
          onError: (error, _) => errors.add(error),
        ),
      ),
    );
    await tester.pump();
    expect('${errors.single}', contains('offline'));
    expect(tester.takeException(), isNull);
  }, skip: !hasGpu);
}
