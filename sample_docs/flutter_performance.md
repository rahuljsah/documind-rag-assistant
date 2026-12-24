# Flutter Performance Checklist

To keep Flutter apps running smoothly at 60 or 120 FPS, avoid expensive work inside the `build()` method and mark immutable widgets with `const` constructors. Prefer `ListView.builder` for long scrolling collections so offscreen items are lazily materialized.

When managing animations or custom drawings, isolate repaints using `RepaintBoundary` and implement `shouldRepaint` accurately on `CustomPainter` subclasses. Always profile on a physical device in `--profile` mode rather than drawing conclusions from debug builds.
