# 0007: Render loaded scenes before the ECS exists

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

The roadmap put input, the ECS, the importers, PBR and scripting after the frame graph, in that order. So the engine would render nothing but a triangle until five more designs were implemented. The flow `ARCHITECTURE.md` sets out has importers produce a scene model, which is spawned into the ECS. Extraction then copies what the renderer needs into an immutable render snapshot. The renderer can't draw a scene until the ECS and extraction exist.

The frame graph's last two slices, `graph-queues` and `graph-aliasing`, are optimisations. They spread work across queues, and share memory between transient resources. Both are tuned against the example techniques' GPU times and memory, which need real scenes to measure. The frame graph already does everything a scene viewer needs: raster passes with depth, transient and persistent textures, imports and uploads, push data with buffer addresses, heap indices for textures, fullscreen passes, and timings.

Loading and viewing a glTF scene is a milestone that gives the engine real content much sooner, and gives the frame graph's remaining work something to tune against. The risk is a renderer built around a scene model that the ECS later replaces.

## Decision

We load and render scenes before the ECS exists. The importers come next (`0004-importers`), then scene rendering (`0005-scene-rendering`). `graph-queues` and `graph-aliasing` are deferred until there are scenes to tune them against.

The renderer reads only the render snapshot, the type extraction will produce. Until the ECS exists, the snapshot is built directly from the scene model, an interim dependency `ARCHITECTURE.md` draws as a dotted arrow from the scene model to the renderer. When `0008-ecs` adds extraction, extraction replaces the code that builds the snapshot, and the renderer doesn't change. The scene model doesn't depend on the renderer, and the renderer doesn't depend on the scene model, only on the snapshot.

## Consequences

- A loaded scene can be viewed after two designs, rather than five.
- The snapshot's shape is designed in `0005-scene-rendering`, before the ECS exists to produce it. `0008-ecs` must produce that shape, or revise it. Since the renderer depends only on the snapshot, a revision changes the renderer's input, not how it renders.
- The scene is static: the snapshot is built once when the scene loads. Animation, and anything else that changes the scene over time, waits for the ECS.
- The viewer needs a camera it can move before `0007-input` designs input. `0005-scene-rendering` provides minimal controls, recorded as interim, which `0007-input` replaces.
- The frame graph runs every pass on the graphics queue, with transient resources unaliased, until its last slices resume.
- Revisit this if the snapshot can't be built from the scene model without knowing about the ECS, or if the ECS's design needs the renderer's input to change in a way the snapshot can't absorb.
