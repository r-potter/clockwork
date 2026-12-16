//! The scene technique's recorders (design 0005, "The technique"): the
//! depth prepass and the forward pass, which draw a prepared
//! [`SceneFrame`]. The technique's tone mapping pass is a fullscreen pass,
//! which the graph records itself.
//!
//! Each records its draws in the frame's order, setting render state only
//! when it changes, and binding an index buffer only when the mesh does.

use bytemuck::Zeroable;
use clockwork_frame_graph::{PassContext, RasterCommands, Recorders};
use clockwork_rhi::{
    Blend, ColourMask, ColourWrite, CompareOp, CullMode, DepthTest, FrontFace, IndexFormat,
    RenderState, RhiResult,
};

use crate::SceneFrame;
use crate::draws::DrawState;
use crate::gpu_frame::DrawPushData;
use crate::scene_frame::PreparedDraw;

/// The technique that draws scenes, in the assets directory.
pub const TECHNIQUE: &str = "techniques/scene.toml";

/// The technique that draws scenes tone mapped with AgX rather than PBR
/// Neutral, in the assets directory. It has the same passes as
/// [`TECHNIQUE`], so the same recorders draw it.
pub const AGX_TECHNIQUE: &str = "techniques/scene-agx.toml";

/// The depth prepass's test: reverse-Z's, keeping the nearest surface.
const PREPASS_DEPTH: DepthTest = DepthTest {
    compare: CompareOp::Greater,
    write: true,
};

/// The forward pass's test, which passes only for the surface the prepass
/// kept, or for blended surfaces in front of it, and writes nothing.
const FORWARD_DEPTH: DepthTest = DepthTest {
    compare: CompareOp::GreaterOrEqual,
    write: false,
};

/// The recorders of the scene technique's `depth` and `forward` passes.
pub fn recorders() -> Recorders<SceneFrame> {
    let mut recorders = Recorders::new();
    recorders.raster("depth", record_depth);
    recorders.raster("forward", record_forward);
    recorders
}

/// Records the depth prepass: the frame's opaque draws, with the `depth`
/// program, then its masked draws, with the `depth-masked` program, which
/// discards where they're cut out.
///
/// # Errors
///
/// None: it returns a result because every recorder does.
///
/// # Panics
///
/// Panics if `frame` hasn't been prepared.
fn record_depth(
    pass: &PassContext<'_>,
    frame: &SceneFrame,
    commands: &mut RasterCommands<'_>,
) -> RhiResult<()> {
    check_prepared(frame);
    let base = RenderState::default().depth(Some(PREPASS_DEPTH));
    // Draws are sorted by state, which orders masked draws last.
    let first_masked = frame.opaque.partition_point(|draw| !draw.state.masked);
    let (opaque, masked) = frame.opaque.split_at(first_masked);
    if !opaque.is_empty() {
        commands.bind_program(pass.program("depth"));
        draw_all(commands, base, opaque);
    }
    if !masked.is_empty() {
        commands.bind_program(pass.program("depth-masked"));
        draw_all(commands, base, masked);
    }
    Ok(())
}

/// Records the forward pass: the background, then the opaque and masked
/// draws, then the blended ones, furthest first, blended over what's
/// behind them.
///
/// The background is a fullscreen triangle at depth 0, the far plane,
/// which the forward pass's test keeps only where the prepass drew
/// nothing. It replaces the technique's clear colour, which is fixed, with
/// the snapshot's.
///
/// # Errors
///
/// None: it returns a result because every recorder does.
///
/// # Panics
///
/// Panics if `frame` hasn't been prepared.
fn record_forward(
    pass: &PassContext<'_>,
    frame: &SceneFrame,
    commands: &mut RasterCommands<'_>,
) -> RhiResult<()> {
    check_prepared(frame);
    let base = RenderState::default().depth(Some(FORWARD_DEPTH));

    commands.bind_program(pass.program("background"));
    commands.set_render_state(&base.cull(CullMode::None));
    let background = DrawPushData {
        frame: frame.constants,
        ..DrawPushData::zeroed()
    };
    commands.push_data(0, bytemuck::bytes_of(&background));
    commands.draw(3, 1);

    commands.bind_program(pass.program("forward"));
    draw_all(commands, base, &frame.opaque);
    let blended = base.colour(
        0,
        ColourWrite {
            blend: Some(Blend::ALPHA),
            mask: ColourMask::ALL,
        },
    );
    draw_all(commands, blended, &frame.blended);
    Ok(())
}

/// Panics if `frame` hasn't been prepared, which would leave its draws
/// reading address 0.
fn check_prepared(frame: &SceneFrame) {
    assert!(
        frame.constants != 0,
        "a scene frame is recorded before it's prepared"
    );
}

/// The render state `draw_state` draws with, from the pass's `base`: with
/// no culling for double-sided instances, and with clockwise front faces
/// for mirrored ones.
fn render_state(base: RenderState, draw_state: DrawState) -> RenderState {
    base.cull(if draw_state.double_sided {
        CullMode::None
    } else {
        CullMode::Back
    })
    .front_face(if draw_state.mirrored {
        FrontFace::Clockwise
    } else {
        FrontFace::CounterClockwise
    })
}

/// Records `draws` with the program that's bound, each in its state from
/// `base`, setting the state when it changes and binding an index buffer
/// when the mesh does.
fn draw_all(commands: &mut RasterCommands<'_>, base: RenderState, draws: &[PreparedDraw]) {
    let mut state = None;
    let mut indices = None;
    for draw in draws {
        let draw_state = render_state(base, draw.state);
        if state != Some(draw_state) {
            commands.set_render_state(&draw_state);
            state = Some(draw_state);
        }
        if indices != Some(draw.indices) {
            commands.bind_index_buffer(
                draw.indices,
                u64::from(draw.index_count) * IndexFormat::Uint32.size(),
                IndexFormat::Uint32,
            );
            indices = Some(draw.indices);
        }
        commands.push_data(0, bytemuck::bytes_of(&draw.push_data));
        commands.draw_indexed(draw.index_count, 1);
    }
}
