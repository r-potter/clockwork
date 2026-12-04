//! Resolving a technique file's passes: each pass's kind, what records it,
//! its queue and whether it has side effects.
//!
//! A pass's kind decides which keys it can have, as it decides which
//! methods its builder has, so a key its kind doesn't have is a mistake
//! here rather than something compiling sees. So is a pass that names a
//! program the file doesn't declare, or one of the wrong kind, since a
//! technique can't be built with it.
//!
//! Its attachments, reads and writes are resolved in [`super::uses`], its
//! bindings in [`super::bindings`], and its repeat and dispatch in
//! [`super::repeats`], and given to its builder with the rest.

use clockwork_rhi::QueueKind;
use toml::Spanned;

use super::Resolver;
use super::bindings::Binding;
use crate::names::{Named, named};
use crate::pass::ComputeRecorder;
use crate::technique_file::{PassEntry, UseEntry};

/// A pass's kind, as files name it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A pass a recorder rasterizes.
    Raster,
    /// A pass the graph draws a fullscreen triangle in.
    Fullscreen,
    /// A pass a recorder records, or the graph dispatches, compute work in.
    Compute,
    /// A pass a recorder records copies in.
    Transfer,
}

named!(Kind, "a pass kind", {
    Raster => "raster",
    Fullscreen => "fullscreen",
    Compute => "compute",
    Transfer => "transfer",
});

impl Kind {
    /// Whether a pass of this kind can have `key`, if `dispatched`, a
    /// compute pass the graph dispatches, or not.
    fn allows(self, key: &str, dispatched: bool) -> bool {
        use Kind::{Compute, Fullscreen, Raster, Transfer};
        match key {
            "recorder" => matches!(self, Raster | Compute | Transfer),
            "program" => matches!(self, Fullscreen | Compute),
            "queue" => matches!(self, Compute | Transfer),
            "colour" => matches!(self, Raster | Fullscreen),
            "depth" => self == Raster,
            "reads" | "writes" => matches!(self, Raster | Compute | Transfer),
            "bindings" => self == Fullscreen || (self == Compute && dispatched),
            "for-each-mip" => matches!(self, Fullscreen | Compute),
            "dispatch" => self == Compute && dispatched,
            _ => unreachable!("{key} is a pass's key"),
        }
    }
}

/// What records a pass.
enum Records {
    /// The recorder registered under this name.
    Recorder(String),
    /// The graph, with the technique's program of this name.
    Program(String),
}

impl Resolver {
    /// Resolves `pass`.
    pub(super) fn pass(&mut self, pass: &Spanned<PassEntry>) {
        let errors = self.errors.len();
        let entry = pass.as_ref();
        let name = &entry.name;
        let Some(kind) = self.named::<Kind>(&entry.kind) else {
            return;
        };
        let dispatched = kind == Kind::Compute && entry.program.is_some();

        let keys = [
            ("recorder", entry.recorder.as_ref().map(Spanned::span)),
            ("program", entry.program.as_ref().map(Spanned::span)),
            ("queue", entry.queue.as_ref().map(Spanned::span)),
            ("colour", first(&entry.colour)),
            ("depth", entry.depth.as_ref().map(Spanned::span)),
            ("reads", first(&entry.reads)),
            ("writes", first(&entry.writes)),
            ("bindings", first(&entry.bindings)),
            (
                "for-each-mip",
                entry.for_each_mip.as_ref().map(Spanned::span),
            ),
            ("dispatch", entry.dispatch.as_ref().map(Spanned::span)),
        ];
        for (key, span) in keys {
            if let Some(span) = span
                && !kind.allows(key, dispatched)
            {
                // A compute pass has these only if the graph dispatches it,
                // so the mistake is the missing program rather than its kind.
                let message = if kind == Kind::Compute && kind.allows(key, true) {
                    format!(
                        "pass {:?} is a compute pass without a `program`, which has no \
                         `{key}`: the graph dispatches only a compute pass with a `program`",
                        name.as_ref()
                    )
                } else {
                    format!(
                        "pass {:?} is a {} pass, which has no `{key}`",
                        name.as_ref(),
                        kind.name()
                    )
                };
                self.error(span, message);
            }
        }

        let records = self.records(pass, kind);
        let queue = match &entry.queue {
            Some(queue) if kind.allows("queue", dispatched) => self.named::<QueueKind>(queue),
            _ => None,
        };
        // Each use is resolved, so a mistake in each is reported, but only
        // for keys the kind has, which were reported otherwise. A pass that
        // writes `for-each-mip` is taken as repeated, even if its kind can't
        // be, so a relative mip isn't reported as well as the key.
        let repeated = entry.for_each_mip.is_some();
        let pass_name = name.as_ref();
        let colour: Vec<_> = if kind.allows("colour", dispatched) {
            entry
                .colour
                .iter()
                .map(|attachment| self.colour(pass_name, repeated, attachment))
                .collect()
        } else {
            Vec::new()
        };
        let depth = match &entry.depth {
            Some(depth) if kind.allows("depth", dispatched) => {
                self.depth(pass_name, repeated, depth)
            }
            _ => None,
        };
        let mut uses = |list: &[Spanned<UseEntry>], key: &str| -> Vec<_> {
            if kind.allows(key, dispatched) {
                list.iter()
                    .map(|resource_use| self.resource_use(pass_name, repeated, resource_use))
                    .collect()
            } else {
                Vec::new()
            }
        };
        let reads = uses(&entry.reads, "reads");
        let writes = uses(&entry.writes, "writes");
        let bindings: Vec<_> = if kind.allows("bindings", dispatched) {
            entry
                .bindings
                .iter()
                .map(|binding| self.binding(pass_name, repeated, binding))
                .collect()
        } else {
            Vec::new()
        };
        let repeat = match &entry.for_each_mip {
            Some(repeat) if kind.allows("for-each-mip", dispatched) => {
                self.repeat(pass_name, repeat)
            }
            _ => None,
        };
        let dispatch = match &entry.dispatch {
            Some(dispatch) if kind.allows("dispatch", dispatched) => {
                self.dispatch(pass_name, repeated, dispatch)
            }
            _ => None,
        };

        let Some(records) = records else {
            return;
        };
        if self.errors.len() > errors {
            return;
        }
        // With no mistakes in the pass, every use resolved, but for uses of a
        // texture or buffer with a mistake of its own, which are left out.
        // The file has a mistake then, so `resolve` returns it rather than
        // the description.
        let colour = colour.into_iter().flatten();
        let reads = reads.into_iter().flatten();
        let writes = writes.into_iter().flatten();
        let bindings = bindings.into_iter().flatten();

        let desc = &mut self.resolved.desc;
        let side_effects = entry
            .side_effects
            .as_ref()
            .is_some_and(|side_effects| *side_effects.as_ref());
        match (kind, records) {
            (Kind::Raster, Records::Recorder(recorder)) => {
                let mut builder = desc.raster_pass(name.as_ref(), &recorder);
                for (target, attachment) in colour {
                    builder.colour(target, attachment);
                }
                if let Some((target, attachment)) = depth {
                    builder.depth(target, attachment);
                }
                for (resource, accesses) in reads {
                    builder.read(resource, accesses);
                }
                for (resource, accesses) in writes {
                    builder.write(resource, accesses);
                }
                if side_effects {
                    builder.side_effects();
                }
            }
            (Kind::Fullscreen, Records::Program(program)) => {
                let mut builder = desc.fullscreen_pass(name.as_ref(), &program);
                for (target, attachment) in colour {
                    builder.colour(target, attachment);
                }
                for binding in bindings {
                    match binding {
                        Binding::Use(resource, accesses) => builder.bind(resource, accesses),
                        Binding::Sampler(sampler) => builder.bind_sampler(sampler),
                        Binding::Constant(constant) => builder.bind_constant(constant),
                    };
                }
                if let Some(repeat) = repeat {
                    builder.for_each_mip(repeat.texture, repeat.direction, repeat.mips);
                }
                if side_effects {
                    builder.side_effects();
                }
            }
            (Kind::Compute, records) => {
                let recorder = match records {
                    Records::Recorder(recorder) => ComputeRecorder::Recorder(recorder),
                    Records::Program(program) => ComputeRecorder::Dispatch(program),
                };
                let mut builder = desc.compute_pass(name.as_ref(), recorder);
                for (resource, accesses) in reads {
                    builder.read(resource, accesses);
                }
                for (resource, accesses) in writes {
                    builder.write(resource, accesses);
                }
                for binding in bindings {
                    match binding {
                        Binding::Use(resource, accesses) => builder.bind(resource, accesses),
                        Binding::Sampler(sampler) => builder.bind_sampler(sampler),
                        Binding::Constant(constant) => builder.bind_constant(constant),
                    };
                }
                if let Some(repeat) = repeat {
                    builder.for_each_mip(repeat.texture, repeat.direction, repeat.mips);
                }
                if let Some(size) = dispatch {
                    builder.dispatch(size);
                }
                if let Some(queue) = queue {
                    builder.queue(queue);
                }
                if side_effects {
                    builder.side_effects();
                }
            }
            (Kind::Transfer, Records::Recorder(recorder)) => {
                let mut builder = desc.transfer_pass(name.as_ref(), &recorder);
                for (resource, accesses) in reads {
                    builder.read(resource, accesses);
                }
                for (resource, accesses) in writes {
                    builder.write(resource, accesses);
                }
                if let Some(queue) = queue {
                    builder.queue(queue);
                }
                if side_effects {
                    builder.side_effects();
                }
            }
            _ => unreachable!("`records` checks what records each kind"),
        }
    }

    /// What records `pass`, a pass of `kind`: a recorder for a raster or
    /// transfer pass, a raster program for a fullscreen pass, and either a
    /// recorder or a compute program for a compute pass.
    fn records(&mut self, pass: &Spanned<PassEntry>, kind: Kind) -> Option<Records> {
        let entry = pass.as_ref();
        let name = entry.name.as_ref();
        match (kind, &entry.recorder, &entry.program) {
            (Kind::Raster | Kind::Transfer | Kind::Compute, Some(recorder), None) => {
                Some(Records::Recorder(recorder.as_ref().clone()))
            }
            (Kind::Fullscreen | Kind::Compute, None, Some(program)) => {
                let compute = kind == Kind::Compute;
                self.check_program(name, program, compute)
                    .then(|| Records::Program(program.as_ref().clone()))
            }
            (Kind::Compute, Some(_), Some(program)) => {
                self.error(
                    program.span(),
                    format!(
                        "pass {name:?} has a `recorder` and a `program`: a compute pass is \
                         recorded by a recorder, or dispatched by the graph with a program"
                    ),
                );
                None
            }
            (Kind::Compute, None, None) => {
                self.error(
                    pass.span(),
                    format!("compute pass {name:?} has no `recorder` or `program`"),
                );
                None
            }
            // The recorder is reported by `pass`, as a key a fullscreen pass
            // doesn't have, but the program is still checked, so a mistake in
            // it is reported now rather than once the recorder is removed.
            (Kind::Fullscreen, Some(_), Some(program)) => {
                self.check_program(name, program, false);
                None
            }
            (Kind::Fullscreen, _, None) => {
                self.missing(pass.span(), "fullscreen pass", &entry.name, "program")
            }
            (Kind::Raster | Kind::Transfer, None, _) => self.missing(
                pass.span(),
                &format!("{} pass", kind.name()),
                &entry.name,
                "recorder",
            ),
            // A key the kind doesn't have, which `pass` reports.
            _ => None,
        }
    }

    /// Whether `program`, which the pass `pass` records with, is one the
    /// file declares, and a compute program if `compute`, or a raster one
    /// if not, recording the mistake if it isn't.
    fn check_program(&mut self, pass: &str, program: &Spanned<String>, compute: bool) -> bool {
        let declared = self.program_kinds.get(program.as_ref()).copied();
        let message = match declared {
            None => format!(
                "pass {pass:?} uses program {:?}, which the file doesn't declare",
                program.as_ref()
            ),
            // The program's own mistake was reported.
            Some(None) => return false,
            Some(Some(is_compute)) if is_compute == compute => return true,
            Some(Some(is_compute)) => {
                let (is, needs) = if is_compute {
                    ("compute", "raster")
                } else {
                    ("raster", "compute")
                };
                format!(
                    "pass {pass:?} uses program {:?}, which is a {is} program, where it needs \
                     a {needs} one",
                    program.as_ref()
                )
            }
        };
        self.error(program.span(), message);
        false
    }
}

/// The span of a list's first entry, which stands for the list where a
/// mistake is about the key, or `None` if it's empty.
fn first<T>(list: &[Spanned<T>]) -> Option<std::ops::Range<usize>> {
    list.first().map(Spanned::span)
}

#[cfg(test)]
mod tests {
    use clockwork_rhi::QueueKind;

    use crate::desc::GraphDesc;
    use crate::pass::ComputeRecorder;
    use crate::resolve::tests::{errors, resolve_text};

    /// A pass of each kind resolves to what the API would build, recorded
    /// by a recorder or a program, with a queue and side effects where the
    /// file gives them.
    #[test]
    fn each_kind_of_pass_resolves() {
        let resolved = resolve_text(
            r#"
[programs.present]
source = "present.slang"
vertex = "fullscreenVertex"
fragment = "presentFragment"

[programs.downsample]
source = "bloom.slang"
compute = "downsample"

[[passes]]
name = "triangle"
kind = "raster"
recorder = "triangle"

[[passes]]
name = "cull"
kind = "compute"
recorder = "cull"

[[passes]]
name = "bloom"
kind = "compute"
program = "downsample"
queue = "compute"

[[passes]]
name = "upload"
kind = "transfer"
recorder = "upload"
queue = "transfer"

[[passes]]
name = "present"
kind = "fullscreen"
program = "present"
side-effects = true
"#,
        )
        .expect("the passes resolve");

        let mut desc = GraphDesc::new("test");
        desc.raster_pass("triangle", "triangle");
        desc.compute_pass("cull", ComputeRecorder::recorder("cull"));
        desc.compute_pass("bloom", ComputeRecorder::dispatch("downsample"))
            .queue(QueueKind::Compute);
        desc.transfer_pass("upload", "upload")
            .queue(QueueKind::Transfer);
        desc.fullscreen_pass("present", "present").side_effects();
        assert_eq!(resolved.desc, desc);
    }

    /// Every mistake in a pass's kind, what records it and its queue is
    /// reported, at the value it's about: an unknown kind or queue, a key
    /// the kind doesn't have, a compute pass with both or neither of a
    /// recorder and a program, a dispatch on a compute pass a recorder
    /// records, and a program that isn't declared or is of the wrong kind. A pass using a program with a mistake of its own
    /// isn't reported for it.
    #[test]
    fn pass_mistakes_are_reported() {
        let text = r#"[programs.present]
source = "present.slang"
vertex = "v"
fragment = "f"

[programs.downsample]
source = "bloom.slang"
compute = "c"

[programs.broken]
source = "broken.slang"

[[passes]]
name = "unknown"
kind = "rasterize"

[[passes]]
name = "overreaching"
kind = "raster"
recorder = "draw"
queue = "compute"
dispatch = { groups = [1, 1, 1] }

[[passes]]
name = "both"
kind = "compute"
recorder = "cull"
program = "downsample"

[[passes]]
name = "neither"
kind = "compute"

[[passes]]
name = "undeclared"
kind = "fullscreen"
program = "blit"

[[passes]]
name = "computed"
kind = "fullscreen"
program = "downsample"

[[passes]]
name = "rasterized"
kind = "compute"
program = "present"

[[passes]]
name = "unrecorded"
kind = "transfer"
queue = "copy"

[[passes]]
name = "uses broken"
kind = "fullscreen"
program = "broken"

[[passes]]
name = "recorded fullscreen"
kind = "fullscreen"
recorder = "blit"
program = "blit"

[[passes]]
name = "recorded dispatch"
kind = "compute"
recorder = "cull"
dispatch = { groups = [1, 1, 1] }
"#;
        assert_eq!(
            errors(text),
            [
                "test.toml:10:1: program \"broken\" needs a `vertex` and a `fragment` entry \
                 point, or a `compute` one",
                "test.toml:15:8: \"rasterize\" isn't a pass kind: one of raster, fullscreen, \
                 compute, transfer",
                "test.toml:21:9: pass \"overreaching\" is a raster pass, which has no `queue`",
                "test.toml:22:12: pass \"overreaching\" is a raster pass, which has no \
                 `dispatch`",
                "test.toml:28:11: pass \"both\" has a `recorder` and a `program`: a compute \
                 pass is recorded by a recorder, or dispatched by the graph with a program",
                "test.toml:30:1: compute pass \"neither\" has no `recorder` or `program`",
                "test.toml:37:11: pass \"undeclared\" uses program \"blit\", which the file \
                 doesn't declare",
                "test.toml:42:11: pass \"computed\" uses program \"downsample\", which is a \
                 compute program, where it needs a raster one",
                "test.toml:47:11: pass \"rasterized\" uses program \"present\", which is a \
                 raster program, where it needs a compute one",
                "test.toml:49:1: transfer pass \"unrecorded\" has no `recorder`",
                "test.toml:52:9: \"copy\" isn't a queue: one of graphics, compute, transfer",
                "test.toml:62:12: pass \"recorded fullscreen\" is a fullscreen pass, which has \
                 no `recorder`",
                "test.toml:63:11: pass \"recorded fullscreen\" uses program \"blit\", which the \
                 file doesn't declare",
                "test.toml:69:12: pass \"recorded dispatch\" is a compute pass without a \
                 `program`, which has no `dispatch`: the graph dispatches only a compute pass \
                 with a `program`",
            ]
        );
    }
}
