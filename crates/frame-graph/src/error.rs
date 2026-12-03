//! The errors compiling and executing report (design 0003, "Error
//! handling").
//!
//! Compiling reports every mistake it finds at once, each naming the passes
//! and resources involved, so a technique's author fixes them in one go
//! rather than one per run. Executing a frame compiles it first if anything
//! it's compiled from changed, so it reports those mistakes too, as well as
//! the RHI's errors.

use std::error::Error;
use std::fmt;

use clockwork_rhi::RhiError;

/// One mistake in a graph's description, naming the passes and resources
/// involved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError {
    /// What's wrong, as a sentence without a full stop.
    message: String,
}

impl CompileError {
    /// An error that says `message`.
    pub(crate) fn new(message: String) -> Self {
        Self { message }
    }

    /// What's wrong.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for CompileError {
    /// Writes the message.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// Every mistake compiling found in a graph's description. Never empty.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileErrors {
    /// The graph's label.
    graph: String,
    /// The mistakes, in the order they were found.
    errors: Vec<CompileError>,
}

impl CompileErrors {
    /// The mistakes, in the order they were found.
    pub fn errors(&self) -> &[CompileError] {
        &self.errors
    }
}

impl fmt::Display for CompileErrors {
    /// Writes a line naming the graph, then each error on a line of its
    /// own.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.errors.len();
        let noun = if count == 1 { "error" } else { "errors" };
        write!(f, "frame graph \"{}\" has {count} {noun}:", self.graph)?;
        for error in &self.errors {
            write!(f, "\n  {error}")?;
        }
        Ok(())
    }
}

impl Error for CompileErrors {}

/// Why a frame couldn't be executed.
#[derive(Debug)]
pub enum ExecuteError {
    /// The technique's graph doesn't compile, for the frame's output and
    /// queues.
    Compile(CompileErrors),
    /// The RHI failed: creating a resource, or translating or submitting.
    Rhi(RhiError),
}

impl fmt::Display for ExecuteError {
    /// Writes the error it wraps.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(errors) => errors.fmt(f),
            Self::Rhi(error) => error.fmt(f),
        }
    }
}

impl Error for ExecuteError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Compile(errors) => Some(errors),
            Self::Rhi(error) => Some(error),
        }
    }
}

impl From<CompileErrors> for ExecuteError {
    fn from(errors: CompileErrors) -> Self {
        Self::Compile(errors)
    }
}

impl From<RhiError> for ExecuteError {
    fn from(error: RhiError) -> Self {
        Self::Rhi(error)
    }
}

/// Why a technique couldn't be loaded.
#[derive(Debug)]
pub enum TechniqueError {
    /// The technique is wrong: its file can't be read or has mistakes, or
    /// its programs don't compile or don't match the passes that use them.
    /// Each error starts with the file, and the line and column it's at,
    /// where there is one, and an error from `slangc` can run to several
    /// lines.
    Invalid(Vec<String>),
    /// The Slang compiler, `slangc`, can't be found, so no technique's
    /// programs can be compiled: where it was looked for, and how to
    /// install it.
    Compiler(String),
    /// The RHI failed to create a program or a sampler.
    Rhi(RhiError),
}

impl fmt::Display for TechniqueError {
    /// Writes each error on a line of its own, why `slangc` can't be
    /// found, or the RHI's error.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(errors) => f.write_str(&errors.join("\n")),
            Self::Compiler(message) => f.write_str(message),
            Self::Rhi(error) => error.fmt(f),
        }
    }
}

impl Error for TechniqueError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Invalid(_) | Self::Compiler(_) => None,
            Self::Rhi(error) => Some(error),
        }
    }
}

impl From<RhiError> for TechniqueError {
    fn from(error: RhiError) -> Self {
        Self::Rhi(error)
    }
}

/// Collects errors as compiling finds them.
#[derive(Debug, Default)]
pub(crate) struct Errors(Vec<CompileError>);

impl Errors {
    /// Records the error `message`.
    pub(crate) fn push(&mut self, message: String) {
        self.0.push(CompileError::new(message));
    }

    /// `value` if no error was recorded, and otherwise every error, for the
    /// graph `graph`.
    ///
    /// # Errors
    ///
    /// Returns the errors recorded, if there are any.
    pub(crate) fn finish<T>(self, graph: &str, value: T) -> Result<T, CompileErrors> {
        if self.0.is_empty() {
            Ok(value)
        } else {
            Err(CompileErrors {
                graph: graph.to_owned(),
                errors: self.0,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    //! T0 tests of how errors are reported.

    use super::*;

    /// A technique's errors are written one per line, and why `slangc`
    /// can't be found as it is.
    #[test]
    fn technique_errors_are_written_one_per_line() {
        let invalid = TechniqueError::Invalid(vec![
            "bloom.toml:3:1: one".to_owned(),
            "bloom.toml:7:9: two".to_owned(),
        ]);
        assert_eq!(
            invalid.to_string(),
            "bloom.toml:3:1: one\nbloom.toml:7:9: two"
        );
        let compiler = TechniqueError::Compiler("slangc wasn't found".to_owned());
        assert_eq!(compiler.to_string(), "slangc wasn't found");
    }

    /// With no errors recorded, finishing gives the value.
    #[test]
    fn no_errors_gives_the_value() {
        assert_eq!(Errors::default().finish("empty", 7), Ok(7));
    }

    /// Errors keep their order, and display one per line after a line
    /// naming the graph.
    #[test]
    fn errors_are_listed_one_per_line_after_the_graph() {
        let mut errors = Errors::default();
        errors.push("the first".to_owned());
        errors.push("the second".to_owned());
        let errors = errors.finish("bloom", ()).unwrap_err();

        assert_eq!(errors.errors().len(), 2);
        assert_eq!(errors.errors()[1].message(), "the second");
        assert_eq!(
            errors.to_string(),
            "frame graph \"bloom\" has 2 errors:\n  the first\n  the second"
        );
    }

    /// A single error is counted in the singular.
    #[test]
    fn one_error_is_singular() {
        let mut errors = Errors::default();
        errors.push("the only one".to_owned());
        assert_eq!(
            errors.finish("bloom", ()).unwrap_err().to_string(),
            "frame graph \"bloom\" has 1 error:\n  the only one"
        );
    }
}
