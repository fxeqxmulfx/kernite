//! Why a place was not made, or a graph did not run to its end.

use std::borrow::Cow;
use std::fmt;
use std::panic::Location;

/// An error of any kind, as a call returns it.
pub type AnyError = Box<dyn std::error::Error + Send + Sync>;

/// Why a place or memory was not made, or a graph did not run to its end.
#[derive(Debug)]
pub struct Error {
    /// Where the call that failed was written, and its label; none if no call did.
    call: Option<(&'static Location<'static>, Cow<'static, str>)>,
    why: AnyError,
}

impl Error {
    /// An error of no call's: what makes places or memory for graphs says by one why it has not.
    pub fn of(why: impl Into<AnyError>) -> Error {
        Error { call: None, why: why.into() }
    }

    /// The error of the call written at `call`, labeled `label`.
    pub(crate) fn at(call: &'static Location<'static>, label: Cow<'static, str>, why: AnyError) -> Error {
        Error { call: Some((call, label)), why }
    }

    /// What the call returned, or what the system or the GPU said.
    pub fn why(&self) -> &(dyn std::error::Error + Send + Sync + 'static) {
        &*self.why
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.call {
            Some((call, label)) if label.is_empty() => write!(f, "the call at {call}: {}", self.why),
            Some((call, label)) => write!(f, "the call at {call} ({label}): {}", self.why),
            None => self.why.fmt(f),
        }
    }
}

impl std::error::Error for Error {}
