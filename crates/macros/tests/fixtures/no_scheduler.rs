//! A crate that does not depend on `kernite-scheduler`, or that renames it: each `calls!` is said, and nothing else.

use kernite_macros::calls;

/// Two graphs' calls.
pub fn calls_of_a_graph() {
    calls! { g => cpu0: one(&x); }
    calls! {}
}
