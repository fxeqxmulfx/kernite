//! An x86 listing as the tests of the language and of x86 compare it whole.

/// `listing`'s text but for what its header says its memory moves, which `x86_traffic.rs` tests.
pub fn without_traffic(listing: impl std::fmt::Display) -> String {
    let text = listing.to_string();
    match text.split_once("# A thread moves").and_then(|(head, rest)| Some((head, rest.split_once("# frame:")?.1))) {
        Some((head, rest)) => format!("{head}# frame:{rest}"),
        None => text,
    }
}
