/// Why the report of `kernel`, in its module's `listings`, does not say that each access of `pointer` uses every byte
/// of each line, and that no byte of it is read twice.
fn once(listings: &[(&str, &str)], kernel: &str, pointer: &str) -> Result<(), String> {
    let (_, listing) = listings.iter().find(|(name, _)| *name == kernel).ok_or("there is no such kernel")?;
    // The report is among the comments of the listing's header.
    let of = format!("#   {pointer}: ");
    let header = listing.lines().take_while(|line| line.starts_with('#'));
    let mut said = header.filter_map(|line| line.strip_prefix(&of)).peekable();
    said.peek().ok_or_else(|| format!("the report says nothing of `{pointer}`"))?;
    let used = |says: &str| says.ends_with(", every byte of each line used");
    let held = |says: &str| used(says) || says == "each byte is read at most once";
    said.find(|says| !held(says)).map_or(Ok(()), |says| Err(says.to_string()))
}
