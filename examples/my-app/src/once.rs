/// Why the report of `kernel`, in the module's `ptx`, does not say that each access of `pointer` uses all it moves,
/// and that no byte of it is read twice.
fn once(ptx: &str, kernel: &str, pointer: &str) -> Result<(), String> {
    // A kernel's `.entry` is named `_ZN`, then each part of its path as its length and its name, and then `E`: its own
    // name is the last part.
    fn named(line: &str) -> Option<&str> {
        let mut rest = line.strip_prefix(".visible .entry _ZN")?;
        let mut name = "";
        while let Some(digits) = rest.find(|c: char| !c.is_ascii_digit()).filter(|&n| n > 0) {
            let (length, after) = rest.split_at(digits);
            (name, rest) = after.split_at_checked(length.parse().ok()?)?;
        }
        rest.starts_with("E(").then_some(name)
    }
    // The report is the comments before the `.entry`.
    let lines: Vec<&str> = ptx.lines().collect();
    let at = lines.iter().position(|line| named(line) == Some(kernel)).ok_or("there is no such kernel")?;
    let report: Vec<&str> = lines.iter().take(at).rev().take_while(|line| line.starts_with("//")).copied().collect();
    let of = format!("//   {pointer}: ");
    let mut said = report.iter().rev().filter_map(|line| line.strip_prefix(&of)).peekable();
    said.peek().ok_or_else(|| format!("the report says nothing of `{pointer}`"))?;
    let more = said.find(|says| !says.ends_with(", all used") && *says != "each byte is read at most once");
    more.map_or(Ok(()), |says| Err(says.to_string()))
}
