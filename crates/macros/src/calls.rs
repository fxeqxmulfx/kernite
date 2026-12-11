//! The calls of a graph, as `calls!` is given them: each is written as a call of its place's `call`, which is given the
//! parts of memory that it reads and writes, and a closure that makes it.

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

use crate::rust::{depends_on, error, is_ident, is_punct, needs_dependency, placed, span_of};

/// The crate that the graphs are of, and what each part that a call is given is of.
const GRAPH: &str = "kernite-graph";

/// How many parts a tuple has, at most, that a call is given: of more, it is given a tuple of tuples.
const PARTS: usize = 12;

const CALLS: &str = "`calls!` is given a graph and calls of it, as `g => cpu0: kernel(&x, n);`";
const CALL: &str = "a call of a graph is a place, a colon and the call, as `cpu0: kernel(&x, n)`";
const RESULT: &str = "what a call returns goes to an element of memory, as in `cpu0: sums[0] = kernel(&x, n)`";

/// What `calls!` writes of `input`, `g => cpu0: fill(&mut x, 1.0); ..`: a block that writes each call to the graph. One
/// that is not written as a call is an error where it is, and the others are written.
pub(crate) fn calls(input: TokenStream) -> TokenStream {
    if !depends_on(GRAPH) {
        return error(Span::call_site(), &needs_dependency("`calls!`", GRAPH));
    }
    let tokens: Vec<TokenTree> = input.into_iter().collect();
    let calls = match around(&tokens, |t| is_punct(t, '=')) {
        Some((graph @ [_, ..], [to, calls @ ..])) if is_punct(to, '>') => calls
            .split(|t| is_punct(t, ';'))
            .filter(|call| !call.is_empty())
            .flat_map(|call| written(graph, call).unwrap_or_else(|(at, why)| error(span_of(at), why)))
            .collect(),
        _ => error(span_of(tokens.first()), CALLS),
    };
    TokenTree::Group(Group::new(Delimiter::Brace, calls)).into()
}

/// `tokens` before the first that is `it`, and after.
fn around(tokens: &[TokenTree], it: impl FnMut(&TokenTree) -> bool) -> Option<(&[TokenTree], &[TokenTree])> {
    let (before, [_, after @ ..]) = tokens.split_at(tokens.iter().position(it)?) else { return None };
    Some((before, after))
}

/// The call that `tokens` write, `cpu0: sums[0] = unsafe { dot(&x, n) }`, of the graph `graph`; or the token where they
/// write none, and why. What is no part of memory is worked out when the call is written, and what a method is called
/// on is borrowed then. The call of `call` is at the tokens of the user's, and not the macro's, so that the graph says
/// where it was written, and Rust lints it as it lints what the user writes.
fn written<'t>(
    graph: &[TokenTree],
    tokens: &'t [TokenTree],
) -> Result<TokenStream, (Option<&'t TokenTree>, &'static str)> {
    // The first colon that is neither of a `::`.
    let mut path = false;
    let place = around(tokens, |t| {
        let alone = matches!(t, TokenTree::Punct(p) if p.spacing() == Spacing::Alone);
        let colon = is_punct(t, ':');
        let found = colon && alone && !path;
        path = colon && !alone && !path;
        found
    });
    let Some((place @ [first, ..], call)) = place else { return Err((tokens.first(), CALL)) };
    let (result, call) = match around(call, |t| is_punct(t, '=')) {
        None => (None, call),
        Some(([memory @ .., TokenTree::Group(at)], call)) if at.delimiter() == Delimiter::Bracket => {
            (Some((memory, at)), call)
        }
        Some(_) => return Err((call.first(), RESULT)),
    };
    let (unsafe_, inner) = match call {
        [kw, TokenTree::Group(g)] if is_ident(kw, "unsafe") && g.delimiter() == Delimiter::Brace => {
            (Some((kw, g.span())), g.stream().into_iter().collect())
        }
        _ => (None, call.to_vec()),
    };
    let [callee @ .., TokenTree::Group(args)] = &inner[..] else { return Err((call.first(), CALL)) };
    if callee.is_empty() || callee.iter().any(|t| is_punct(t, ';')) || args.delimiter() != Delimiter::Parenthesis {
        return Err((call.first(), CALL));
    }
    let end = args.span();

    // What is worked out when the call is written; the parts that it reads and writes, and the names that the closure
    // gives them; and what the call is given.
    let (mut values, mut parts, mut names, mut given) = (TokenStream::new(), vec![], vec![], TokenStream::new());
    if let Some((memory, at)) = result {
        values.extend(placed("let __kernite_at: ::core::primitive::usize =", at.span()));
        values.extend(at.stream());
        values.extend(placed(";", at.span()));
        parts.push(part(memory, "part_mut", placed("__kernite_at..=__kernite_at", at.span()), at.span()));
        names.push(placed("__kernite_to,", at.span()));
    }
    let list: Vec<TokenTree> = args.stream().into_iter().collect();
    for (i, arg) in split(&list).enumerate() {
        let (at, name) = (span_of(arg.first()), format!("__kernite_{i}"));
        match lent(arg) {
            Some((method, lend, memory)) => {
                let (memory, range, end) = match memory {
                    [memory @ .., TokenTree::Group(g)] if !memory.is_empty() && g.delimiter() == Delimiter::Bracket => {
                        (memory, g.stream(), g.span())
                    }
                    _ => (memory, placed("..", at), span_of(memory.last())),
                };
                parts.push(part(memory, method, range, end));
                names.push(placed(&format!("mut {name},"), at));
                given.extend(placed(&format!("::kernite_graph::Arg::{lend}(&mut {name}),"), at));
            }
            None => {
                values.extend(placed(&format!("let {name} ="), at));
                values.extend(arg.iter().cloned());
                values.extend(placed(";", at));
                given.extend(placed(&format!("{name},"), at));
            }
        }
    }

    let mut made = match method(callee) {
        None => callee.iter().cloned().collect(),
        Some((receiver, method)) => {
            let at = span_of(receiver.last());
            let mut borrowed = placed("use ::kernite_graph::Receiver as _;", at);
            borrowed.extend(receiver.iter().cloned());
            borrowed.extend(placed(".__kernite_borrowed()", at));
            values.extend(placed("let __kernite_of =", at));
            values.extend([group(Delimiter::Brace, borrowed, at), punct(';', at)]);
            let mut made = placed("__kernite_of", at);
            made.extend(method.iter().cloned());
            made
        }
    };
    made.extend([group(Delimiter::Parenthesis, given, end)]);
    if let Some((kw, braces)) = unsafe_ {
        made = [kw.clone(), group(Delimiter::Brace, made, braces)].into_iter().collect();
    }
    if let Some((_, at)) = result {
        let mut to = placed("*__kernite_element =", at.span());
        to.extend(made);
        made = placed("if let [__kernite_element] = __kernite_to", at.span());
        made.extend([group(Delimiter::Brace, to, at.span())]);
    }
    let at = span_of(callee.first());
    let mut call: TokenStream = graph.iter().cloned().collect();
    call.extend([punct(',', at), tuple(parts, end), punct(',', at)]);
    call.extend([Ident::new("move", at).into(), punct('|', at), tuple(names, end), punct('|', at)]);
    call.extend(made);
    let mut out = values;
    out.extend(place.iter().cloned());
    let mut name = Literal::string(&name(callee));
    name.set_span(at);
    for (method, given) in [("labeled", TokenTree::from(name).into()), ("call", call)] {
        out.extend([punct('.', first.span()), Ident::new(method, first.span()).into()]);
        out.extend([group(Delimiter::Parenthesis, given, end)]);
    }
    out.extend([punct(';', end)]);
    Ok(out)
}

/// The name of the function or the method that `callee` is, `step` of `layers[0].step::<4>`: the last that is in no
/// angle brackets, and none of a closure.
fn name(callee: &[TokenTree]) -> String {
    let (mut open, mut name) = (0, None);
    for token in callee {
        match token {
            TokenTree::Punct(p) if p.as_char() == '<' => open += 1,
            TokenTree::Punct(p) if p.as_char() == '>' => open -= 1,
            TokenTree::Ident(ident) if open == 0 => name = Some(ident),
            _ => {}
        }
    }
    name.map(Ident::to_string).unwrap_or_default()
}

/// If `callee` is a method, `gpu.scale` or `layers[0].step::<4>`: its receiver, and the method from its dot on.
fn method(callee: &[TokenTree]) -> Option<(&[TokenTree], &[TokenTree])> {
    let (receiver, method) = callee.split_at(callee.iter().rposition(|t| is_punct(t, '.'))?);
    match method {
        [_, TokenTree::Ident(_)] => Some((receiver, method)),
        [_, TokenTree::Ident(_), colon, ..] if is_punct(colon, ':') => Some((receiver, method)),
        _ => None,
    }
}

/// The tuple of `items`, each with a comma after it; a tuple of tuples of them, where they are more than [`PARTS`].
fn tuple(items: Vec<TokenStream>, end: Span) -> TokenTree {
    let some = |items: &[TokenStream]| group(Delimiter::Parenthesis, items.iter().cloned().collect(), end);
    if items.len() <= PARTS {
        return some(&items);
    }
    let tuples = items.chunks(PARTS).flat_map(|items| [some(items), punct(',', end)]).collect();
    group(Delimiter::Parenthesis, tuples, end)
}

/// The part of `memory` that its `method` gives for `range`, which ends at `end`.
fn part(memory: &[TokenTree], method: &str, range: TokenStream, end: Span) -> TokenStream {
    let at = span_of(memory.last());
    let call =
        [punct('.', at), Ident::new(method, at).into(), group(Delimiter::Parenthesis, range, end), punct(',', at)];
    memory.iter().cloned().chain(call).collect()
}

/// If `arg` is a part of memory that a call is given, `&x[..4]` or `&raw mut x`: the method of memory that gives the
/// part, how the call is given it, and what is after the `&`.
fn lent(arg: &[TokenTree]) -> Option<(&'static str, &'static str, &[TokenTree])> {
    let [amp, rest @ ..] = arg else { return None };
    match rest {
        _ if !is_punct(amp, '&') => None,
        [raw, kind, memory @ ..] if is_ident(raw, "raw") && is_ident(kind, "mut") => {
            Some(("part_mut", "address", memory))
        }
        [raw, kind, memory @ ..] if is_ident(raw, "raw") && is_ident(kind, "const") => {
            Some(("part", "address", memory))
        }
        [kind, memory @ ..] if is_ident(kind, "mut") => Some(("part_mut", "lend", memory)),
        memory => Some(("part", "lend", memory)),
    }
}

/// `tokens`, the arguments of a call, each. A comma among the arguments of a path's, `f::<2, 3>(x)`, is none between
/// two of the call's, and nor is one after the last.
fn split(tokens: &[TokenTree]) -> impl Iterator<Item = &[TokenTree]> {
    let list = match tokens {
        [list @ .., comma] if is_punct(comma, ',') => list,
        list => list,
    };
    let (mut open, mut colons) = (0, 0);
    let args = list.split(move |t| {
        if is_punct(t, '<') && (open > 0 || colons == 2) {
            open += 1;
        } else if is_punct(t, '>') && open > 0 {
            open -= 1;
        }
        colons = if is_punct(t, ':') { colons + 1 } else { 0 };
        open == 0 && is_punct(t, ',')
    });
    args.filter(|_| !list.is_empty())
}

/// The character `c`, at `at`.
fn punct(c: char, at: Span) -> TokenTree {
    let mut punct = Punct::new(c, Spacing::Alone);
    punct.set_span(at);
    punct.into()
}

/// `tokens` in `delimiter`, at `at`.
fn group(delimiter: Delimiter, tokens: TokenStream, at: Span) -> TokenTree {
    let mut group = Group::new(delimiter, tokens);
    group.set_span(at);
    group.into()
}
