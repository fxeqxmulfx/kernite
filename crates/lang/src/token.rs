//! Tokens as `proc_macro` hands them over, with numbered spans in place of its own, and a lexer
//! that reads the same tokens out of a string.

use crate::{Error, nested, unicode};

/// Where a token came from, as whoever made the tokens numbers it: an index into the spans of a
/// procedural macro's input, or a byte offset into a string.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span(pub u32);

/// The brackets around a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Delim {
    /// `( )`.
    Paren,
    /// `[ ]`.
    Bracket,
    /// `{ }`.
    Brace,
    /// No brackets: the tokens of a macro's fragment, `1 + 2` in `$n * 2`, which are one operand or
    /// one type, as brackets make them. They are written with nothing round them, but for the bounds of a trait object
    /// where Rust reads a type of no bounds: [`text`] says where.
    None,
}

/// A token, or a group of them in brackets. Each says whether the source has a space before it, for
/// [`text`] to write the part of a type that is written as the source has it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tree {
    /// A name or a keyword.
    Ident {
        /// Its text.
        name: String,
        /// Whether the source has a space before it: a space, a line break or a comment.
        space: bool,
        /// Where it is.
        span: Span,
    },
    /// One punctuation character.
    Punct {
        /// The character.
        ch: char,
        /// Whether the source has a space before it. With none, it touches the token before it, as the
        /// second `<` of `<<` touches the first.
        space: bool,
        /// Where it is.
        span: Span,
    },
    /// A number, string or character, as written.
    Lit {
        /// Its text, quotes and suffix included.
        text: String,
        /// Whether the source has a space before it.
        space: bool,
        /// Where it is.
        span: Span,
    },
    /// Tokens in brackets.
    Group {
        /// The brackets, or none.
        delim: Delim,
        /// What is inside.
        trees: Vec<Tree>,
        /// Whether the source has a space before the opening bracket.
        space: bool,
        /// Whether the source has a space before the closing bracket.
        space_close: bool,
        /// Where it opens, or, with no brackets, where its first token is.
        span: Span,
    },
}

impl Tree {
    /// Where it is.
    pub fn span(&self) -> Span {
        match self {
            Tree::Ident { span, .. } | Tree::Punct { span, .. } | Tree::Lit { span, .. } | Tree::Group { span, .. } => {
                *span
            }
        }
    }

    /// Whether the source has a space before it: a space, a line break or a comment.
    pub fn space(&self) -> bool {
        match self {
            Tree::Ident { space, .. }
            | Tree::Punct { space, .. }
            | Tree::Lit { space, .. }
            | Tree::Group { space, .. } => *space,
        }
    }
}

/// The name Rust reads in `ident`, an identifier as written: `u64` in `r#u64`. A keyword is asked of `ident` as
/// written, for `r#let` is a name and not `let`; any other name, of what this gives.
pub fn unraw(ident: &str) -> &str {
    ident.trim_prefix("r#")
}

/// The keywords Rust lets be written raw, the strict and the reserved ones of every edition: each is a name only if it
/// is written raw. The weak ones, `union` and `macro_rules` say, are names as they are.
const KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "dyn", "else", "enum", "extern", "false", "fn", "for", "if",
    "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return", "static", "struct", "trait",
    "true", "type", "unsafe", "use", "where", "while", // strict
    "abstract", "become", "box", "do", "final", "gen", "macro", "override", "priv", "try", "typeof", "unsized",
    "virtual", "yield", // reserved
];

/// The names Rust lets be written raw in no place: `r#self` and `r#_` are errors.
const NEVER_RAW: &[&str] = &["self", "Self", "super", "crate", "_"];

/// Whether `ident`, an identifier as written, is one of the names Rust lets be written raw in no place: `r#self`,
/// `r#Self`, `r#super`, `r#crate` or `r#_`. Rust says of each, "`crate` cannot be a raw identifier", at each place it
/// is written.
pub fn never_raw(ident: &str) -> bool {
    ident.strip_prefix("r#").is_some_and(|name| NEVER_RAW.contains(&name))
}

/// The types of `core::primitive`, which Rust names by a path as well as by a name: `core::primitive::u64`.
const PRIMITIVES: [&str; 17] = [
    "bool", "char", "f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize", "str", "u8", "u16", "u32", "u64", "u128",
    "usize",
];

/// How many of `trees`, from the first, are a path, `a::b` or `::a::b`; none if they do not begin with a name or a
/// `::` and a name. The keywords that a type or a bound follows, `mut` of `*mut a::B`, are no names of a path.
pub(crate) fn path(trees: &[Tree]) -> usize {
    let name = |i: usize| matches!(trees.get(i), Some(Tree::Ident { name, .. }) if !keyword(name));
    let (mut end, mut last) = (if colons(trees, 0) { 2 } else { 0 }, 0);
    while name(end) {
        end += 1;
        last = end;
        if !colons(trees, end) {
            break;
        }
        end += 2;
    }
    last
}

/// How many of `trees`, from the first, are the root of a path into Rust's libraries, `core::` or `std::`, 3 of them,
/// or 5 with a `::` before, each name written raw or not, as Rust reads them. `trees` that begin with another path,
/// `my::core::`, or with a `::` and another name, `::my::`, begin with no root.
pub(crate) fn root(trees: &[Tree]) -> Option<usize> {
    let start = if colons(trees, 0) { 2 } else { 0 };
    match trees.get(start) {
        Some(Tree::Ident { name, .. }) if matches!(unraw(name), "core" | "std") && colons(trees, start + 1) => {
            Some(start + 3)
        }
        _ => None,
    }
}

/// The primitive that `trees` begin with the path of, and how many of them are that path, 7, or 9 with a `::` before
/// them: `u64` for `core::primitive::u64`, `::core::primitive::u64`, `std::primitive::u64` or `::std::primitive::u64`,
/// each name written raw or not, as Rust reads them; and for a path that goes on from there,
/// `core::primitive::u64::MAX`. `trees` that begin with another path, `my::core::primitive::u64`, or with one that
/// names no type of `core::primitive`, `core::primitive::f16`, begin with the path of none.
pub(crate) fn primitive(trees: &[Tree]) -> Option<(&'static str, usize)> {
    // `primitive::name` is four trees after the root.
    let root = root(trees)?;
    let len = root + 4;
    let written = text(trees.get(root..len)?);
    match written.split("::").map(unraw).collect::<Vec<_>>().as_slice() {
        ["primitive", name] => PRIMITIVES.into_iter().find(|p| p == name).map(|p| (p, len)),
        _ => None,
    }
}

/// The numbers of a thread's place in a grid, by a GPU's names, in their order.
const IN_GRID: [&str; 12] = [
    "ctaid.x", "ctaid.y", "ctaid.z", "nctaid.x", "nctaid.y", "nctaid.z", "tid.x", "tid.y", "tid.z", "ntid.x", "ntid.y",
    "ntid.z",
];

/// Which number of a thread's place in a grid `register.axis` is, by a GPU's names: of `ctaid`, `nctaid`, `tid` and
/// `ntid`, each along `x`, `y` and `z`, the one at this index in that order, so `ctaid.x` is 0 and `tid.y` is 7. `None`
/// for any other name.
pub fn place_in_grid(register: &str, axis: &str) -> Option<usize> {
    IN_GRID.iter().position(|name| name.split_once('.') == Some((register, axis)))
}

/// The name of the number of a thread's place in a grid at `index`, as [`place_in_grid`] counts them: `tid.y` at 7.
pub fn name_in_grid(index: usize) -> Option<&'static str> {
    IN_GRID.get(index).copied()
}

/// Whether `trees`, at any depth, call one of `helpers`, as `name(..)` or `name::<..>(..)`: each name written raw or
/// plain, and no part of a path, an instruction's name or a field.
pub(crate) fn calls_one(trees: &[Tree], helpers: &[String]) -> bool {
    trees.iter().enumerate().any(|(i, tree)| match tree {
        Tree::Group { trees, .. } => calls_one(trees, helpers),
        Tree::Ident { name, .. } => {
            let part = matches!(i.checked_sub(1).and_then(|i| trees.get(i)), Some(Tree::Punct { ch: '.' | ':', .. }));
            let called = matches!(
                trees.get(i + 1..),
                Some(
                    [Tree::Group { delim: Delim::Paren, .. }, ..]
                        | [Tree::Punct { ch: ':', .. }, Tree::Punct { ch: ':', .. }, Tree::Punct { ch: '<', .. }, ..]
                )
            );
            !part && called && helpers.iter().any(|h| unraw(h) == unraw(name))
        }
        _ => false,
    })
}

/// Whether `trees`, at any depth, name what only the threads of a grid have: a number of a thread's place, `ctaid.x`
/// say, as [`place_in_grid`] has them, their block's barrier, `bar.sync`, or its shared memory, a type `shared<..>`.
/// Each name may be written raw or plain.
pub(crate) fn names_grid(trees: &[Tree]) -> bool {
    let punct = |i: usize, c: &[char]| matches!(trees.get(i), Some(Tree::Punct { ch, .. }) if c.contains(ch));
    trees.iter().enumerate().any(|(i, tree)| match tree {
        Tree::Group { trees, .. } => names_grid(trees),
        Tree::Ident { name, .. } => match (unraw(name), trees.get(i + 2)) {
            // `shared<[T; n]>`, `shared<T>` or `shared<T, a>`, wherever the type is written; no comparison reads so.
            ("shared", Some(Tree::Group { delim: Delim::Bracket | Delim::None, .. })) => punct(i + 1, &['<']),
            ("shared", Some(Tree::Ident { .. })) => punct(i + 1, &['<']) && punct(i + 3, &['>', ',']),
            (name, Some(Tree::Ident { name: field, .. })) => {
                let field = unraw(field);
                punct(i + 1, &['.']) && (place_in_grid(name, field).is_some() || (name, field) == ("bar", "sync"))
            }
            _ => false,
        },
        _ => false,
    })
}

/// `trees` as the language reads a type: [`text`], but with each name written raw, at any depth, as the name Rust
/// reads, `[r#f16; 4]` as `[f16; 4]`, and each path that is a primitive's, `core::primitive::u64`, at any depth, as
/// the primitive's name, `u64`, whichever names of it are written raw, `::core::primitive::r#u64` too. A path that
/// goes on from a primitive's, `core::primitive::u64::MAX`, and any other path stay paths, but for the names
/// written raw in them. A lifetime's name begins no path: `&'static ::core::primitive::u8` is `&'static u8`. A
/// keyword written raw is a name too, and stays as written, `r#dyn::Foo`: the readers of the text ask it of the
/// keyword, [`pointer()`] of `dyn` and [`text`] of `const`, `mut` and `for`, and a name that lost its `r#` would be
/// taken for the keyword. So it is for the 48 keywords Rust lets be written raw, the strict and the reserved ones.
/// A weak keyword, `union` say, is a name as it is, and loses its `r#` as any name does.
pub fn read_type(trees: &[Tree]) -> String {
    fn plain(trees: &[Tree]) -> Vec<Tree> {
        let mut out = Vec::with_capacity(trees.len());
        let mut at = 0;
        while let Some(rest @ [first, ..]) = trees.get(at..) {
            // A path is read where it begins, and a lifetime's name begins none.
            let len = if lifetime(trees, at) { 0 } else { path(rest) };
            let read = match rest.get(..len).and_then(primitive) {
                Some((name, n)) if n == len => {
                    out.push(Tree::Ident { name: name.to_string(), space: first.space(), span: first.span() });
                    len
                }
                _ => {
                    let read = len.max(1);
                    for tree in rest.iter().take(read) {
                        let mut tree = tree.clone();
                        match &mut tree {
                            Tree::Ident { name, .. } if !KEYWORDS.contains(&unraw(name)) => {
                                *name = unraw(name).to_string();
                            }
                            Tree::Group { trees, .. } => *trees = plain(trees),
                            _ => {}
                        }
                        out.push(tree);
                    }
                    read
                }
            };
            at += read;
        }
        out
    }
    text(&plain(trees))
}

/// `trees` as Rust writes a type in a message.
///
/// The type's own tokens are spaced as the printer of rustc spaces them, whatever the source has:
/// `*const [usize; 3]`, `(u32, u32)`, `&mut [f32]`, `fn(x: u8) -> u8`, `dyn A + B`, `Item<X> = u8` from
/// `Item<X>=u8` too, and a space before the braces of a macro, `byte! {..}`.
///
/// A macro's fragment of bounds, which arrives as a group of no brackets, `dyn A + B`, is written in parentheses where
/// Rust reads a type of no bounds, behind a `&` or a pointer or after an arrow: `&(dyn A + B)`, `*const (dyn A + B)`
/// and `Fn() -> (dyn A + B) + C`, as the type is when written with them. Rust calls the `+` of `&dyn A + B` ambiguous.
///
/// What is not the type's own is written as the source has it, as the messages of rustc write it: a block,
/// `Marker<{N*2}>` or `Marker<{ N * 2 }>`; the length of an array, `[u8; N*2]`; and the arguments of a macro,
/// `m!(a+b)` or `m!(a + b)`. There is one space where the source has a space, a line break or a comment, and
/// none where it has none. Nothing is worked out here: where the evaluator takes a type apart, it works out the
/// length of an array in it, `[u8; 6]`.
pub fn text(trees: &[Tree]) -> String {
    written(trees, false)
}

/// `trees` as [`text`] writes them. `source` says that they are all written as the source has them.
fn written(trees: &[Tree], source: bool) -> String {
    let mut out = String::new();
    for (i, t) in trees.iter().enumerate() {
        if i > 0 && (if source { t.space() } else { spaced(trees, i) }) {
            out.push(' ');
        }
        match t {
            Tree::Ident { name: s, .. } | Tree::Lit { text: s, .. } => out += s,
            // The length of an array is all that follows its `;`.
            Tree::Punct { ch: ';', .. } if !source => {
                out.push(';');
                if let Some(rest @ [_, ..]) = trees.get(i + 1..) {
                    out += &format!(" {}", written(rest, true));
                }
                break;
            }
            Tree::Punct { ch, .. } => out.push(*ch),
            Tree::Group { delim, trees: inside, space_close, .. } => {
                let (open, close) = match delim {
                    Delim::Paren => ("(", ")"),
                    Delim::Bracket => ("[", "]"),
                    Delim::Brace => ("{", "}"),
                    Delim::None if !source && parenthesized(trees, i, inside) => ("(", ")"),
                    Delim::None => ("", ""),
                };
                // The brackets of a block and of a macro's arguments are as the source has them too.
                let source = source || *delim == Delim::Brace || macro_args(trees, i);
                let pad = |space: bool| if source && space { " " } else { "" };
                let first = inside.first().is_some_and(Tree::space);
                out += &format!("{open}{}{}{}{close}", pad(first), written(inside, source), pad(*space_close));
            }
        }
    }
    out
}

/// Whether `trees[i]`, a group of no brackets, is written in parentheses: `inside`, what it holds, is the bounds of a
/// trait object with a `+` that is no argument's, `dyn A + B`, and it stands where Rust reads a type of no bounds:
/// after a `&`, the name of its lifetime or its `mut`, a pointer's `const` or `mut`, or an arrow, `->`.
fn parenthesized(trees: &[Tree], i: usize, inside: &[Tree]) -> bool {
    let behind = match i.checked_sub(1).and_then(|j| Some((j, trees.get(j)?))) {
        Some((_, Tree::Punct { ch: '&', .. })) => true,
        Some((j, Tree::Punct { ch: '>', .. })) => arrow_head(trees, j),
        Some((j, Tree::Ident { name, .. })) => matches!(name.as_str(), "const" | "mut") || lifetime(trees, j),
        _ => false,
    };
    behind && outside(inside, '+').next().is_some()
}

/// The tree before `trees[i]`, if there is one.
fn before(trees: &[Tree], i: usize) -> Option<&Tree> {
    i.checked_sub(1).and_then(|j| trees.get(j))
}

/// Whether `trees[i]` is the arguments of a macro, `(a + b)` in `m!(a + b)`: a group after a `!`, which in
/// a type is the macro's and no other's.
fn macro_args(trees: &[Tree], i: usize) -> bool {
    matches!(before(trees, i), Some(Tree::Punct { ch: '!', .. }))
}

/// Whether `trees[i]` is the `>` of an arrow, `->`, as in `fn(u8) -> u8`: one operator, whose `>` closes
/// no `<`.
fn arrow_head(trees: &[Tree], i: usize) -> bool {
    matches!(
        i.checked_sub(1).and_then(|j| trees.get(j..=i)),
        Some([Tree::Punct { ch: '-', .. }, Tree::Punct { ch: '>', .. }])
    )
}

/// Whether `trees[i]` is the `>` that ends a binder, as in `for<'a> fn(&'a u8)`: the nearest angle
/// bracket before it is a `<`, and a `for` stands before that.
fn binder_end(trees: &[Tree], i: usize) -> bool {
    let (Some(Tree::Punct { ch: '>', .. }), Some(trees)) = (trees.get(i), trees.get(..i)) else { return false };
    let mut back = trees.iter().rev().skip_while(|t| !matches!(t, Tree::Punct { ch: '<' | '>', .. }));
    matches!(back.next(), Some(Tree::Punct { ch: '<', .. }))
        && matches!(back.next(), Some(Tree::Ident { name, .. }) if name == "for")
}

/// Whether `trees[i]` and the tree after it are a `::`: two colons with no space between them.
fn colons(trees: &[Tree], i: usize) -> bool {
    matches!(trees.get(i..i + 2), Some([Tree::Punct { ch: ':', .. }, Tree::Punct { ch: ':', space: false, .. }]))
}

/// Whether `trees[j]` is a `:` that is not half of a `::`, as in `fn(x: u8)` and `Item: Copy`.
fn colon(trees: &[Tree], j: usize) -> bool {
    matches!(trees.get(j), Some(Tree::Punct { ch: ':', .. })) && !colons(trees, j) && !(j > 0 && colons(trees, j - 1))
}

/// Whether `trees[j]` is the name of a lifetime, as in `&'a [u8]`: a word after a `'`.
fn lifetime(trees: &[Tree], j: usize) -> bool {
    matches!(trees.get(j), Some(Tree::Ident { .. })) && matches!(before(trees, j), Some(Tree::Punct { ch: '\'', .. }))
}

/// Whether `name` is a keyword that a type or a bound follows, as in `*const u8`, `&mut [u8]`, `dyn 'a + A`
/// and `impl (A)`.
fn keyword(name: &str) -> bool {
    matches!(name, "as" | "const" | "dyn" | "impl" | "mut")
}

/// Whether the printer of rustc writes a space between `trees[i - 1]` and `trees[i]`, of a type's own tokens:
/// after a keyword that a type or a bound follows, `dyn`, `impl`, `const`, `mut`, `as`, and before `as`,
/// `<A<'a> as B>::C`; after `,`; after a `:` that is not half of a `::`; after the `>` of a binder,
/// `for<'a> fn(&'a u8)`; between words; after the name of a lifetime, `&'a [u8]`, `&'a !` and `&'a ::b::C`, but
/// not before a `,`, a `>` or the `:` of a bound, `'b: 'a`; on each side of a `+` or a `=` that no operator
/// holds, as in `dyn A + B` and `Item = &u8`; and on each side of an arrow, `fn(u8) -> u8`. The operators that
/// hold a `+` or a `=`, `+=`, `==`, `=>`, `<=` and `..=`, are written close, and so are the two characters of
/// an arrow. A `>` before a `=` is no operator's: it closes the arguments of a name, so `Item<X>=u8` and
/// `Item<X> = u8` are both written `Item<X> = u8`. The braces of a macro have a space before them,
/// `byte! {..}`. Other punctuation and brackets are against the word before them.
fn spaced(trees: &[Tree], i: usize) -> bool {
    // Only a `=` or a `>` after a `=`, and a `=` after a `+`, make an operator: `=&` and `+?` are none, as
    // the `&` after the `=` of `Item=&u8` shows. No operator ends in `+`, and `+=` begins with it; `==` and
    // `=>` begin with `=`, and `+=`, `<=` and `..=` end in it. A `>` before a `=` is no operator's: it closes
    // the arguments of a name, as in `Item<X>=u8`.
    let apart = |j: usize| {
        let next = |chars: &str| matches!(trees.get(j + 1), Some(Tree::Punct { ch, .. }) if chars.contains(*ch));
        match trees.get(j) {
            Some(Tree::Punct { ch: '+', .. }) => !next("="),
            Some(Tree::Punct { ch: '=', .. }) => {
                !next("=>") && !matches!(before(trees, j), Some(Tree::Punct { ch, .. }) if *ch != '>')
            }
            _ => false,
        }
    };
    arrow_head(trees, i - 1)
        || arrow_head(trees, i + 1)
        || binder_end(trees, i - 1)
        || colon(trees, i - 1)
        || apart(i - 1)
        || apart(i)
        || match (before(trees, i), trees.get(i)) {
            (Some(Tree::Ident { name, .. }), _) if keyword(name) => true,
            (_, Some(Tree::Ident { name, .. })) if name == "as" => true,
            (Some(Tree::Ident { .. }), after) if lifetime(trees, i - 1) => {
                !matches!(after, Some(Tree::Punct { ch: ',' | '>', .. })) && !colon(trees, i)
            }
            (Some(Tree::Punct { ch, .. }), after) => {
                *ch == ',' || *ch == '!' && matches!(after, Some(Tree::Group { delim: Delim::Brace, .. }))
            }
            (_, Some(Tree::Punct { .. } | Tree::Group { .. })) => false,
            _ => true,
        }
}

/// Whether `ty`, a type as [`read_type`] gives it, is a pointer, `*const T` or `*mut T`; or why it is
/// not one a machine passes in a register: a pointer to a type with no size is two words, and one
/// to a type kernite cannot read, as `&'static str` is, is refused in the lexer's words. A type that
/// has no size but is named, as `CStr` is, is not told from one that has.
pub fn pointer(ty: &str) -> Result<bool, String> {
    let Some(to) = ty.strip_prefix("*const ").or_else(|| ty.strip_prefix("*mut ")) else {
        return Ok(false);
    };
    // The macro passes a lifetime on as punctuation, where the lexer refuses one in a string, so `to`
    // may not lex: what kernite cannot read is not taken for a word.
    let trees = lex(to).map_err(|e| e.message)?;
    if no_size(&trees) {
        return Err(format!(
            "a pointer to `{to}` has two words, an address and a length or a table, and a kernel's pointer has one"
        ));
    }
    Ok(true)
}

/// The elements `ty`, a type as [`read_type`] gives it, is a reference to, if it is one to an array, `&[f32; 8]`, or to
/// a slice, `&mut [f32]`: whether the reference is `&mut`, then the type of the elements and, for an array, their
/// count, as written. A reference to anything else is none, and so is a reference with a lifetime, `&'a [f32; 8]`.
pub fn array_ref(ty: &str) -> Option<(bool, &str, Option<&str>)> {
    let (write, to) = match ty.strip_prefix("&mut ") {
        Some(to) => (true, to),
        None => (false, ty.strip_prefix('&')?),
    };
    let inside = to.strip_prefix('[')?.strip_suffix(']')?;
    // The `;` of the array itself is outside every bracket of its elements' type, `[[u8; 4]; 8]`, and a slice of
    // arrays, `[[u8; 4]]`, has none outside.
    let mut depth = 0_u32;
    let semicolon = inside.char_indices().find_map(|(at, c)| {
        match c {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            _ => {}
        }
        (c == ';' && depth == 0).then_some(at)
    });
    let split = semicolon.and_then(|at| inside.split_at_checked(at));
    Some(match split.and_then(|(elem, rest)| Some((elem, rest.strip_prefix("; ")?))) {
        Some((elem, len)) => (write, elem, Some(len)),
        None => (write, inside, None),
    })
}

/// The text that [`kernel`](crate::kernel) gives a machine for the elements of a reference to an array or a slice that
/// are a struct of the module that aligns an array, `F8{[f32; 8], 32}`: the struct's name, its array, and what its
/// address is a multiple of, as written. No Rust type is written so, so that no kernel can name such an element but by
/// a struct that Rust lays out as kernite reads it.
pub(crate) fn aligned_name(name: &str, elem: &str, len: usize, align: u64) -> String {
    format!("{name}{{[{elem}; {len}], {align}}}")
}

/// The type `ty` of a parameter as the kernel wrote it: a reference to elements that `aligned_name` wrote as
/// `F8{[f32; 8], 32}` is `&[F8]`, for a machine that refuses a type to say what the kernel wrote. Any other type is as
/// it is.
pub fn as_written(ty: &str) -> String {
    let Some((write, elem, len)) = array_ref(ty) else { return ty.to_string() };
    let Some((name, ..)) = aligned_elem(elem) else { return ty.to_string() };
    let (write, len) = (if write { "mut " } else { "" }, len.map(|len| format!("; {len}")).unwrap_or_default());
    format!("&{write}[{name}{len}]")
}

/// What `elem`, the elements of an [`array_ref`], says of the struct they are, if they are `F8{[f32; 8], 32}` as
/// `aligned_name` writes them: its name, the type of its array's elements, their count and what its address is a
/// multiple of at least; none for any other.
pub fn aligned_elem(elem: &str) -> Option<(&str, &str, u64, u64)> {
    let (name, rest) = elem.split_once('{')?;
    let (array, align) = rest.strip_suffix('}')?.split_once("], ")?;
    let (of, len) = array.strip_prefix('[')?.split_once("; ")?;
    Some((name, of, len.parse().ok()?, align.parse().ok()?))
}

/// Whether the type `ty` has no size: a slice, a `str` or a `dyn`, or a tuple that ends in one.
fn no_size(ty: &[Tree]) -> bool {
    match ty {
        // A slice is brackets with no `;` of their own, `[[u8; 4]]`; an array has one, `[u8; 4]`.
        [Tree::Group { delim: Delim::Bracket, trees, .. }] => {
            !trees.iter().any(|t| matches!(t, Tree::Punct { ch: ';', .. }))
        }
        // Parentheses around one type, `(dyn A + Send)`, are as the type is; a tuple, as its last field.
        [Tree::Group { delim: Delim::Paren, trees, .. }] => no_size(last_field(trees)),
        [Tree::Ident { name, .. }] => name == "str",
        [Tree::Ident { name, .. }, ..] => name == "dyn",
        _ => false,
    }
}

/// The last field of a tuple whose fields are `fields`: what follows the last `,` that neither ends
/// the tuple, `(u8,)`, nor is among the arguments of a type, `Pair<u8, 2>`.
fn last_field(mut fields: &[Tree]) -> &[Tree] {
    if let [rest @ .., Tree::Punct { ch: ',', .. }] = fields {
        fields = rest;
    }
    fields.get(outside(fields, ',').last().map_or(0, |i| i + 1)..).unwrap_or_default()
}

/// The places in `trees` of each `sep` that is the type's own, and not among the arguments of a type in it, as the `,`
/// of `Pair<u8, 2>` is: a `,` between the fields of a tuple, or a `+` between the bounds of a trait object. The `>` of
/// an arrow closes no `<`; nor does one with none open, which Rust refuses.
fn outside(trees: &[Tree], sep: char) -> impl Iterator<Item = usize> {
    let mut open = 0usize;
    trees.iter().enumerate().filter_map(move |(i, t)| match t {
        Tree::Punct { ch: '<', .. } => {
            open += 1;
            None
        }
        Tree::Punct { ch: '>', .. } if !arrow_head(trees, i) => {
            open = open.saturating_sub(1);
            None
        }
        Tree::Punct { ch, .. } if *ch == sep && open == 0 => Some(i),
        _ => None,
    })
}

/// The characters that are punctuation.
const PUNCT: &str = "+-*/%^!&|=<>@.,;:#$?~";

/// Whether a name can start with `c`, as in Rust: `_`, or a character that Unicode says starts an identifier.
pub(crate) fn starts_name(c: char) -> bool {
    c == '_' || unicode::is_xid_start(c)
}

/// Whether `c` is a space, as Rust says: one of Pattern_White_Space, which no version of Unicode changes.
/// `char::is_whitespace` is another set: it has U+00A0 and others that Rust refuses, and lacks U+200E and U+200F.
fn is_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | ' ' | '\u{85}' | '\u{200e}' | '\u{200f}' | '\u{2028}' | '\u{2029}')
}

/// Whether `rest` starts a doc comment, as Rust says: `//!`, `/*!`, `///` that no fourth `/` follows, and `/**` that no
/// third `*` follows. Rust says `/**/` is none, but it holds no CR, so taking it as one changes nothing.
fn is_doc(rest: &str) -> bool {
    rest.starts_with("//!")
        || rest.starts_with("/*!")
        || rest.starts_with("///") && !rest.starts_with("////")
        || rest.starts_with("/**") && !rest.starts_with("/***")
}

/// An error at the first CR before `end` in `text` that no LF follows, as its offset in `text` and what is wrong, where
/// `what` allows none.
fn lone_cr(text: &str, end: usize, what: &str) -> Result<(), (usize, String)> {
    match text
        .match_indices('\r')
        .take_while(|&(i, _)| i < end)
        .find(|&(i, _)| text.as_bytes().get(i + 1) != Some(&b'\n'))
    {
        Some((i, _)) => Err((i, format!("a CR on its own is not allowed in {what}"))),
        None => Ok(()),
    }
}

/// The text of the string literal `lit`, plain, `"a"`, or raw, `r"a"`, as Rust reads it: a raw string's with each CRLF
/// a LF, a plain string's with each escape the character it stands for. An error says what Rust refuses in it, or that
/// `lit` is no string.
pub fn unquote(lit: &str) -> Result<String, String> {
    let raw = lit.strip_prefix('r');
    // What the quotes hold; a raw string has `#`s outside them too.
    let quoted = raw.map_or(lit, |raw| raw.trim_matches('#'));
    let inner = quoted.strip_prefix('"').and_then(|q| q.strip_suffix('"')).ok_or("it is no string")?;
    if raw.is_some() {
        return Ok(inner.replace("\r\n", "\n"));
    }
    unescape(inner).map_err(|(_, message)| message)
}

/// The text that `body`, a plain string between its quotes, says, as Rust reads it: each CRLF is a LF, each escape is
/// the character it stands for, and a `\` that ends a line, with the white space after it, is nothing. An error is the
/// offset in `body` of what Rust refuses, and what is wrong: an escape, at its `\`, and a CR that no LF follows, at the
/// CR, outside the white space that a `\` that ends a line leaves out.
pub(crate) fn unescape(body: &str) -> Result<String, (usize, String)> {
    let mut out = String::new();
    let mut rest = body;
    loop {
        let (from, at) = (body.len() - rest.len(), rest.find('\\').unwrap_or(rest.len()));
        // Up to the character after the `\`: past that, a `\` that ends a line may leave out a CR on its own.
        lone_cr(rest, at + 2, "a string, as in Rust: write `\\r`").map_err(|(cr, message)| (from + cr, message))?;
        let (plain, after) = rest.split_at_checked(at).unwrap_or((rest, ""));
        out.push_str(&plain.replace("\r\n", "\n"));
        let Some(escape) = after.strip_prefix('\\') else { return Ok(out) };
        let (c, len) = escape_of(escape).ok_or_else(|| (from + at, refused(escape)))?;
        out.extend(c);
        rest = escape.get(len..).unwrap_or_default();
    }
}

/// The escape that `rest` begins with, right after its `\`, as Rust reads it: the character it stands for, none for a
/// `\` that ends a line, and how many bytes it takes after the `\`.
fn escape_of(rest: &str) -> Option<(Option<char>, usize)> {
    let first = rest.chars().next()?;
    let one = |c| Some((Some(c), 1));
    match first {
        'n' => one('\n'),
        'r' => one('\r'),
        't' => one('\t'),
        '0' => one('\0'),
        '\\' | '"' | '\'' => one(first),
        'x' => {
            let digits = rest.get(1..3).filter(|d| d.bytes().all(|b| b.is_ascii_hexdigit()))?;
            let byte = u8::from_str_radix(digits, 16).ok().filter(u8::is_ascii)?;
            Some((Some(char::from(byte)), 3))
        }
        'u' => {
            let (digits, _) = rest.strip_prefix("u{")?.split_once('}')?;
            let hex = digits.replace('_', "");
            if digits.starts_with('_') || hex.len() > 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            Some((Some(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?), digits.len() + 3))
        }
        '\n' | '\r' if rest.starts_with('\n') || rest.starts_with("\r\n") => {
            Some((None, rest.len() - rest.trim_start_matches([' ', '\t', '\n', '\r']).len()))
        }
        _ => None,
    }
}

/// What is wrong with the escape that `escape_of` refused, which `escape` begins with, right after its `\`.
fn refused(escape: &str) -> String {
    match escape.chars().next() {
        Some('x') => {
            "`\\x` takes two hex digits, 7f at most, as in Rust: write a greater character as `\\u{80}`".into()
        }
        Some('u') => {
            "`\\u` takes one to six hex digits in braces, as `\\u{e9}`, of a character: not d800 to dfff, and \
             10ffff at most, as in Rust"
                .into()
        }
        other => format!(
            "`\\{}` is no escape, as in Rust: a string has `\\n`, `\\r`, `\\t`, `\\0`, `\\\\`, `\\'`, `\\\"`, `\\x41`, \
             `\\u{{e9}}` and a `\\` that ends a line",
            other.into_iter().flat_map(char::escape_debug).collect::<String>()
        ),
    }
}

/// The tokens of `src`, each spanned by its byte offset, and each with whether a space, a line break or a
/// comment comes before it. Comments are skipped, doc comments too. A name written raw that Rust refuses,
/// `r#self` say, is an error at its `r#`, and so is an `r#` that no name follows. A raw string, `r#"a"#`, is one token,
/// and a string that is never closed, raw or plain, is an error at its start, as is a raw string of more than 255 `#`.
/// A CR that no LF follows is an error at the CR, in a string, plain or raw, and in a doc comment, as Rust says; in any
/// other comment, and in the white space that a `\` that ends a line leaves out, it is taken. A string is its text as
/// the source has it, each CRLF in it too: the parser reads that as a LF, as Rust does. An escape of a plain string
/// that Rust refuses is an error at its `\`. A name is `_` or a character that Unicode says starts an identifier, then
/// each that goes on one, in NFC as Rust reads it, so that each spelling of a name is one `Ident`; a character that is
/// no part of one, `½` after an `a` say, is an error at it. A space is what Rust reads as one, U+0009 to U+000D,
/// U+0020, U+0085, U+200E, U+200F, U+2028 and U+2029. Any other character that no token starts with, U+00A0 say, which
/// looks like a space and is none, is an error at it, shown as Rust shows it, `\u{a0}`, unless it is printable ASCII.
pub fn lex(src: &str) -> Result<Vec<Tree>, Error> {
    Lexer { src, pos: 0 }.trees(None, 0).map(|(trees, _)| trees)
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Lexer<'a> {
    /// The source from here on.
    fn rest(&self) -> &'a str {
        self.src.get(self.pos..).unwrap_or_default()
    }

    /// The source from `from` to here.
    fn since(&self, from: usize) -> &'a str {
        self.src.get(from..self.pos).unwrap_or_default()
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn peek2(&self) -> Option<char> {
        self.rest().chars().nth(1)
    }

    fn span(&self) -> Span {
        Span(self.pos as u32)
    }

    fn error(&self, message: impl Into<String>) -> Error {
        Error { span: self.span(), message: message.into() }
    }

    /// The error at `c`, which no token starts with. `c` is shown as Rust shows it: as it is if it is printable ASCII,
    /// and as `\u{a0}` if it is not, for it may look like another character, a space say.
    fn unexpected(&self, c: char) -> Error {
        let shown = if c.is_ascii_graphic() { c.to_string() } else { c.escape_default().to_string() };
        self.error(format!("unexpected `{shown}`"))
    }

    /// Tokens up to `close`, or to the end of the input if there is none to wait for, `depth`
    /// brackets down; and whether a space comes before the end.
    fn trees(&mut self, close: Option<(char, Span)>, depth: usize) -> Result<(Vec<Tree>, bool), Error> {
        let mut out = vec![];
        loop {
            let before = self.pos;
            self.skip_space()?;
            let space = self.pos > before;
            let span = self.span();
            let Some(c) = self.peek() else {
                return match close {
                    None => Ok((out, space)),
                    Some((ch, open)) => Err(Error { span: open, message: format!("this is never closed by `{ch}`") }),
                };
            };
            match c {
                '(' | '[' | '{' => {
                    nested(depth, span)?;
                    self.pos += 1;
                    let (delim, closer) = match c {
                        '(' => (Delim::Paren, ')'),
                        '[' => (Delim::Bracket, ']'),
                        _ => (Delim::Brace, '}'),
                    };
                    let (trees, space_close) = self.trees(Some((closer, span)), depth + 1)?;
                    out.push(Tree::Group { delim, trees, space, space_close, span });
                }
                ')' | ']' | '}' => {
                    if close.map(|(ch, _)| ch) != Some(c) {
                        return Err(self.unexpected(c));
                    }
                    self.pos += 1;
                    return Ok((out, space));
                }
                '"' => out.push(Tree::Lit { text: self.string()?, space, span }),
                'r' if self.rest().get(1..).is_some_and(|after| after.trim_start_matches('#').starts_with('"')) => {
                    out.push(Tree::Lit { text: self.raw_string()?, space, span });
                }
                '\'' => out.push(Tree::Lit { text: self.char()?, space, span }),
                c if c.is_ascii_digit() => out.push(Tree::Lit { text: self.number(), space, span }),
                c if starts_name(c) => {
                    let start = self.pos;
                    let raw = self.rest().starts_with("r#");
                    if raw {
                        self.pos += 2;
                    }
                    let from = self.pos;
                    while let Some(c) = self.peek().filter(|&c| unicode::is_xid_continue(c)) {
                        self.pos += c.len_utf8();
                    }
                    if raw {
                        let word = self.since(from);
                        if !word.starts_with(starts_name) {
                            return Err(Error { span, message: "`r#` comes before a name, as in `r#u64`".into() });
                        }
                        if never_raw(self.since(start)) {
                            return Err(Error { span, message: format!("`{word}` cannot be written raw") });
                        }
                    }
                    out.push(Tree::Ident { name: unicode::nfc(self.since(start)), space, span });
                }
                c if PUNCT.contains(c) => {
                    self.pos += 1;
                    out.push(Tree::Punct { ch: c, space, span });
                }
                c => return Err(self.unexpected(c)),
            }
        }
    }

    fn skip_space(&mut self) -> Result<(), Error> {
        loop {
            let rest = self.rest();
            let (from, doc) = (self.pos, is_doc(rest));
            if let Some(c) = rest.chars().next()
                && is_space(c)
            {
                self.pos += c.len_utf8();
            } else if rest.starts_with("//") {
                self.pos += rest.find('\n').unwrap_or(rest.len());
            } else if rest.starts_with("/*") {
                let start = self.span();
                let mut depth = 0_usize;
                loop {
                    let rest = self.rest();
                    if rest.starts_with("/*") {
                        depth += 1;
                        self.pos += 2;
                    } else if rest.starts_with("*/") {
                        depth -= 1;
                        self.pos += 2;
                        if depth == 0 {
                            break;
                        }
                    } else if let Some(c) = rest.chars().next() {
                        self.pos += c.len_utf8();
                    } else {
                        return Err(Error { span: start, message: "this comment is never closed".into() });
                    }
                }
            } else {
                return Ok(());
            }
            if doc {
                self.no_lone_cr(from, "a doc comment, as in Rust")?;
            }
        }
    }

    /// An error at the first CR that no LF follows, from `from` to the lexer's place, where `what` allows none.
    fn no_lone_cr(&self, from: usize, what: &str) -> Result<(), Error> {
        lone_cr(self.src.get(from..).unwrap_or_default(), self.pos - from, what)
            .map_err(|(cr, message)| Error { span: Span((from + cr) as u32), message })
    }

    fn string(&mut self) -> Result<String, Error> {
        let (start, span) = (self.pos, self.span());
        self.pos += 1;
        loop {
            match self.peek() {
                None => return Err(Error { span, message: "this string is never closed".into() }),
                Some('\\') => {
                    self.pos += 1;
                    if let Some(c) = self.peek() {
                        self.pos += c.len_utf8();
                    }
                }
                Some('"') => {
                    self.pos += 1;
                    let quoted = self.since(start);
                    let body = quoted.strip_prefix('"').and_then(|q| q.strip_suffix('"')).unwrap_or_default();
                    unescape(body).map_err(|(at, message)| Error { span: Span((start + 1 + at) as u32), message })?;
                    return Ok(quoted.to_string());
                }
                Some(c) => self.pos += c.len_utf8(),
            }
        }
    }

    /// A raw string, `r"a\b"` or `r#"a "b""#`: it has no escape, and it ends at the first `"` that has as many `#`
    /// after it as the `r` has, 255 at most, as in Rust.
    fn raw_string(&mut self) -> Result<String, Error> {
        let (start, span) = (self.pos, self.span());
        let rest = self.src.get(start + 1..).unwrap_or_default();
        let hashes = rest.len() - rest.trim_start_matches('#').len();
        if hashes > 255 {
            return Err(Error { span, message: "a raw string has 255 `#` at most, as in Rust".into() });
        }
        let (close, body) = (format!("\"{}", "#".repeat(hashes)), start + 1 + hashes + 1);
        let Some(len) = self.src.get(body..).and_then(|b| b.find(&close)) else {
            return Err(Error { span, message: "this string is never closed".into() });
        };
        self.pos = body + len + close.len();
        self.no_lone_cr(start, "a raw string, as in Rust")?;
        Ok(self.since(start).to_string())
    }

    fn char(&mut self) -> Result<String, Error> {
        let (start, span) = (self.pos, self.span());
        self.pos += 1;
        if self.peek() == Some('\\') {
            self.pos += 1;
        }
        match self.peek() {
            Some(c) => self.pos += c.len_utf8(),
            None => return Err(self.error("a character literal is never closed")),
        }
        if self.peek() != Some('\'') {
            return Err(Error { span, message: "lifetimes and labels have no place in a kernel".into() });
        }
        self.pos += 1;
        Ok(self.since(start).to_string())
    }

    /// A number as Rust writes it: `16`, `0x3f`, `1_000`, `0.5`, `1e-5`, `8u8`, `2.0f32`. A
    /// `.` after the digits belongs to the number only if a digit follows, so that `0..n` is a
    /// range.
    fn number(&mut self) -> String {
        let start = self.pos;
        let word = |c: char| c == '_' || c.is_ascii_alphanumeric();
        let radix = ["0x", "0o", "0b"].iter().any(|p| self.rest().starts_with(p));
        if radix {
            self.pos += 2;
            while self.peek().is_some_and(word) {
                self.pos += 1;
            }
            return self.since(start).to_string();
        }
        while self.peek().is_some_and(|c| c == '_' || c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.peek() == Some('.') && self.peek2().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
            while self.peek().is_some_and(|c| c == '_' || c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if let Some(rest) = self.rest().strip_prefix(['e', 'E']) {
            let digits = rest.trim_prefix(['+', '-']);
            if digits.starts_with(|c: char| c.is_ascii_digit()) {
                self.pos += 1 + (rest.len() - digits.len());
                while self.peek().is_some_and(|c| c == '_' || c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
        }
        while self.peek().is_some_and(word) {
            self.pos += 1;
        }
        self.since(start).to_string()
    }
}
