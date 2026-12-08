//! The parser: a module's tokens to its items, a body's to statements.

use std::collections::BTreeSet;

use crate::ast::{
    BinOp, Block, Const, Cooperative, Directive, Expr, Fn, Generic, Instances, Item, ItemKind, Module, Param, Ret,
    Shape, Static, Stmt, Struct, Type, UnOp,
};
use crate::token::{Delim, Span, Tree, calls_one, names_grid, path, primitive, read_type, root, text, unraw};
use crate::value::{self, Value, Want};
use crate::{Error, nested};

/// A GPU kernel's tuning directives, as PTX has them: each by its name, what it gives, and an
/// example of it.
const DIRECTIVES: [(&str, &str, &str); 5] = [
    ("maxntid", "the most threads a block has, along x, then y and z", "16, 16"),
    ("reqntid", "the threads a block has, along x, then y and z", "8, 8, 4"),
    ("minnctapersm", "the blocks an SM should hold at once, at least", "2"),
    ("maxnreg", "the most registers a thread may use", "32"),
    ("reqnctapercluster", "the blocks of a cluster, along x", "2"),
];

/// The words that follow `const` where it begins a function: `const fn`, `const unsafe fn`.
const FN_WORDS: [&str; 4] = ["fn", "unsafe", "extern", "async"];

/// What a struct that is refused as the elements of a slice or an array is told to be.
const ALIGNED: &str = "an aligned type is a tuple struct of one array of Rust's numbers and an alignment: \
                       `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`";

/// The most that Rust's `repr(align(..))` takes, 2^29 bytes.
const MOST_ALIGN: u64 = 1 << 29;

/// What the `#[repr(..)]`s of an item say that kernite reads of a struct.
#[derive(Default)]
struct Repr {
    /// Whether one says `packed`, or `packed(2)`.
    packed: bool,
    /// The most that an `align(..)` gives.
    align: Option<u64>,
}

impl Repr {
    /// Reads `rest`, what follows the word `repr` in an attribute, `(C, align(32))`.
    fn add(&mut self, rest: &[Tree]) {
        let [Tree::Group { delim: Delim::Paren, trees, .. }] = rest else { return };
        for (at, tree) in trees.iter().enumerate() {
            match (tree, trees.get(at + 1)) {
                (Tree::Ident { name, .. }, _) if name == "packed" => self.packed = true,
                (Tree::Ident { name, .. }, Some(Tree::Group { delim: Delim::Paren, trees, .. })) if name == "align" => {
                    if let [Tree::Lit { text, .. }] = trees.as_slice()
                        && let Ok(Value::Int(n, _)) = value::literal(text, Want::Any)
                        && let Ok(n) = u64::try_from(n)
                    {
                        self.align = self.align.max(Some(n));
                    }
                }
                _ => {}
            }
        }
    }
}

/// The items of a module, from the tokens inside its braces. Each const, function and static
/// has a name of its own. The first `given` tokens are consts the module takes from another;
/// an item of the module's own that has the name of one is for the caller to refuse, as it can
/// say where they come from.
pub fn module(trees: &[Tree], given: usize) -> Result<Module, Error> {
    match read(trees, given) {
        (module, None) => Ok(module),
        (_, Some(error)) => Err(error),
    }
}

/// The items of a module that kernite reads, from the tokens inside its braces, and the error [`module`]
/// gives, if there is one. A `const` or a `static` it cannot read ends at its `;`, for its value may hold a
/// brace group, as `= { 1 };` does. Any other item ends at its first `;`, or at its first brace group outside
/// `<..>`: a function at its body. The items after it are read as they are. Of items that share a name, it
/// leaves out all but one, as [`module`] refuses them, so that each const, function and static has a name of
/// its own. And it leaves out the statics, if it cannot read an item and reads no function that names an ABI,
/// for the kernels say whose a static is, the process's or the GPU's, and the item may be the one that tells.
pub fn read(trees: &[Tree], given: usize) -> (Module, Option<Error>) {
    let mut p = Parser::new(trees, trees.last().map_or(Span::default(), Tree::span));
    let (mut items, mut error) = (vec![], None);
    while !p.done() {
        let start = p.pos;
        match p.item() {
            Ok(item) => items.push(item),
            Err(e) => {
                error.get_or_insert(e);
                p.pos = start;
                p.skip();
            }
        }
    }
    let abi_seen = items.iter().any(|item| matches!(&item.kind, ItemKind::Fn(f) if f.abi.is_some()));
    if error.is_some() && !abi_seen {
        items.retain(|item| !matches!(item.kind, ItemKind::Static(_)));
    }
    let shared = named_once(&mut items, given);
    place_by_helpers(trees, &mut items);
    (Module { items, rust: false }, error.or(shared))
}

/// Says of each function of `items` that it names what only a grid's threads have if a helper it calls does, at any
/// depth: a helper is compiled where it is called, so what it names, its caller does.
fn place_by_helpers(trees: &[Tree], items: &mut [Item]) {
    loop {
        let placed: Vec<String> = items
            .iter()
            .filter_map(|item| match &item.kind {
                ItemKind::Fn(f) if f.abi.is_none() && f.names_grid => Some(f.name.clone()),
                _ => None,
            })
            .collect();
        let mut more = false;
        for item in items.iter_mut() {
            if let ItemKind::Fn(f) = &mut item.kind
                && !f.names_grid
                && trees.get(item.tokens.clone()).is_some_and(|trees| calls_one(trees, &placed))
            {
                (f.names_grid, more) = (true, true);
            }
        }
        if !more {
            return;
        }
    }
}

/// Leaves out of `items` each const, function and static that another has the name of, but for the
/// consts of the first `given` tokens, and says why, at the name of the first. Of two, the static
/// is the one in the way, else the function, else the second.
fn named_once(items: &mut Vec<Item>, given: usize) -> Option<Error> {
    // Each item's first token, name, where the name is, and kind, a number to order them by and its name. Of two
    // items of a name, the one of the later kind is in the way, else the later one.
    let named: Vec<_> = items
        .iter()
        .filter_map(|item| {
            let (name, span, kind) = match &item.kind {
                ItemKind::Const(c) => (c.name.as_str(), c.span, (0, "constant")),
                ItemKind::Fn(f) => (f.name.as_str(), f.span, (1, "function")),
                ItemKind::Static(s) => (s.name.as_str(), s.span, (2, "static")),
                ItemKind::Struct(_) | ItemKind::Other => return None,
            };
            Some((item.tokens.start, name, span, kind))
        })
        .collect();
    let (mut way, mut error) = (vec![], None);
    for &(at, name, span, kind) in &named {
        for &(from, same, _, other) in &named {
            if from >= given && same == name && (other, from) < (kind, at) {
                let which = if other == kind { "another" } else { "a" };
                let message = format!("`{name}` names {which} {} of the module as well", other.1);
                error.get_or_insert(Error { span, message });
                way.push(at);
                break;
            }
        }
    }
    items.retain(|item| !way.contains(&item.tokens.start));
    error
}

/// What a generic that is a type is refused with: `<T>`, and `impl` in a parameter's type or the result's, which
/// in a parameter makes the function generic over a type, and in the result hides one.
const GENERICS: &str = "a function's generics are values, as in `<const N: usize>`";

/// The binary operators, longest first where one starts another, with their precedence.
const BINARY: &[(&str, BinOp, u8)] = &[
    ("||", BinOp::OrOr, 1),
    ("&&", BinOp::AndAnd, 2),
    ("==", BinOp::Eq, 3),
    ("!=", BinOp::Ne, 3),
    ("<=", BinOp::Le, 3),
    (">=", BinOp::Ge, 3),
    ("<<", BinOp::Shl, 7),
    (">>", BinOp::Shr, 7),
    ("<", BinOp::Lt, 3),
    (">", BinOp::Gt, 3),
    ("|", BinOp::Or, 4),
    ("^", BinOp::Xor, 5),
    ("&", BinOp::And, 6),
    ("+", BinOp::Add, 8),
    ("-", BinOp::Sub, 8),
    ("*", BinOp::Mul, 9),
    ("/", BinOp::Div, 9),
    ("%", BinOp::Rem, 9),
];

struct Parser<'a> {
    trees: &'a [Tree],
    pos: usize,
    /// Where errors at the end point.
    end: Span,
}

impl<'a> Parser<'a> {
    fn new(trees: &'a [Tree], end: Span) -> Self {
        Parser { trees, pos: 0, end }
    }

    fn done(&self) -> bool {
        self.pos >= self.trees.len()
    }

    fn peek(&self) -> Option<&'a Tree> {
        self.trees.get(self.pos)
    }

    fn peek_at(&self, n: usize) -> Option<&'a Tree> {
        self.trees.get(self.pos + n)
    }

    /// The tokens from here on.
    fn rest(&self) -> &'a [Tree] {
        self.trees.get(self.pos..).unwrap_or_default()
    }

    /// The tokens from `from` to here.
    fn since(&self, from: usize) -> &'a [Tree] {
        self.trees.get(from..self.pos).unwrap_or_default()
    }

    /// Where the token `at` is: where errors at the end point, if there is none.
    fn span_at(&self, at: usize) -> Span {
        self.trees.get(at).map_or(self.end, Tree::span)
    }

    fn span(&self) -> Span {
        self.span_at(self.pos)
    }

    fn bump(&mut self) -> Option<&'a Tree> {
        let t = self.peek();
        self.pos += 1;
        t
    }

    fn error<T>(&self, message: impl Into<String>) -> Result<T, Error> {
        Err(Error { span: self.span(), message: message.into() })
    }

    /// What the next token is, for messages.
    fn found(&self) -> String {
        match self.peek() {
            None => "the end".into(),
            Some(t) => format!("`{}`", text(std::slice::from_ref(t))),
        }
    }

    fn is_ident(&self, name: &str) -> bool {
        matches!(self.peek(), Some(Tree::Ident { name: n, .. }) if n == name)
    }

    fn eat_ident(&mut self, name: &str) -> bool {
        let yes = self.is_ident(name);
        if yes {
            self.pos += 1;
        }
        yes
    }

    fn ident(&mut self) -> Result<(String, Span), Error> {
        match self.peek() {
            Some(Tree::Ident { name, span, .. }) => {
                self.pos += 1;
                Ok((unraw(name).to_string(), *span))
            }
            _ => self.error(format!("expected a name, found {}", self.found())),
        }
    }

    /// A type that is a name, `u64`, or a path, `core::primitive::u64`, as [`read_type`] gives it: a generic's, or the
    /// one a cast is to.
    fn path_type(&mut self) -> Result<String, Error> {
        let from = self.pos;
        match path(self.rest()) {
            0 => Ok(self.ident()?.0),
            len => {
                self.pos += len;
                Ok(read_type(self.since(from)))
            }
        }
    }

    /// Whether the next tokens are the punctuation `op`, joined as one operator: with no space between.
    fn is_op(&self, op: &str) -> bool {
        op.chars().enumerate().all(
            |(i, c)| matches!(self.peek_at(i), Some(Tree::Punct { ch, space, .. }) if *ch == c && (i == 0 || !*space)),
        )
    }

    fn eat_op(&mut self, op: &str) -> bool {
        let yes = self.is_op(op);
        if yes {
            self.pos += op.chars().count();
        }
        yes
    }

    fn expect_op(&mut self, op: &str) -> Result<(), Error> {
        if self.eat_op(op) { Ok(()) } else { self.error(format!("expected `{op}`, found {}", self.found())) }
    }

    fn group(&mut self, delim: Delim) -> Option<(&'a [Tree], Span)> {
        match self.peek() {
            Some(Tree::Group { delim: d, trees, span, .. }) if *d == delim => {
                self.pos += 1;
                Some((trees, *span))
            }
            _ => None,
        }
    }

    /// The item of the tokens from `start` to here.
    fn made(&self, start: usize, kind: ItemKind) -> Item {
        Item { tokens: start..self.pos, span: self.span_at(start), kind }
    }

    fn item(&mut self) -> Result<Item, Error> {
        let start = self.pos;
        // The module's own attribute, `#![..]`, passes through where it is.
        if self.is_op("#")
            && matches!(self.peek_at(1), Some(Tree::Punct { ch: '!', .. }))
            && matches!(self.peek_at(2), Some(Tree::Group { delim: Delim::Bracket, .. }))
        {
            self.pos += 3;
            return Ok(self.made(start, ItemKind::Other));
        }
        let (mut instances, mut cooperative, mut directives, mut inline) = (None, None, vec![], None);
        let mut repr = Repr::default();
        while self.is_op("#") && matches!(self.peek_at(1), Some(Tree::Group { delim: Delim::Bracket, .. })) {
            if let Some(Tree::Group { trees, .. }) = self.peek_at(1)
                && let [Tree::Ident { name, span, .. }, rest @ ..] = trees.as_slice()
            {
                // Rust reads an attribute's name written raw, `r#instances`, as the name.
                let name = unraw(name);
                inline = inline.or_else(|| inline_in(trees));
                let at = |message: &str| Err(Error { span: *span, message: message.into() });
                let tokens = self.pos..self.pos + 2;
                match name {
                    "instances" => {
                        let [Tree::Group { delim: Delim::Paren, trees: values, .. }] = rest else {
                            return at(
                                "`#[instances(..)]` lists what a function is compiled for, as in `#[instances(4, 8)]`",
                            );
                        };
                        if instances.is_some() {
                            return at(
                                "a function has one `#[instances(..)]`, which lists each instance it is compiled for",
                            );
                        }
                        instances = Some(Instances { values: args(values)?, span: *span, tokens });
                    }
                    "cooperative" => {
                        if !rest.is_empty() {
                            return at(
                                "`#[cooperative]` takes nothing: it says that a GPU kernel's blocks wait for each \
                                 other",
                            );
                        }
                        if cooperative.is_some() {
                            return at("a kernel has one `#[cooperative]`");
                        }
                        cooperative = Some(Cooperative { span: *span, tokens });
                    }
                    // `.maxnctapersm` is gone from PTX 2.1 on, and `ptxas` refuses it: the name is what is
                    // wrong, in whatever form it is written and on whatever it is.
                    "maxnctapersm" => {
                        return at(
                            "PTX has no `.maxnctapersm` from 2.1 on; `#[minnctapersm(..)]` gives the blocks an SM \
                             should hold at once, at least",
                        );
                    }
                    "repr" => repr.add(rest),
                    _ => {
                        if let Some(&(_, what, example)) = DIRECTIVES.iter().find(|(d, ..)| *d == name) {
                            let [Tree::Group { delim: Delim::Paren, trees: values, .. }] = rest else {
                                return at(&format!("`#[{name}(..)]` gives {what}, as in `#[{name}({example})]`"));
                            };
                            if directives.iter().any(|d: &Directive| d.name == name) {
                                return at(&format!("a kernel has one `#[{name}(..)]`"));
                            }
                            directives.push(Directive {
                                name: name.to_string(),
                                values: args(values)?,
                                span: *span,
                                tokens,
                            });
                        }
                    }
                }
            }
            self.pos += 2;
        }
        let attrs = start..self.pos;
        let misplaced = instances
            .as_ref()
            .map(|i| Error {
                span: i.span,
                message: "`#[instances(..)]` goes on a function that names an ABI, which it lists the instances of"
                    .into(),
            })
            .or(cooperative.as_ref().map(|c| Error {
                span: c.span,
                message: "`#[cooperative]` goes on a GPU kernel whose blocks wait for each other, `extern \
                          \"ptx-kernel\"`"
                    .into(),
            }))
            .or(directives.first().map(|d| Error {
                span: d.span,
                message: format!("`#[{}(..)]` goes on a GPU kernel, `extern \"ptx-kernel\"`", d.name),
            }));
        // Only a function and a static refuse it: another item is Rust's, and Rust says what is wrong.
        let inline = inline.map(|span| Error {
            span,
            message: "a helper is always inlined, and nothing else is: `#[inline]` changes nothing kernite \
                      compiles"
                .into(),
        });
        let head = self.pos;
        if self.eat_ident("pub") {
            self.group(Delim::Paren);
        }
        if self.eat_ident("static") {
            if let Some(e) = misplaced.or(inline) {
                return Err(e);
            }
            let s = self.static_rest(attrs, head..self.pos - 1)?;
            return Ok(self.made(start, ItemKind::Static(s)));
        }
        let qualifier =
            |t: Option<&Tree>| matches!(t, Some(Tree::Ident { name, .. }) if FN_WORDS.contains(&name.as_str()));
        if self.is_ident("const") && !qualifier(self.peek_at(1)) {
            if let Some(e) = misplaced {
                return Err(e);
            }
            self.pos += 1;
            let c = self.const_rest()?;
            return Ok(self.made(start, ItemKind::Const(c)));
        }
        let qualifiers = self.pos;
        let mut abi = None;
        let mut unsafe_fn = false;
        loop {
            if self.eat_ident("const") || self.eat_ident("async") {
                continue;
            }
            if self.eat_ident("unsafe") {
                unsafe_fn = true;
                continue;
            }
            if self.is_ident("extern") {
                let span = self.span();
                self.pos += 1;
                abi = Some(match self.peek() {
                    Some(Tree::Lit { text, span, .. }) if is_string(text) => {
                        self.pos += 1;
                        (unquote(text, *span)?, *span)
                    }
                    _ => ("C".to_string(), span),
                });
                continue;
            }
            break;
        }
        if self.eat_ident("fn") {
            // A helper may be `const`: kernite runs it while the kernel compiles. The error is at
            // the first word refused.
            let refused = self.since(qualifiers).iter().find_map(|t| match t {
                Tree::Ident { name, span, .. } if name == "async" => {
                    Some((*span, "a function runs when it is called, so it is not `async`"))
                }
                Tree::Ident { name, span, .. } if name == "const" && abi.is_some() => Some((
                    *span,
                    "a function that names an ABI runs on its machine, never while Rust compiles, so it is not \
                     `const`",
                )),
                _ => None,
            });
            if let Some((span, message)) = refused {
                return Err(Error { span, message: message.into() });
            }
            if let Some(e) = inline {
                return Err(e);
            }
            let f = self.function(attrs, (instances, cooperative, directives), head..self.pos - 1, abi, unsafe_fn)?;
            return Ok(self.made(start, ItemKind::Fn(f)));
        }
        if let Some(e) = misplaced {
            return Err(e);
        }
        // A struct is Rust's as it is, and read for the kernels that take slices and arrays of it.
        if self.is_ident("struct") {
            let from = self.pos;
            self.pos += 1;
            let kind = match self.ident() {
                Ok((name, span)) => {
                    let shape = self.shape(&name, &repr);
                    ItemKind::Struct(Struct { name, span, shape })
                }
                Err(_) => ItemKind::Other,
            };
            self.pos = from;
            self.skip();
            return Ok(self.made(start, kind));
        }
        // Anything else ends at its first `;`, or at its first brace group outside `<..>`, as `impl Foo<{ 3 }> {..}`
        // does at its body. An item cut short there, as `use a::{b, c};` is, goes on as another; they pass through
        // in order all the same.
        self.pos = qualifiers;
        self.skip();
        Ok(self.made(start, ItemKind::Other))
    }

    /// What follows the name of a struct, as the elements of a slice or an array of it need: `(pub [f32; 8]);`, and
    /// the alignment the `#[repr(..)]`s give; or why it is not one.
    fn shape(&mut self, name: &str, repr: &Repr) -> Result<Shape, String> {
        let Some((inner, span)) = self.group(Delim::Paren) else {
            let why = if self.is_op("<") {
                "is generic, which has no size known now"
            } else {
                "is no tuple struct of one field"
            };
            return Err(format!("`{name}` {why}: {ALIGNED}"));
        };
        let mut field = Parser::new(inner, span);
        if field.eat_ident("pub") {
            field.group(Delim::Paren);
        }
        let ty = field.ty(1).map_err(|e| e.message)?;
        field.eat_op(",");
        if !field.done() {
            return Err(format!("`{name}` has more than one field: {ALIGNED}"));
        }
        let Type::Array(elem, len, _) = ty else {
            return Err(format!("`{name}`'s field is no array, `[f32; 8]`: {ALIGNED}"));
        };
        let Type::Name(elem, _) = *elem else {
            return Err(format!("`{name}`'s array holds no number of Rust's, as `[f32; 8]` does: {ALIGNED}"));
        };
        if repr.packed {
            return Err(format!("`{name}` is `repr(packed)`, which lays its field out at any address: {ALIGNED}"));
        }
        let Some(align) = repr.align else {
            return Err(format!(
                "`{name}` has no `repr(align(..))`, which says what its address is a multiple of: {ALIGNED}"
            ));
        };
        if !align.is_power_of_two() || align > MOST_ALIGN {
            return Err(format!(
                "`{name}` aligns to {align} bytes, which is no power of 2 up to 2^29, as Rust says: {ALIGNED}"
            ));
        }
        Ok(Shape { elem, len, align })
    }

    /// Skips to the end of an item. A `const` or a `static` ends at its first `;`, for its value may hold a brace
    /// group. Any other item ends at its first `;`, or at its first brace group outside `<..>`, where a const
    /// argument may hold one: a function ends at its body.
    fn skip(&mut self) {
        let mut words = self.rest().iter().filter_map(|t| match t {
            Tree::Ident { name, .. } if name != "pub" => Some(name.as_str()),
            _ => None,
        });
        let valued = match words.next() {
            Some("static") => true,
            Some("const") => !matches!(words.next(), Some(word) if FN_WORDS.contains(&word)),
            _ => false,
        };
        // How many `<` are open. The `>` of `->` closes none.
        let mut open = 0usize;
        while !self.done() {
            if self.eat_op("->") {
                continue;
            }
            match self.bump() {
                Some(Tree::Punct { ch: ';', .. }) => break,
                Some(Tree::Punct { ch: '<', .. }) => open += 1,
                Some(Tree::Punct { ch: '>', .. }) => open = open.saturating_sub(1),
                Some(Tree::Group { delim: Delim::Brace, .. }) if !valued && open == 0 => break,
                _ => {}
            }
        }
    }

    /// What follows `const`: `NAME: TYPE = VALUE;`.
    fn const_rest(&mut self) -> Result<Const, Error> {
        let (name, span) = self.ident()?;
        self.expect_op(":")?;
        let ty = self.ty(1)?;
        self.expect_op("=")?;
        let value = self.expr()?;
        self.expect_op(";")?;
        Ok(Const { name, span, ty, value })
    }

    /// What follows `static`: `NAME: TYPE;` or `NAME: TYPE = VALUE;`.
    fn static_rest(&mut self, attrs: std::ops::Range<usize>, vis: std::ops::Range<usize>) -> Result<Static, Error> {
        if self.is_ident("mut") {
            return self.error(
                "a static of the module is memory, and its type says what writes it, as in `static COUNTS: \
                 global<[u32; 16]>;`: it takes no `mut`",
            );
        }
        let (name, span) = self.ident()?;
        self.expect_op(":")?;
        let ty = self.ty(1)?;
        let value = if self.eat_op("=") { Some(self.expr()?) } else { None };
        self.expect_op(";")?;
        Ok(Static { attrs, vis, name, span, ty, value })
    }

    fn function(
        &mut self,
        attrs: std::ops::Range<usize>,
        (instances, cooperative, directives): (Option<Instances>, Option<Cooperative>, Vec<Directive>),
        head: std::ops::Range<usize>,
        abi: Option<(String, Span)>,
        unsafe_fn: bool,
    ) -> Result<Fn, Error> {
        let (name, span) = self.ident()?;
        let mut generics = vec![];
        if self.eat_op("<") {
            while !self.eat_op(">") {
                if !self.eat_ident("const") {
                    return self.error(GENERICS);
                }
                let (name, span) = self.ident()?;
                self.expect_op(":")?;
                let ty = self.path_type()?;
                generics.push(Generic { name, span, ty });
                if !self.eat_op(",") {
                    self.expect_op(">")?;
                    break;
                }
            }
        }
        let params_at = self.pos;
        let Some((inner, _)) = self.group(Delim::Paren) else {
            return self.error(format!("expected `(`, found {}", self.found()));
        };
        let params = params(inner)?;
        // A name binds once among a function's generics and parameters, as in Rust; `_` binds none.
        let mut seen = BTreeSet::new();
        let names = generics.iter().map(|g| (&g.name, g.span)).chain(params.iter().map(|p| (&p.name, p.span)));
        for (name, span) in names {
            if name != "_" && !seen.insert(name) {
                return Err(Error {
                    span,
                    message: format!("`{name}` names another parameter of the function as well"),
                });
            }
        }
        let ret = if self.eat_op("->") {
            let (from, span) = (self.pos, self.span());
            // The result ends at its `where`, at its body, or at the `;` of a function with none. A block among
            // the arguments of a name in it, `Foo<{ 3 }>`, is none of them. Nor are the braces of a macro,
            // `byte!{ _ }`, which come right after the `!` of its name. The `!` of never follows the arrow,
            // `-> !`, a keyword, `*const !`, or a lifetime, `&'a !`: it is no macro's, and the braces after it are
            // the body. A lifetime is a `'` and the name that follows it.
            self.skip_ty(1, |p| {
                let macro_args = matches!(
                    p.since(0),
                    [.., before, Tree::Ident { name, .. }, Tree::Punct { ch: '!', .. }]
                        if name != "const" && name != "mut" && !matches!(before, Tree::Punct { ch: '\'', .. })
                );
                let body = matches!(p.peek(), Some(Tree::Group { delim: Delim::Brace, .. })) && !macro_args;
                p.is_ident("where") || p.is_op(";") || body
            })?;
            no_impl(self.since(from))?;
            Some(Ret { ty: read_type(self.since(from)), span, tokens: from..self.pos })
        } else {
            None
        };
        if self.is_ident("where") {
            return self.error("a kernel has no `where`");
        }
        let Some((body, span_body)) = self.group(Delim::Brace) else {
            return self.error(format!("a kernel is written in its body, and `{name}` has none"));
        };
        let names_grid = names_grid(body);
        let body = block(body, span_body);
        Ok(Fn {
            attrs,
            instances,
            cooperative,
            directives,
            names_grid,
            head,
            abi,
            unsafe_fn,
            name,
            span,
            generics,
            params,
            params_at,
            ret,
            body,
        })
    }

    /// A type, at level `open` of the type it is in, 1 if it is the outer one. `[T; N]` and
    /// `Name<T>` hold a level more.
    fn ty(&mut self, open: usize) -> Result<Type, Error> {
        // The tokens of a macro's fragment are one type, as brackets make them.
        if let Some((inner, span)) = self.group(Delim::None) {
            let mut p = Parser::new(inner, span);
            let ty = p.ty(open)?;
            p.finish()?;
            return Ok(ty);
        }
        // A reference to an array, `&[T; N]` or `&mut [T; N]`, whose length is worked out as an array's is. Any other
        // reference is read as a name below.
        let from = self.pos;
        if self.eat_op("&") {
            let write = self.eat_ident("mut");
            if matches!(self.peek(), Some(Tree::Group { delim: Delim::Bracket, .. })) {
                let array = self.ty(open)?;
                if matches!(array, Type::Array(..)) {
                    return Ok(Type::Ref(write, Box::new(array), self.span_at(from)));
                }
            }
            self.pos = from;
        }
        if let Some((inner, span)) = self.group(Delim::Bracket) {
            nested(open, span)?;
            let mut p = Parser::new(inner, span);
            let elem = p.ty(open + 1)?;
            if p.done() {
                return Ok(Type::Slice(Box::new(elem), span));
            }
            p.expect_op(";")?;
            let len = p.expr()?;
            p.finish()?;
            return Ok(Type::Array(Box::new(elem), len, span));
        }
        // `for<'a> fn(&'a u8)` begins with a binder, not with the name of a type: it is read whole below.
        if let Some(first @ Tree::Ident { name, span, .. }) = self.peek()
            && name != "for"
            && matches!(self.peek_at(1), Some(Tree::Punct { ch: '<', .. }))
        {
            nested(open, *span)?;
            let head = read_type(std::slice::from_ref(first));
            self.pos += 2;
            let mut args = vec![];
            while !self.eat_op(">") {
                args.push(self.ty(open + 1)?);
                if !self.eat_op(",") {
                    self.expect_op(">")?;
                    break;
                }
            }
            return Ok(Type::Generic(head, args, *span));
        }
        let (from, span) = (self.pos, self.span());
        self.skip_ty(open, |p| ["=", ";", ","].iter().any(|op| p.is_op(op)))?;
        if from == self.pos {
            return self.error(format!("expected a type, found {}", self.found()));
        }
        Ok(Type::Name(read_type(self.since(from)), span))
    }

    /// Goes past the tokens of a type, at level `open` of the type it is in, to the first that `ends` it, or to the
    /// `>` that closes the arguments the type is in. The arguments of a name in it, `*const Foo<u8>`, end at their
    /// own `>`, and `ends` is not asked inside them. A level starts at the name, as `Name<T>` above does.
    fn skip_ty(&mut self, open: usize, ends: fn(&Self) -> bool) -> Result<(), Error> {
        let from = self.pos;
        let mut angles = 0;
        while !self.done() && (angles > 0 || !(self.is_op(">") || ends(self))) {
            if self.is_op("<") {
                nested(open + angles, self.since(from).last().map_or(self.span(), Tree::span))?;
                angles += 1;
            } else if self.is_op(">") {
                angles -= 1;
            } else if self.is_op("->") {
                // The arrow of a function's type, `fn(u8) -> u8`, is one operator: its `>` neither ends the
                // type nor closes a `<`.
                self.pos += 1;
            }
            self.pos += 1;
        }
        Ok(())
    }

    fn finish(&self) -> Result<(), Error> {
        if self.done() { Ok(()) } else { self.error(format!("unexpected {}", self.found())) }
    }

    /// `let (a, b): (T, U);` declares a variable of each type, and `let (a, b) = (x, y);`
    /// names each value: so many `let`s, in order.
    fn lets(&mut self, inner: &'a [Tree], span: Span) -> Result<Vec<Stmt>, Error> {
        self.pos += 2;
        let mut p = Parser::new(inner, span);
        let mut names = vec![];
        while !p.done() {
            p.eat_ident("mut");
            names.push(p.ident()?);
            if !p.done() {
                p.expect_op(",")?;
            }
        }
        let n = names.len();
        let tuple = |p: &mut Self, what: &str| -> Result<(&'a [Tree], Span), Error> {
            match p.group(Delim::Paren) {
                Some((inner, span)) => Ok((inner, span)),
                None => p.error(format!("expected the {what} of {n} names in parentheses, found {}", p.found())),
            }
        };
        let mut tys = vec![None; n];
        if self.eat_op(":") {
            let (inner, span) = tuple(self, "types")?;
            let mut p = Parser::new(inner, span);
            let mut given = vec![];
            while !p.done() {
                given.push(Some(p.ty(1)?));
                if !p.done() {
                    p.expect_op(",")?;
                }
            }
            if given.len() != n {
                return Err(Error { span, message: format!("{n} names, and {} types for them", given.len()) });
            }
            tys = given;
        }
        let mut values = vec![None; n];
        if self.eat_op("=") {
            let (inner, span) = tuple(self, "values")?;
            let given = args(inner)?;
            if given.len() != n {
                return Err(Error { span, message: format!("{n} names, and {} values for them", given.len()) });
            }
            values = given.into_iter().map(Some).collect();
        }
        self.expect_op(";")?;
        let lets = names.into_iter().zip(tys).zip(values);
        Ok(lets.map(|(((name, span), ty), value)| Stmt::Let { name, span, ty, value }).collect())
    }

    fn stmt(&mut self) -> Result<Stmt, Error> {
        if self.eat_ident("let") {
            self.eat_ident("mut");
            let (name, span) = self.ident()?;
            let ty = if self.eat_op(":") { Some(self.ty(1)?) } else { None };
            let value = if self.eat_op("=") { Some(self.expr()?) } else { None };
            self.expect_op(";")?;
            return Ok(Stmt::Let { name, span, ty, value });
        }
        if self.eat_ident("const") {
            return Ok(Stmt::Const(self.const_rest()?));
        }
        if self.eat_ident("for") {
            let (var, span) = self.ident()?;
            if !self.eat_ident("in") {
                return self.error(format!("expected `in`, found {}", self.found()));
            }
            let iter = self.expr()?;
            let body = self.braced()?;
            return Ok(Stmt::For { var, span, iter, body });
        }
        if self.is_ident("if") {
            return self.if_stmt();
        }
        if matches!(self.peek(), Some(Tree::Group { delim: Delim::Brace, .. })) {
            return Ok(Stmt::Block(self.braced()?));
        }
        if let Some(Tree::Ident { name, span, .. }) = self.peek()
            && ["while", "loop", "match", "return", "break", "continue"].contains(&name.as_str())
        {
            return Err(Error {
                span: *span,
                message: format!("a kernel has no `{name}`: loops are labels and jumps, and `for` is unrolled"),
            });
        }
        let e = self.expr()?;
        if !self.done() {
            self.expect_op(";")?;
        }
        Ok(Stmt::Expr(e))
    }

    /// An `if` and the `else if`s and `else` after it, each nested in the one before. They are read
    /// in a loop, and not by a call for each, so that a long row of them is no deeper to the parser
    /// than one.
    fn if_stmt(&mut self) -> Result<Stmt, Error> {
        let (cond, then, span) = self.link(1)?;
        let mut links = vec![];
        let ending = loop {
            if !self.eat_ident("else") {
                break None;
            }
            if !self.is_ident("if") {
                break Some(Box::new(Stmt::Block(self.braced()?)));
            }
            links.push(self.link(links.len() + 2)?);
        };
        let otherwise = links
            .into_iter()
            .rev()
            .fold(ending, |otherwise, (cond, then, span)| Some(Box::new(Stmt::If { cond, then, otherwise, span })));
        Ok(Stmt::If { cond, then, otherwise, span })
    }

    /// An `if` with its condition and its block, `depth` links down its chain, and where it is.
    fn link(&mut self, depth: usize) -> Result<(Expr, Block, Span), Error> {
        let span = self.span();
        nested(depth, span)?;
        self.pos += 1;
        Ok((self.expr()?, self.braced()?, span))
    }

    fn braced(&mut self) -> Result<Block, Error> {
        match self.group(Delim::Brace) {
            Some((trees, span)) => block(trees, span),
            None => self.error(format!("expected `{{`, found {}", self.found())),
        }
    }

    /// An expression, which nests no deeper than the most.
    fn expr(&mut self) -> Result<Expr, Error> {
        let e = self.range()?;
        tall(&e, 0)?;
        Ok(e)
    }

    fn range(&mut self) -> Result<Expr, Error> {
        let lo = self.binary(0)?;
        let span = self.span();
        let inclusive = if self.eat_op("..=") {
            true
        } else if self.eat_op("..") {
            false
        } else {
            return Ok(lo);
        };
        let hi = self.binary(0)?;
        Ok(Expr::Range { lo: Box::new(lo), hi: Box::new(hi), inclusive, span })
    }

    /// Operators of precedence `min` and up, left to right.
    fn binary(&mut self, min: u8) -> Result<Expr, Error> {
        let mut lhs = self.cast()?;
        let mut chained = 0;
        while let Some(&(op_text, op, prec)) = BINARY.iter().find(|(t, ..)| self.is_op(t)) {
            if prec < min {
                break;
            }
            let span = self.span();
            chained += 1;
            nested(chained, span)?;
            self.pos += op_text.len();
            let rhs = self.binary(prec + 1)?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs), span);
        }
        Ok(lhs)
    }

    fn cast(&mut self) -> Result<Expr, Error> {
        let mut e = self.unary()?;
        let mut chained = 0;
        while self.is_ident("as") {
            let span = self.span();
            chained += 1;
            nested(chained, span)?;
            self.pos += 1;
            let ty = self.path_type()?;
            e = Expr::Cast(Box::new(e), ty, span);
        }
        Ok(e)
    }

    /// The `-`s and `!`s before an expression, and it. They are read in a loop, and not by a call
    /// for each, so that a long row of them is no deeper to the parser than one.
    fn unary(&mut self) -> Result<Expr, Error> {
        let mut ops = vec![];
        loop {
            let span = self.span();
            let op = if self.is_op("-") {
                UnOp::Neg
            } else if self.is_op("!") && !self.is_op("!=") {
                UnOp::Not
            } else {
                break;
            };
            ops.push((op, span));
            nested(ops.len(), span)?;
            self.pos += 1;
        }
        let e = self.primary()?;
        let e = self.postfix(e)?;
        Ok(ops.into_iter().rev().fold(e, |e, (op, span)| Expr::Unary(op, Box::new(e), span)))
    }

    /// The path that begins with `first`, whose name `span` is at, and goes on by `::`: `u32::MAX`. `first` is empty
    /// for a path that begins with a `::`, `::core::f32::consts::PI`.
    fn path_from(&mut self, first: &str, span: Span) -> Result<Expr, Error> {
        let mut path = vec![first.to_string()];
        while self.is_op("::") && matches!(self.peek_at(2), Some(Tree::Ident { .. })) {
            self.pos += 2;
            path.push(self.ident()?.0);
        }
        Ok(Expr::Path(path, span))
    }

    fn primary(&mut self) -> Result<Expr, Error> {
        let span = self.span();
        // A path that begins with a primitive's, `core::primitive::u32::MAX`, is read from the primitive's name, if it
        // ends there or with a name more. One that goes on by two, `core::primitive::f32::consts::PI`, is no path of
        // Rust's, and is read as it is written.
        let here = self.rest();
        if let Some((name, len)) = primitive(here).filter(|&(_, len)| path(here) <= len + 3) {
            self.pos += len;
            return self.path_from(name, span);
        }
        // A path from the root of a library with a `::` before it, `::core::f32::consts::PI`, is read whole.
        if self.is_op("::") && root(self.rest()).is_some() {
            return self.path_from("", span);
        }
        let Some(t) = self.bump() else {
            return Err(Error { span, message: "expected an expression, found the end".into() });
        };
        match t {
            Tree::Lit { text, span, .. } if is_string(text) => Ok(Expr::Str(unquote(text, *span)?, *span)),
            Tree::Lit { text, span, .. } if text.starts_with('\'') => {
                Err(Error { span: *span, message: format!("a kernel has no use for the character {text}") })
            }
            Tree::Lit { text, span, .. } => Ok(Expr::Lit(text.clone(), *span)),
            Tree::Ident { name, span, .. } if name == "true" || name == "false" => {
                Ok(Expr::Bool(name == "true", *span))
            }
            Tree::Ident { name, span, .. } => self.path_from(unraw(name), *span),
            // The tokens of a macro's fragment are one operand, as parentheses make them.
            Tree::Group { delim: Delim::Paren | Delim::None, trees, span, .. } => {
                let mut p = Parser::new(trees, *span);
                if p.done() {
                    return Ok(Expr::Tuple(vec![], *span));
                }
                let first = p.expr()?;
                if p.done() {
                    return Ok(Expr::Paren(Box::new(first), *span));
                }
                let mut items = vec![first];
                while p.eat_op(",") && !p.done() {
                    items.push(p.expr()?);
                }
                p.finish()?;
                Ok(Expr::Tuple(items, *span))
            }
            Tree::Group { delim: Delim::Bracket, trees, span, .. } => {
                let mut p = Parser::new(trees, *span);
                if p.done() {
                    return Ok(Expr::Array(vec![], *span));
                }
                let first = p.expr()?;
                if p.eat_op(";") {
                    let len = p.expr()?;
                    p.finish()?;
                    return Ok(Expr::Repeat(Box::new(first), Box::new(len), *span));
                }
                let mut items = vec![first];
                while p.eat_op(",") && !p.done() {
                    items.push(p.expr()?);
                }
                p.finish()?;
                Ok(Expr::Array(items, *span))
            }
            Tree::Group { delim: Delim::Brace, span, .. } => {
                Err(Error { span: *span, message: "a block is a statement, not a value".into() })
            }
            Tree::Punct { ch, span, .. } => {
                Err(Error { span: *span, message: format!("expected an expression, found `{ch}`") })
            }
        }
    }

    fn postfix(&mut self, mut e: Expr) -> Result<Expr, Error> {
        let mut chained = 0;
        loop {
            if self.is_op(".") && !self.is_op("..") {
                self.pos += 1;
                if let Some(Tree::Lit { text, span, .. }) = self.peek() {
                    return Err(Error {
                        span: *span,
                        message: format!(
                            "a word after a dot starts with a letter or `_`: `.{text}` is written `._{text}`"
                        ),
                    });
                }
                let (name, span) = self.ident()?;
                e = match self.group(Delim::Paren) {
                    Some((trees, _)) => Expr::Method { recv: Box::new(e), name, args: args(trees)?, span },
                    None => Expr::Field(Box::new(e), name, span),
                };
            } else if let Some((trees, span)) = self.group(Delim::Bracket) {
                let mut p = Parser::new(trees, span);
                let index = p.expr()?;
                p.finish()?;
                e = Expr::Index(Box::new(e), Box::new(index), span);
            } else if let Some((trees, _)) = self.group(Delim::Paren) {
                let span = e.span();
                e = Expr::Call { func: Box::new(e), generics: vec![], args: args(trees)?, span };
            } else if self.is_op("::") && matches!(self.peek_at(2), Some(Tree::Punct { ch: '<', .. })) {
                self.pos += 3;
                let generics = self.generic_args()?;
                let span = e.span();
                e = match self.group(Delim::Paren) {
                    Some((trees, _)) => Expr::Call { func: Box::new(e), generics, args: args(trees)?, span },
                    None => Expr::Instance { func: Box::new(e), generics, span },
                };
            } else if self.is_op("::") && matches!(e, Expr::Field(..)) {
                return self.error("a word of a name is joined to the next by `__`, which PTX writes `::`: `L2__64B`");
            } else {
                return Ok(e);
            }
            chained += 1;
            nested(chained, e.span())?;
        }
    }

    /// What follows `::<`: literals, names and `{ expressions }`, up to `>`.
    fn generic_args(&mut self) -> Result<Vec<Expr>, Error> {
        let mut out = vec![];
        while !self.eat_op(">") {
            let arg = if let Some((trees, span)) = self.group(Delim::Brace) {
                let mut p = Parser::new(trees, span);
                let e = p.expr()?;
                p.finish()?;
                e
            } else if self.is_op("-") {
                self.unary()?
            } else {
                self.primary()?
            };
            out.push(arg);
            if !self.eat_op(",") {
                self.expect_op(">")?;
                break;
            }
        }
        Ok(out)
    }
}

/// Nothing, if `e` nests within the most, with `open` levels around it; else why not, where the
/// first level past it starts.
fn tall(e: &Expr, open: usize) -> Result<(), Error> {
    nested(open, e.span())?;
    let next = open + 1;
    match e {
        Expr::Lit(..) | Expr::Str(..) | Expr::Bool(..) | Expr::Path(..) => Ok(()),
        Expr::Field(a, ..) | Expr::Unary(_, a, _) | Expr::Paren(a, _) | Expr::Cast(a, ..) => tall(a, next),
        Expr::Index(a, b, _) | Expr::Binary(_, a, b, _) | Expr::Repeat(a, b, _) => {
            tall(a, next).and_then(|()| tall(b, next))
        }
        Expr::Range { lo, hi, .. } => tall(lo, next).and_then(|()| tall(hi, next)),
        Expr::Array(xs, _) | Expr::Tuple(xs, _) => xs.iter().try_for_each(|x| tall(x, next)),
        Expr::Instance { func, generics, .. } => {
            tall(func, next).and_then(|()| generics.iter().try_for_each(|x| tall(x, next)))
        }
        Expr::Call { func, generics, args, .. } => {
            tall(func, next).and_then(|()| generics.iter().chain(args).try_for_each(|x| tall(x, next)))
        }
        Expr::Method { recv, args, .. } => tall(recv, next).and_then(|()| args.iter().try_for_each(|x| tall(x, next))),
    }
}

/// The statements in a block.
fn block(trees: &[Tree], span: Span) -> Result<Block, Error> {
    let mut p = Parser::new(trees, span);
    let mut stmts = vec![];
    while !p.done() {
        if p.eat_op(";") {
            continue;
        }
        if p.is_ident("let")
            && let Some(&Tree::Group { delim: Delim::Paren, ref trees, span, .. }) = p.peek_at(1)
        {
            stmts.extend(p.lets(trees, span)?);
        } else {
            stmts.push(p.stmt()?);
        }
    }
    Ok(Block { stmts, span })
}

/// Where the `inline` is that the attribute `meta`, the tokens in its brackets, is or gives by `cfg_attr(..)`, nested
/// or not: `inline`, `inline(never)`, `cfg_attr(p, inline)`. Of a `cfg_attr(..)` the first is its condition, and the
/// rest are attributes.
fn inline_in(meta: &[Tree]) -> Option<Span> {
    match meta {
        [Tree::Ident { name, span, .. }, ..] if unraw(name) == "inline" => Some(*span),
        [Tree::Ident { name, .. }, Tree::Group { delim: Delim::Paren, trees, .. }] if unraw(name) == "cfg_attr" => {
            trees.split(|t| matches!(t, Tree::Punct { ch: ',', .. })).skip(1).find_map(inline_in)
        }
        _ => None,
    }
}

/// Arguments, separated by commas.
fn args(trees: &[Tree]) -> Result<Vec<Expr>, Error> {
    let mut p = Parser::new(trees, trees.last().map_or(Span::default(), Tree::span));
    let mut out = vec![];
    while !p.done() {
        out.push(p.expr()?);
        if !p.done() {
            p.expect_op(",")?;
        }
    }
    Ok(out)
}

/// A function's parameters: `name: type`, separated by commas.
fn params(trees: &[Tree]) -> Result<Vec<Param>, Error> {
    let mut p = Parser::new(trees, trees.last().map_or(Span::default(), Tree::span));
    let mut out = vec![];
    while !p.done() {
        p.eat_ident("mut");
        let (name, span) = p.ident()?;
        p.expect_op(":")?;
        let from = p.pos;
        let ty = p.ty(1)?;
        no_impl(p.since(from))?;
        out.push(Param { name, span, ty });
        if !p.done() {
            p.expect_op(",")?;
        }
    }
    Ok(out)
}

/// Refuses an `impl` in the type of a parameter or the result, wherever in it, as `<T>` is, at the `impl`: in a
/// parameter it makes the function generic over a type, and in the result it hides one.
fn no_impl(trees: &[Tree]) -> Result<(), Error> {
    for tree in trees {
        match tree {
            Tree::Ident { name, span, .. } if name == "impl" => {
                return Err(Error { span: *span, message: GENERICS.to_string() });
            }
            Tree::Group { trees, .. } => no_impl(trees)?,
            _ => {}
        }
    }
    Ok(())
}

/// Whether the literal `lit` is a string, plain, `"a"`, or raw, `r"a"`: no other literal begins with a `"` or an `r`.
fn is_string(lit: &str) -> bool {
    lit.starts_with(['"', 'r'])
}

/// A string literal's text, as Rust reads it, or the error at its `span`.
fn unquote(lit: &str, span: Span) -> Result<String, Error> {
    crate::token::unquote(lit).map_err(|message| Error { span, message })
}
