//! A module of kernels as the parser reads it: items, statements, expressions.

use std::ops::Range;

use crate::Error;
use crate::token::Span;

/// The items of a module, in order.
#[derive(Clone, Debug)]
pub struct Module {
    /// Each item.
    pub items: Vec<Item>,
    /// Whether Rust reads the module as well, as it reads a module of kernels or of consts: it says which paths it
    /// has, so kernite takes the path of a constant that it has a value for, and Rust refuses one it has not. Else
    /// kernite reads the module alone, as it reads text, and refuses that path itself.
    pub rust: bool,
}

impl Module {
    /// The place among its items of the one that writes `span`: the last that starts at or before it, and the first for
    /// a place before them all.
    pub fn item_at(&self, span: Span) -> usize {
        self.items.iter().rposition(|item| item.span <= span).unwrap_or(0)
    }
}

/// An item, and the tokens it spans by index into the module's tokens.
#[derive(Clone, Debug)]
pub struct Item {
    /// Its tokens, attributes included.
    pub tokens: Range<usize>,
    /// Where its first token is.
    pub span: Span,
    /// What it is.
    pub kind: ItemKind,
}

impl Item {
    /// Its name, if it is a const, a function or a static.
    pub fn name(&self) -> Option<&str> {
        match &self.kind {
            ItemKind::Const(c) => Some(&c.name),
            ItemKind::Fn(f) => Some(&f.name),
            ItemKind::Static(s) => Some(&s.name),
            ItemKind::Struct(_) | ItemKind::Other => None,
        }
    }
}

/// What an item is.
#[derive(Clone, Debug)]
pub enum ItemKind {
    /// A constant, which the kernels read at compile time and the module keeps.
    Const(Const),
    /// A kernel if it names an ABI, else a helper, inlined where it is called.
    Fn(Fn),
    /// Memory of the module's, which its kernels name, and which keeps what they write from one
    /// launch to the next.
    Static(Static),
    /// A struct, which Rust has as it is. A kernel may take slices and arrays of one that aligns an array of Rust's
    /// numbers, `#[repr(C, align(32))] pub struct F8(pub [f32; 8]);`: [`Struct::shape`] is what is read of it.
    Struct(Struct),
    /// Anything else: Rust that passes through.
    Other,
}

/// `struct NAME(..);`, as a kernel takes the elements of a slice or an array of it, if it is of the one form kernite
/// reads: a tuple struct of one array, aligned.
#[derive(Clone, Debug)]
pub struct Struct {
    /// Its name.
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// What kernite reads of it, or what is wrong with it, said where a kernel takes it: the struct is Rust's as it is,
    /// and Rust is no worse for a kernel that takes none of its kind.
    pub shape: Result<Shape, String>,
}

/// What `#[repr(align(32))] struct F8([f32; 8]);` says: the array its one field is, and what its address is a multiple
/// of at least.
#[derive(Clone, Debug)]
pub struct Shape {
    /// The type of the array's elements: `f32`.
    pub elem: String,
    /// How many elements it has.
    pub len: Expr,
    /// What `align(..)` gives: the struct's address is a multiple of this, or of its array's elements' bytes where
    /// that is more.
    pub align: u64,
}

/// `const NAME: TYPE = VALUE;`.
#[derive(Clone, Debug)]
pub struct Const {
    /// Its name.
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// Its type.
    pub ty: Type,
    /// Its value.
    pub value: Expr,
}

/// `static NAME: TYPE;`, or `static NAME: TYPE = VALUE;`: memory of the module's, of a type of
/// the machine's, `global<[u32; 16]>`, which each of its kernels names, and which holds `VALUE`
/// until something writes it, or zeros.
#[derive(Clone, Debug)]
pub struct Static {
    /// Its outer attributes, doc comments among them, by index into the module's tokens.
    pub attrs: Range<usize>,
    /// Its visibility, `pub` or `pub(..)`, by index into the module's tokens; none if empty.
    pub vis: Range<usize>,
    /// Its name.
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// Its type.
    pub ty: Type,
    /// What it holds until something writes it, if it says.
    pub value: Option<Expr>,
}

/// A function: a kernel or a helper.
#[derive(Clone, Debug)]
pub struct Fn {
    /// Its outer attributes, doc comments among them, by index into the module's tokens.
    pub attrs: Range<usize>,
    /// Its `#[instances(..)]`, among them, if it has one.
    pub instances: Option<Instances>,
    /// Its `#[cooperative]`, among them, if it has one.
    pub cooperative: Option<Cooperative>,
    /// Its tuning directives, `#[maxntid(..)]` and the like, among them, in the order written.
    pub directives: Vec<Directive>,
    /// Whether its body, or that of a helper it calls, at any depth, names what only the threads of a grid have, where
    /// one is, `ctaid.x` say, as [`place_in_grid`](crate::place_in_grid) has the names, their barrier, `bar.sync`, or
    /// shared memory: wherever it is written, whatever runs. An x86 kernel that does runs on a grid.
    pub names_grid: bool,
    /// What comes before `fn`: visibility, `unsafe`, `extern "abi"`.
    pub head: Range<usize>,
    /// The ABI it names, which makes it a kernel for the machine that ABI belongs to.
    pub abi: Option<(String, Span)>,
    /// Whether it is an `unsafe fn`.
    pub unsafe_fn: bool,
    /// Its name.
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// Its const parameters: its compile-time arguments.
    pub generics: Vec<Generic>,
    /// Its parameters.
    pub params: Vec<Param>,
    /// The index of the parameters' group among the module's tokens.
    pub params_at: usize,
    /// What it returns.
    pub ret: Option<Ret>,
    /// Its body, or why it does not parse: the rest of the module is read all the same.
    pub body: Result<Block, Error>,
}

/// `#[instances(4, 8)]`: the compile-time arguments a function that names an ABI is compiled
/// for, each instance its own kernel. For more than one generic, each instance gives them in
/// parentheses, `#[instances((16, 8), (32, 8))]`.
#[derive(Clone, Debug)]
pub struct Instances {
    /// Each instance's arguments, as written.
    pub values: Vec<Expr>,
    /// Where `instances` is.
    pub span: Span,
    /// The attribute's tokens, by index into the module's tokens: Rust has no such attribute,
    /// so it is not passed on.
    pub tokens: Range<usize>,
}

/// `#[maxntid(16, 16)]`, `#[reqntid(..)]`, `#[minnctapersm(2)]`, `#[maxnreg(32)]` or
/// `#[reqnctapercluster(2)]`: how a GPU kernel's blocks are sized, its registers used and its
/// blocks run in clusters, as the PTX directives of the same names say.
#[derive(Clone, Debug)]
pub struct Directive {
    /// Its name: `maxntid`.
    pub name: String,
    /// What it gives, as written: values known now.
    pub values: Vec<Expr>,
    /// Where `name` is.
    pub span: Span,
    /// The attribute's tokens, by index into the module's tokens: Rust has no such attribute,
    /// so it is not passed on.
    pub tokens: Range<usize>,
}

/// `#[cooperative]`: a GPU kernel whose blocks wait for each other at `grid.sync()`, so that the GPU runs them all at
/// once.
#[derive(Clone, Debug)]
pub struct Cooperative {
    /// Where `cooperative` is.
    pub span: Span,
    /// The attribute's tokens, by index into the module's tokens: Rust has no such attribute,
    /// so it is not passed on.
    pub tokens: Range<usize>,
}

/// `const N: usize` among a function's generics.
#[derive(Clone, Debug)]
pub struct Generic {
    /// Its name.
    pub name: String,
    /// Where it is.
    pub span: Span,
    /// Its type.
    pub ty: String,
}

/// A parameter.
#[derive(Clone, Debug)]
pub struct Param {
    /// Its name.
    pub name: String,
    /// Where its name is.
    pub span: Span,
    /// Its type.
    pub ty: Type,
}

/// What a function returns.
#[derive(Clone, Debug)]
pub struct Ret {
    /// The type, as Rust writes it.
    pub ty: String,
    /// Where it is.
    pub span: Span,
    /// Its tokens, by index into the module's tokens.
    pub tokens: Range<usize>,
}

/// A type: a name, an array of variables, `[ymm; N]`, a reference to an array, `&[f32; N]`, or a name with arguments,
/// `shared<[f32; 256], 16>`.
#[derive(Clone, Debug)]
pub enum Type {
    /// A type by its name, as Rust writes it: `ymm`, `*const f32`, `*const [usize; 3]`.
    Name(String, Span),
    /// `&[elem; len]` or `&mut [elem; len]`, a reference to an array: whether it is `&mut`, and the array, whose length
    /// is worked out where the type is read.
    Ref(bool, Box<Type>, Span),
    /// `[elem; len]`.
    Array(Box<Type>, Expr, Span),
    /// `[elem]`, of a length the program learns when it runs.
    Slice(Box<Type>, Span),
    /// `name<args>`, its arguments types or values: `shared<[f32; 256], 16>`.
    Generic(String, Vec<Type>, Span),
}

impl Type {
    /// Where it is.
    pub fn span(&self) -> Span {
        match self {
            Type::Name(_, span)
            | Type::Ref(_, _, span)
            | Type::Array(_, _, span)
            | Type::Slice(_, span)
            | Type::Generic(_, _, span) => *span,
        }
    }
}

/// Statements in braces, which scope the names and labels declared in them.
#[derive(Clone, Debug)]
pub struct Block {
    /// The statements.
    pub stmts: Vec<Stmt>,
    /// Where the block opens.
    pub span: Span,
}

/// A statement.
#[derive(Clone, Debug)]
pub enum Stmt {
    /// `let v: T;` declares a variable, `let a: [T; N];` as many, `let k = value;` names a value
    /// or a variable.
    Let {
        /// The name.
        name: String,
        /// Where it is.
        span: Span,
        /// The type.
        ty: Option<Type>,
        /// The value.
        value: Option<Expr>,
    },
    /// `const K: T = value;`.
    Const(Const),
    /// `for k in range { .. }`, unrolled.
    For {
        /// The name each element takes.
        var: String,
        /// Where it is.
        span: Span,
        /// What it runs over.
        iter: Expr,
        /// The body.
        body: Block,
    },
    /// `if cond { .. } else { .. }`: at compile time if `cond` is a value, by predicate if it is
    /// a variable.
    If {
        /// The condition.
        cond: Expr,
        /// What runs if it holds.
        then: Block,
        /// What runs if it does not.
        otherwise: Option<Box<Stmt>>,
        /// Where it is.
        span: Span,
    },
    /// `{ .. }`.
    Block(Block),
    /// An instruction, a helper's call, `label(name)` or `note("..")`.
    Expr(Expr),
}

/// A unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    /// `-`.
    Neg,
    /// `!`.
    Not,
}

/// A binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    /// `+`.
    Add,
    /// `-`.
    Sub,
    /// `*`.
    Mul,
    /// `/`.
    Div,
    /// `%`.
    Rem,
    /// `<<`.
    Shl,
    /// `>>`.
    Shr,
    /// `&`.
    And,
    /// `|`.
    Or,
    /// `^`.
    Xor,
    /// `==`.
    Eq,
    /// `!=`.
    Ne,
    /// `<`.
    Lt,
    /// `<=`.
    Le,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
    /// `&&`.
    AndAnd,
    /// `||`.
    OrOr,
}

/// An expression: a value at compile time, or an operand.
#[derive(Clone, Debug)]
pub enum Expr {
    /// A number, as written.
    Lit(String, Span),
    /// A string.
    Str(String, Span),
    /// `true` or `false`.
    Bool(bool, Span),
    /// A name, or `a::b`.
    Path(Vec<String>, Span),
    /// `base.name`: a view of a variable, or part of an instruction's name.
    Field(Box<Expr>, String, Span),
    /// `base[index]`.
    Index(Box<Expr>, Box<Expr>, Span),
    /// `func::<generics>`: the instance of a function that names an ABI, for an instruction
    /// that names it.
    Instance {
        /// The function.
        func: Box<Expr>,
        /// Its compile-time arguments.
        generics: Vec<Expr>,
        /// Where it is.
        span: Span,
    },
    /// `func(args)` or `func::<generics>(args)`.
    Call {
        /// What is called.
        func: Box<Expr>,
        /// Its compile-time arguments.
        generics: Vec<Expr>,
        /// Its arguments.
        args: Vec<Expr>,
        /// Where it is.
        span: Span,
    },
    /// `recv.name(args)`.
    Method {
        /// What it is called on.
        recv: Box<Expr>,
        /// The method.
        name: String,
        /// Its arguments.
        args: Vec<Expr>,
        /// Where the method's name is.
        span: Span,
    },
    /// `-a`, `!a`.
    Unary(UnOp, Box<Expr>, Span),
    /// `a op b`, spanned at the operator.
    Binary(BinOp, Box<Expr>, Box<Expr>, Span),
    /// `lo..hi`, `lo..=hi`.
    Range {
        /// Where it starts.
        lo: Box<Expr>,
        /// Where it ends.
        hi: Box<Expr>,
        /// Whether `hi` is in it.
        inclusive: bool,
        /// Where it is.
        span: Span,
    },
    /// `[a, b, ..]`: an array, or an address.
    Array(Vec<Expr>, Span),
    /// `[value; len]`.
    Repeat(Box<Expr>, Box<Expr>, Span),
    /// `(a)`.
    Paren(Box<Expr>, Span),
    /// `(a, b, ..)`, `(a,)` or `()`: operands taken together, as a vector, or none.
    Tuple(Vec<Expr>, Span),
    /// `a as T`.
    Cast(Box<Expr>, String, Span),
}

impl Expr {
    /// Where it is.
    pub fn span(&self) -> Span {
        match self {
            Expr::Lit(_, s)
            | Expr::Str(_, s)
            | Expr::Bool(_, s)
            | Expr::Path(_, s)
            | Expr::Field(_, _, s)
            | Expr::Index(_, _, s)
            | Expr::Instance { span: s, .. }
            | Expr::Call { span: s, .. }
            | Expr::Method { span: s, .. }
            | Expr::Unary(_, _, s)
            | Expr::Binary(_, _, _, s)
            | Expr::Range { span: s, .. }
            | Expr::Array(_, s)
            | Expr::Repeat(_, _, s)
            | Expr::Paren(_, s)
            | Expr::Tuple(_, s)
            | Expr::Cast(_, _, s) => *s,
        }
    }
}
