//! What a proof of a grid's kernel found of it, written as a certificate that Lean checks against the rules of `lean/`:
//! the kernel's flow, with what each way says, the facts that hold at each item, each access of the memory it is lent,
//! the part of each pointer's memory that a thread has, the numbers that must not wrap, and what the launcher checks.
//! The checker is `Kernite.Certificate` of `lean/`.

use std::collections::BTreeMap;
use std::fmt::Write;

use kernite_core::{Item, Program};

use crate::numbers::{Poly, Term};
use crate::proof::{Atom, Proof, Quantity, Requirement, Why};

/// A number of a certificate.
type Number = Poly<Term<Atom>>;

/// A load or a store of the memory a pointer is lent, for a certificate: `name`, what it is said to be, at item `at` of
/// the body, under
/// `guard`, what holds where it runs and does not before it, moves `bytes` at `offset` bytes from pointer parameter
/// `pointer`, at a multiple of `need` bytes.
#[derive(Clone, Debug)]
pub struct Lent {
    /// What it is, for what is said of it.
    pub name: String,
    /// Its item.
    pub at: usize,
    /// What holds where it runs, if it has a guard.
    pub guard: Option<Number>,
    /// The pointer parameter, by its place among the parameters.
    pub pointer: usize,
    /// The bytes from where the pointer points.
    pub offset: Number,
    /// The bytes it moves.
    pub bytes: i128,
    /// The bytes its address must be a multiple of.
    pub need: i128,
    /// Whether it writes.
    pub write: bool,
}

/// What a proof of a grid's kernel found of it: see [`Certificate::lean`]. Item `i` of the body is its place `2 * i`,
/// and what runs under its guard, if it is an access with one, place `2 * i + 1`.
#[derive(Clone, Debug)]
pub struct Certificate {
    /// The items of the body.
    items: usize,
    /// Each way from one place to the next, with what holds on it.
    edges: BTreeMap<(usize, usize), Vec<Number>>,
    /// What holds at the place of each item that a way comes to.
    facts: Vec<(usize, Vec<Number>)>,
    pointers: BTreeMap<usize, (i128, i128, bool)>,
    accesses: Vec<Lent>,
    numbers: Vec<(String, usize, Number, u32)>,
}

impl Certificate {
    /// The certificate of `p`, whose ways say what `says` says, as [`facts`](crate::facts) takes it, and at whose items
    /// `held` holds.
    pub fn new<Op>(
        p: &Program<Op>,
        says: impl Fn(usize) -> [Option<Number>; 2],
        held: &[Option<Vec<Number>>],
    ) -> Certificate {
        let items = p.body.len();
        let labels: BTreeMap<u32, usize> = p
            .body
            .iter()
            .enumerate()
            .filter_map(|(i, item)| match item {
                Item::Label(l) => Some((l.0, i)),
                _ => None,
            })
            .collect();
        // What holds at each item: at a label or a note, what holds at the instruction after it.
        let mut at: Vec<Option<&Vec<Number>>> = vec![None; items];
        let mut next = None;
        for (i, item) in p.body.iter().enumerate().rev() {
            if let Item::Inst(_) = item {
                next = held.get(i).and_then(Option::as_ref);
            }
            if let Some(slot) = at.get_mut(i) {
                *slot = next;
            }
        }
        let mut edges: BTreeMap<(usize, usize), Vec<Number>> = BTreeMap::new();
        let mut way = |from: usize, to: usize, said: Option<Number>| ways(&mut edges, 2 * from, 2 * to, said);
        for (i, item) in p.body.iter().enumerate() {
            if at.get(i).is_none_or(Option::is_none) {
                continue;
            }
            let Item::Inst(inst) = item else {
                way(i, i + 1, None);
                continue;
            };
            let [taken, on] = says(i);
            let branch = matches!(inst.flow, kernite_core::Flow::Branch(_));
            for label in inst.flow.labels() {
                if let Some(&to) = labels.get(&label.0) {
                    way(i, to, taken.clone().filter(|_| branch));
                }
            }
            if inst.flow.falls_through() && i + 1 < items {
                way(i, i + 1, on);
            }
        }
        let facts = at.iter().enumerate().filter_map(|(i, held)| Some((2 * i, (*held)?.clone()))).collect();
        Certificate { items, edges, facts, pointers: BTreeMap::new(), accesses: vec![], numbers: vec![] }
    }

    /// Pointer parameter `i`, to elements of `size` bytes, each at a multiple of `align`, which the kernel may write if
    /// `writable`.
    pub fn pointer(&mut self, i: usize, size: i128, align: i128, writable: bool) {
        self.pointers.insert(i, (size, align, writable));
    }

    /// A load or a store of the memory a pointer is lent. One with a guard runs at a place of its own, after what the
    /// guard says.
    pub fn access(&mut self, access: Lent) {
        let at = 2 * access.at;
        if let Some(guard) = &access.guard
            && !self.edges.contains_key(&(at, at + 1))
        {
            ways(&mut self.edges, at, at + 1, Some(guard.clone()));
            if access.at + 1 < self.items {
                ways(&mut self.edges, at + 1, at + 2, None);
            }
            let mut there = self.held(at).to_vec();
            there.push(guard.clone());
            self.facts.push((at + 1, there));
        }
        self.accesses.push(access);
    }

    /// A number that the instruction `name` at item `at` works out, which must not wrap past what `bits` bits hold.
    pub fn works(&mut self, name: &str, at: usize, number: &Number, bits: u32) {
        self.numbers.push((format!("`{name}` at item {at}"), at, number.clone(), bits));
    }

    /// The certificate as a module of Lean, of the kernel `name`, whose parts `proof` kept and whose launches hold
    /// `requires`; a GPU kernel's if `gpu`, whose accesses are of whole elements besides.
    pub fn lean(&self, name: &str, proof: &Proof, requires: &[Requirement], gpu: bool) -> String {
        let mut out = String::new();
        let edges = self.edges.iter().map(|(&(from, to), says)| format!("⟨{from}, {to}, {}⟩", self.polys(says)));
        let edges: Vec<String> = edges.collect();
        let facts = self.facts.iter().filter(|(_, held)| !held.is_empty());
        let facts: Vec<String> = facts.map(|(at, held)| format!("({at}, {})", self.polys(held))).collect();
        let most = self.pointers.keys().next_back().map_or(0, |&i| i + 1);
        let pointers: Vec<String> = (0..most)
            .map(|i| {
                let (size, align, writable) = self.pointers.get(&i).copied().unwrap_or((1, 1, false));
                format!("⟨{size}, {align}, {writable}⟩")
            })
            .collect();
        let accesses: Vec<String> = self
            .accesses
            .iter()
            .map(|a| {
                format!(
                    "⟨\"{} at item {}\", {}, {}, {}, {}, {}, {}⟩",
                    a.name,
                    a.at,
                    2 * a.at + usize::from(a.guard.is_some()),
                    a.pointer,
                    self.poly(&a.offset),
                    a.bytes,
                    a.need,
                    a.write
                )
            })
            .collect();
        let parts: Vec<String> = proof
            .parts()
            .map(|(pointer, shift, axes, order)| {
                let axes: Vec<String> =
                    axes.iter().map(|(t, b)| format!("⟨{}, {}⟩", self.poly(t), self.poly(b))).collect();
                let order: Vec<String> = order.iter().map(u8::to_string).collect();
                format!("({pointer}, ⟨{}, {}, [{}]⟩)", self.poly(shift), axes.join(", "), order.join(", "))
            })
            .collect();
        let (conditions, laid) = conditions(requires);
        let numbers: Vec<String> = self
            .numbers
            .iter()
            .map(|(name, at, number, bits)| format!("⟨\"{name}\", {}, {}, {bits}⟩", 2 * at, self.poly(number)))
            .collect();
        let list = |items: &[String]| format!("[{}]", items.join(",\n    "));
        let _ = write!(
            out,
            "import Kernite.Certificate\nopen Kernite Kernite.Certificate\n\n\
             /- `{name}`, as kernite proved it. -/\n\
             namespace Certified\n\n\
             def certificate : Grid := {{\n\
             \x20 entry := 0\n\
             \x20 edges := {}\n\
             \x20 facts := {}\n\
             \x20 pointers := {}\n\
             \x20 accesses := {}\n\
             \x20 parts := {}\n\
             \x20 conditions := {conditions}\n\
             \x20 laid := {laid}\n\
             \x20 numbers := {} }}\n\n\
             /- Where this reports nothing, `Grid.sound` says the kernel is safe. -/\n\
             #eval Check.report (certificate.checks {gpu})\n\n\
             end Certified\n",
            list(&edges),
            list(&facts),
            list(&pointers),
            list(&accesses),
            list(&parts),
            list(&numbers),
        );
        out
    }

    /// What holds at place `at`.
    fn held(&self, at: usize) -> &[Number] {
        self.facts.iter().find(|(place, _)| *place == at).map_or(&[], |(_, held)| held)
    }

    /// `p`, a number of the kernel's, as Lean writes it: each loop and each number of its own by the item it is of.
    fn poly(&self, p: &Number) -> String {
        let terms: Vec<String> = p
            .terms()
            .map(|(atoms, c)| {
                let atoms: Vec<String> = atoms.iter().map(|a| self.atom(*a)).collect();
                format!("⟨{c}, [{}]⟩", atoms.join(", "))
            })
            .collect();
        format!("[{}]", terms.join(", "))
    }

    fn polys(&self, ps: &[Number]) -> String {
        let ps: Vec<String> = ps.iter().map(|p| self.poly(p)).collect();
        format!("[{}]", ps.join(", "))
    }

    fn atom(&self, a: Term<Atom>) -> String {
        // A number of its own is told from every other by its item and its variable: `Kernite.Certificate.changes`
        // finds the item in it.
        let own = |item: usize, var: u32| format!(".moving {}", (item as u128) << 32 | u128::from(var));
        // A number that a machine's atom gives, which no way changes: one kernite does not follow, past every item.
        let still = |kind: usize, i: usize| own(self.items * 2 + kind, i as u32);
        match a {
            Term::Its(Atom::Thread(d)) => format!(".thread {d}"),
            Term::Its(Atom::Block(d)) => format!(".block {d}"),
            Term::Its(Atom::Launch(q)) => format!(".launch {}", quantity(q)),
            Term::Its(Atom::Loaded(item, var)) => still(item, var as usize),
            Term::Its(Atom::Pointer(i)) => still(self.items, i),
            Term::Its(Atom::Declared(i)) => still(self.items + 1, i),
            Term::Opaque { at, var } => own(at, var),
            Term::Round(head) | Term::Rounds(head) => format!(".rounds {head}"),
        }
    }
}

/// A way from place `from` to place `to` that says `said`; of two ways between them, what both say holds.
fn ways(edges: &mut BTreeMap<(usize, usize), Vec<Number>>, from: usize, to: usize, said: Option<Number>) {
    let said: Vec<Number> = said.into_iter().collect();
    edges.entry((from, to)).and_modify(|both| both.retain(|n| said.contains(n))).or_insert(said);
}

fn quantity(q: Quantity) -> String {
    match q {
        Quantity::Threads(d) => format!("(.threads {d})"),
        Quantity::Blocks(d) => format!("(.blocks {d})"),
        Quantity::Param(i) => format!("(.param {i})"),
        Quantity::Len(i) => format!("(.len {i})"),
        Quantity::Shared => ".shared".into(),
    }
}

/// What the launcher checks of a launch, `requires` and what it checks of each kernel, as Lean writes it: the sums that
/// are not below 0, those of which one at least is not, and the pointers whose memory is at a multiple of some bytes.
fn conditions(requires: &[Requirement]) -> (String, String) {
    let sum = |terms: &[(i128, Vec<Quantity>)]| {
        let terms: Vec<String> = terms
            .iter()
            .map(|(c, qs)| {
                let atoms: Vec<String> = qs.iter().map(|&q| format!(".launch {}", quantity(q))).collect();
                format!("⟨{c}, [{}]⟩", atoms.join(", "))
            })
            .collect();
        format!("[{}]", terms.join(", "))
    };
    // Along each axis the grid has fewer than 2^32 threads, which the launcher checks of every safe kernel; and along
    // an axis the kernel has no index of, one block of one thread: along each but x, if no condition says which.
    let mut sums: Vec<String> = (0..3u8)
        .map(|d| {
            let grid = vec![Quantity::Blocks(d), Quantity::Threads(d)];
            sum(&[(-1, grid), ((1 << 32) - 1, vec![])])
        })
        .collect();
    let along = requires.iter().find_map(|r| if let Why::Along(axes) = r.why { Some(axes) } else { None });
    for d in (0..3u8).filter(|d| along.unwrap_or(1) & 1 << d == 0) {
        for q in [Quantity::Threads(d), Quantity::Blocks(d)] {
            sums.push(sum(&[(-1, vec![q]), (1, vec![])]));
        }
    }
    let (mut either, mut laid) = (vec![], vec![]);
    for r in requires {
        match r.why {
            Why::Aligned(pointer, bytes) => laid.push(format!("({pointer}, {bytes})")),
            Why::Along(_) => {}
            _ => match r.sums.as_slice() {
                [one] => sums.push(sum(one)),
                many => either.push(format!("[{}]", many.iter().map(|s| sum(s)).collect::<Vec<_>>().join(", "))),
            },
        }
    }
    let conditions = format!("⟨[{}], [{}]⟩", sums.join(", "), either.join(", "));
    (conditions, format!("[{}]", laid.join(", ")))
}
