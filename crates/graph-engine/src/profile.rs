//! What the calls of some runs took.

use std::borrow::Cow;
use std::fmt;
use std::time::Duration;

use kernite_graph::Timing;

/// What the calls of some runs of a graph took, added up by their labels, at each place: how long they waited, for a
/// call at another place say, and how long they ran. Displayed, it is a table, of milliseconds a run.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    /// How many runs they were.
    pub runs: u32,
    /// Of each label, at each place, what its calls took. Those of a place are at its number, if it has any.
    pub calls: Vec<(Cow<'static, str>, Vec<Taken>)>,
}

/// What some calls at a place took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    /// How many they were.
    pub calls: u32,
    /// How long the place waited to begin each, from the end of the one before it there, or from the run's beginning.
    pub waited: Duration,
    /// How long it then was until each had ended.
    pub ran: Duration,
}

impl Taken {
    /// With what others took.
    fn and(self, other: &Taken) -> Taken {
        Taken { calls: self.calls + other.calls, waited: self.waited + other.waited, ran: self.ran + other.ran }
    }
}

impl Profile {
    /// Adds what the calls of a run took, as [`Graph::run_timed`](kernite_graph::Graph::run_timed) gives it.
    pub fn add(&mut self, run: &[Timing]) {
        self.runs += 1;
        // When the last call so far of each place had ended. Of calls at a GPU several may have begun, and the next
        // runs from there on.
        let mut ended: Vec<Duration> = vec![];
        for timing in run {
            let places = ended.len().max(timing.place + 1);
            ended.resize(places, Duration::ZERO);
            let Some(last) = ended.get_mut(timing.place) else { continue };
            let began = timing.began.max(*last);
            let taken = Taken { calls: 1, waited: began - *last, ran: timing.ended.saturating_sub(began) };
            *last = timing.ended.max(*last);
            let of = match self.calls.iter().position(|(label, _)| *label == timing.label) {
                Some(at) => at,
                None => {
                    self.calls.push((timing.label.clone(), vec![]));
                    self.calls.len() - 1
                }
            };
            let Some((_, at_places)) = self.calls.get_mut(of) else { continue };
            at_places.resize(at_places.len().max(places), Taken::default());
            if let Some(at_place) = at_places.get_mut(timing.place) {
                *at_place = at_place.and(&taken);
            }
        }
    }

    /// What all the calls took, at each place.
    pub fn all(&self) -> Vec<Taken> {
        let places = self.calls.iter().map(|(_, at_places)| at_places.len()).max().unwrap_or(0);
        let of = |place| self.calls.iter().filter_map(move |(_, at_places)| at_places.get(place));
        (0..places).map(|place| of(place).fold(Taken::default(), Taken::and)).collect()
    }
}

impl fmt::Display for Profile {
    /// A line for each label, those first whose calls took a place the longest, and one for all: at each place, the
    /// milliseconds a run that they waited and ran, and how many they were.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "{} runs; ms a run, waited + ran, and the calls, at each place", self.runs)?;
        let most = |at_places: &[Taken]| at_places.iter().map(|taken| taken.waited + taken.ran).max();
        let mut lines: Vec<_> = self.calls.iter().map(|(label, at_places)| (&**label, at_places.clone())).collect();
        lines.sort_by_key(|(_, at_places)| std::cmp::Reverse(most(at_places)));
        let runs = self.runs.max(1);
        let ms = |time: Duration| time.as_secs_f64() * 1e3 / f64::from(runs);
        let all = self.all();
        let places = all.len();
        for (label, mut at_places) in lines.into_iter().chain([("in all", all)]) {
            at_places.resize(places, Taken::default());
            write!(f, "{label:24}")?;
            for taken in at_places {
                write!(f, "  {:8.3} + {:8.3} ({:5})", ms(taken.waited), ms(taken.ran), taken.calls / runs)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::panic::Location;
    use std::time::Duration;

    use kernite_graph::Timing;

    use super::{Profile, Taken};

    type Result<T = (), E = Box<dyn std::error::Error>> = std::result::Result<T, E>;

    const fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// The call labeled `label` at `place`, from `began` to `ended`, in milliseconds.
    fn timing(label: &'static str, place: usize, began: u64, ended: u64) -> Timing {
        Timing { at: Location::caller(), label: label.into(), place, began: ms(began), ended: ms(ended) }
    }

    fn taken(calls: u32, waited: u64, ran: u64) -> Taken {
        Taken { calls, waited: ms(waited), ran: ms(ran) }
    }

    /// Calls are added up by label and place, over runs: what each waited since the one before it at its place, and
    /// ran.
    #[test]
    fn calls_are_added_up_by_label_and_place() -> Result {
        let mut profile = Profile::default();
        assert_eq!((profile.runs, profile.all()), (0, vec![]));
        profile.add(&[timing("a", 0, 1, 3), timing("b", 2, 2, 10), timing("a", 0, 4, 9), timing("b", 2, 13, 14)]);
        profile.add(&[timing("a", 0, 0, 5), timing("b", 0, 7, 8)]);
        assert_eq!(profile.runs, 2);
        let none = Taken::default();
        let [(a, of_a), (b, of_b)] = &profile.calls[..] else { return Err(format!("{profile:?}").into()) };
        assert_eq!((&**a, &of_a[..1]), ("a", &[taken(3, 1 + 1, 2 + 5 + 5)][..]));
        assert_eq!((&**b, &of_b[..]), ("b", &[taken(1, 2, 1), none, taken(2, 2 + 3, 8 + 1)][..]));
        assert_eq!(profile.all(), [taken(4, 4, 13), none, taken(2, 5, 9)]);
        Ok(())
    }

    /// A call at a GPU begins when it is made, before those before it have ended: it runs from when they had.
    #[test]
    fn calls_that_overlap_at_a_place_are_counted_once() {
        let mut profile = Profile::default();
        profile.add(&[timing("a", 0, 1, 10), timing("b", 0, 2, 15), timing("c", 0, 3, 12), timing("d", 0, 20, 21)]);
        let took: Vec<Taken> = profile.calls.iter().map(|(_, at_places)| at_places[0]).collect();
        assert_eq!(took, [taken(1, 1, 9), taken(1, 0, 5), taken(1, 0, 0), taken(1, 5, 1)]);
        assert_eq!(profile.all(), [taken(4, 6, 15)]);
    }

    /// Displayed, the labels whose calls took a place the longest are first, and all are last, in milliseconds a run.
    #[test]
    fn a_profile_displayed_is_a_table() {
        let mut profile = Profile::default();
        profile.add(&[timing("once", 0, 0, 1), timing("short", 0, 1, 2)]);
        profile.add(&[timing("long", 1, 1, 8), timing("short", 0, 2, 4), timing("long", 1, 8, 9)]);
        let want = "2 runs; ms a run, waited + ran, and the calls, at each place\n\
                    long                         0.000 +    0.000 (    0)     0.500 +    4.000 (    1)\n\
                    short                        1.000 +    1.500 (    1)     0.000 +    0.000 (    0)\n\
                    once                         0.000 +    0.500 (    0)     0.000 +    0.000 (    0)\n\
                    in all                       1.000 +    2.000 (    1)     0.500 +    4.000 (    1)\n";
        assert_eq!(profile.to_string(), want);
    }
}
