//! Orbits and certification of a repeatedly called 6502 routine over the jennings core.
//!
//! [`orbit`] repeats an entry's calls until its state repeats; [`taint`] learns how a call's
//! state depends on the state before it, from the classes of calls a [`census`] finds;
//! [`period`] finds where a trajectory repeats; [`planned`] observes the calls once and proves
//! the model it chooses, running unit segments by [`compose`]'s runner; [`facts`] replays
//! calls for the facts of cells and slots; [`graph`] condenses a dependence graph to its
//! strongly connected components; [`ways`] gives one call's control edges; [`slice`] gives the entry bits a
//! branch's way depends on; [`situations`] runs calls
//! from stored entry states and [`search`] looks among them for one that takes a branch's other side.

pub mod census;
pub mod compose;
pub mod facts;
mod flow;
pub mod graph;
pub mod orbit;
pub mod period;
pub mod planned;
pub mod search;
pub mod situations;
pub mod slice;
pub mod taint;
pub mod watch;
pub mod ways;

pub use census::Census;
pub use facts::{
    fetch_calls, slot_calls, stored_calls, value_calls, Fetches, Opcodes, Placed, Seen, Slots,
    Stored, Valued,
};
pub use graph::Graph;
pub use orbit::{orbit, End, Orbit};
pub use period::{periods, Period};
pub use taint::{
    cells_digest, learn, trajectory, CellSpans, Learn, Learned, CONST, REG, STATE_REGS,
};
pub use ways::call_edges;
