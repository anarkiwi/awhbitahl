//! Orbits and certification of a repeatedly called 6502 routine over the jennings core.
//!
//! [`orbit`] repeats an entry's calls until its state repeats, and [`memo`] does without
//! emulating what it has seen; [`taint`] learns how a call's state depends on the state before
//! it, from the classes of calls a [`census`] finds; [`period`] finds where a trajectory
//! repeats; [`segments`] cuts calls at chosen PCs and says what each part reads before writing
//! and what it leaves; [`inputs`] makes each load of an input address again with every other
//! byte; [`facts`] replays calls for the facts of cells and slots; [`graph`] condenses a
//! dependence graph to its strongly connected components.

pub mod census;
pub mod compose;
pub mod facts;
mod flow;
pub mod graph;
pub mod inputs;
pub mod kept;
pub mod memo;
pub mod orbit;
pub mod period;
pub mod planned;
pub mod segments;
pub mod taint;

pub use census::Census;
pub use facts::{
    fetch_calls, slot_calls, stored_calls, value_calls, Fetches, Opcodes, Placed, Seen, Slots,
    Stored, Valued,
};
pub use graph::Graph;
pub use inputs::{Change, Check, Checked, Depends};
pub use memo::{memo_orbit, memo_orbit_fibre, Grain, MemoStats};
pub use orbit::{orbit, End, Orbit};
pub use period::{periods, Period};
pub use segments::{
    cut_calls, cut_calls_given, cut_calls_within, Cut, Differs, Fed, Given, Left, Odd, Segment,
    BASE, MAX_FORKS, MAX_SEGMENTS,
};
pub use taint::{
    cells_digest, learn, trajectory, CellSpans, Learn, Learned, CONST, REG, STATE_REGS,
};
