//! Glint Decision Server: a generic core (`server`, `engine`, `contract`,
//! `backend`, `model`, `check`, the `d1q` container) and model families
//! (`family`) that supply everything specific to a model.

pub mod backend;
pub mod check;
pub mod contract;
pub mod d1q;
pub mod engine;
pub mod family;
pub mod media;
pub mod model;
pub mod pyjson;
pub mod pyrepr;
pub mod readout;
pub mod server;
