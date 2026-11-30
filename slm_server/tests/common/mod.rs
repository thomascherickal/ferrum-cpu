//! Helpers for tests that run the real `ferrum-serve` binary.

#![allow(dead_code)] // each test crate uses a different subset

pub mod llama;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
