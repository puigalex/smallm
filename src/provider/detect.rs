use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Intenta una conexión TCP corta a `host:port`.
pub fn probe(host: &str, port: u16) -> bool {
    let mut addrs = match (host, port).to_socket_addrs() {
        Ok(a) => a,
        Err(_) => return false,
    };
    match addrs.next() {
        Some(addr) => TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok(),
        None => false,
    }
}
