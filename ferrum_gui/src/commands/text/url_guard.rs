use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

fn is_forbidden_v4(v4: Ipv4Addr) -> bool {
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
}

fn is_forbidden_v6(v6: Ipv6Addr) -> bool {
    let segs = v6.segments();
    let v4_mapped = if segs[0..5] == [0, 0, 0, 0, 0] && segs[5] == 0xffff {
        let [a, b] = segs[6].to_be_bytes();
        let [c, d] = segs[7].to_be_bytes();
        is_forbidden_v4(Ipv4Addr::new(a, b, c, d))
    } else {
        false
    };
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || (segs[0] & 0xfe00) == 0xfc00
        || (segs[0] & 0xffc0) == 0xfe80
        || v4_mapped
}

fn extract_host(url: &str) -> Result<String, String> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .ok_or_else(|| "URL must start with http:// or https://".to_string())?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    let host = if let Some(after) = hostport.strip_prefix('[') {
        let end = after
            .find(']')
            .ok_or_else(|| "URL has an invalid IPv6 host".to_string())?;
        &after[..end]
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    let clean = host.trim_end_matches('.').to_ascii_lowercase();
    if clean.is_empty() {
        return Err("URL must include a host".to_string());
    }
    Ok(clean)
}

/// Reject non-HTTP(S) schemes and URLs targeting loopback, link-local, or private addresses.
pub(super) fn check_public_url(url: &str) -> Result<(), String> {
    let host = extract_host(url)?;
    if host == "localhost" || host.ends_with(".localhost") {
        return Err(format!(
            "URL host '{host}' is a local address and is not allowed"
        ));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        let blocked = match ip {
            IpAddr::V4(v4) => is_forbidden_v4(v4),
            IpAddr::V6(v6) => is_forbidden_v6(v6),
        };
        if blocked {
            return Err(format!(
                "URL host '{host}' is a loopback, link-local, or private address and is not allowed"
            ));
        }
    }
    Ok(())
}
