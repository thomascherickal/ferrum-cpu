use super::*;

#[test]
fn a_client_disconnect_mid_generation_leaves_the_server_serving() {
    let mf = ModelFile::new("cancel");
    let (mut child, _err, addr) = spawn(&mf.path, &[]);
    common::disconnect_mid_generate_then_serve(&addr);
    sigint_and_wait(&mut child);
}
