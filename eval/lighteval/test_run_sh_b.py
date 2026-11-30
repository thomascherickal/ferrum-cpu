"""run.sh with fakes for cargo, ferrum-serve and lighteval (no network, no model)."""
import unittest

from test_run_sh_support_b import *  # noqa: F401,F403



class RunShTest_2(RunShTestBase):
    # ── exit paths: the server (and lighteval) must never outlive run.sh ──────────────
    def test_server_is_stopped_after_a_successful_run(self):
        fx = Fixture(GOOD_SERVER)
        self.assertEqual(fx.run().returncode, 0)
        self.assertFalse(alive(fx.root / "server.pid"))

    def test_server_is_stopped_when_lighteval_fails(self):
        fx = Fixture(GOOD_SERVER)
        r = fx.run(env_extra={"LE_MODE": "fail"})
        self.assertEqual(r.returncode, 3)
        self.assertFalse(alive(fx.root / "server.pid"))
        self.assertFalse(fx.out.exists())

    def test_server_is_stopped_when_it_never_becomes_healthy(self):
        # regression: health wait is capped (FERRUM_SERVE_WAIT) and says so, and the hung server is killed
        fx = Fixture(HUNG_SERVER)
        t = time.time()
        r = fx.run(env_extra={"FERRUM_SERVE_WAIT": "1"})
        self.assertNotEqual(r.returncode, 0)
        self.assertLess(time.time() - t, 15)
        self.assertIn("did not become healthy within 1s", r.stderr)
        self.assertFalse(alive(fx.root / "server.pid"))

    def test_sigterm_stops_lighteval_and_server(self):
        fx = Fixture(GOOD_SERVER)
        p = fx.popen(env_extra={"LE_MODE": "hang"})
        try:
            deadline = time.time() + 30
            while not (fx.root / "lighteval.pid").exists() and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue((fx.root / "lighteval.pid").exists(), "lighteval never started")
            p.send_signal(signal.SIGTERM)
            self.assertEqual(p.wait(timeout=15), 143)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            p.stdout.close()
            p.stderr.close()
        self.assertFalse(alive(fx.root / "server.pid"))
        self.assertFalse(alive(fx.root / "lighteval.pid"))

    def test_foreign_server_on_the_port_is_never_mistaken_for_ours(self):
        # regression: any process answering /health on --port used to satisfy the wait
        # even when our own server had failed to bind
        class Foreign(http.server.BaseHTTPRequestHandler):
            def do_GET(s):
                s.send_response(200)
                s.send_header("content-length", "2")
                s.end_headers()
                s.wfile.write(b"ok")

            def log_message(s, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Foreign)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            fx = Fixture(BINDFAIL_SERVER)
            r = fx.run("--port", str(srv.server_port))
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("cannot bind", r.stderr)
        self.assertFalse(fx.out.exists())

    # ── argument validation happens before any work ───────────────────────────────────
    def test_bad_values_are_usage_errors_before_the_run(self):
        fx = Fixture(GOOD_SERVER)
        for flag, val, msg in [
            ("--max-samples", "abc", "--max-samples must be a positive integer"),
            ("--max-samples", "0", "--max-samples must be a positive integer"),
            ("--max-samples", "-5", "--max-samples must be a positive integer"),
            ("--port", "http", "--port must be an integer"),
        ]:
            r = fx.run(flag, val)
            self.assertEqual(r.returncode, 2, (flag, val, r.stderr))
            self.assertIn(msg, r.stderr)
        r = fx.run(env_extra={"FERRUM_SERVE_WAIT": "soon"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("FERRUM_SERVE_WAIT", r.stderr)
        self.assertFalse((fx.root / "server.pid").exists(), "server must not start on a usage error")


if __name__ == "__main__":
    unittest.main()
