"""run.sh with fakes for cargo, ferrum-serve and lighteval (no network, no model)."""
import unittest

from test_run_sh_support_b import *  # noqa: F401,F403



class RunShTest_3(RunShTestBase):
    def test_flag_without_value_is_a_usage_error_not_an_unbound_variable(self):
        fx = Fixture(GOOD_SERVER)
        for flag in ["--model", "--test", "--out", "--max-samples", "--port"]:
            r = subprocess.run(["bash", str(fx.root / "eval/lighteval/run.sh"), flag], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, flag)
            self.assertIn(f"{flag} needs a value", r.stderr)
            self.assertNotIn("unbound variable", r.stderr)

    def test_no_array_expansion_for_optional_args(self):
        # regression: "${extra[@]}" on an empty array aborts under `set -u` on bash < 4.4 (macOS 3.2).
        # Can't run an old bash here, so forbid the construct.
        code = "\n".join(l for l in RUN.read_text().splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("[@]", code.replace('"$@"', ""))

    def test_optional_max_samples_absent_and_present_under_nounset(self):
        # the optional --max-samples must work both absent and present under `set -u`
        fx = Fixture(GOOD_SERVER)
        self.assertEqual(fx.run().returncode, 0)
        self.assertEqual(fx.run("--max-samples", "3").returncode, 0)


if __name__ == "__main__":
    unittest.main()
