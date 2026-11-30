"""run.sh with fakes for cargo, ferrum-serve and lighteval (no network, no model)."""
import unittest

from test_run_sh_support_b import *  # noqa: F401,F403



class RunShTest(RunShTestBase):
    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", str(RUN)]).returncode, 0)

    def test_dead_server_fails_fast_with_server_log(self):
        fx = Fixture(DEAD_SERVER)
        t = time.time()
        r = fx.run()
        self.assertNotEqual(r.returncode, 0)
        self.assertLess(time.time() - t, 20, "must not wait out the health cap")
        self.assertIn("cannot load model", r.stderr)
        self.assertFalse(fx.out.exists())

    def test_happy_path_writes_summary_and_passes_max_samples(self):
        fx = Fixture(GOOD_SERVER)
        r = fx.run("--max-samples", "7")
        self.assertEqual(r.returncode, 0, r.stderr)
        summary = json.loads(fx.out.read_text())
        self.assertEqual(summary["tasks"], {"t|0": {"acc": 0.5}})
        self.assertEqual((summary["model"], summary["max_samples"], summary["lighteval_version"]), ("m.bin", 7, "0.13.0"))
        argv = fx.argv.read_text().split("\n")
        self.assertEqual(argv[argv.index("--max-samples") + 1], "7")
        self.assertTrue((fx.root / "eval/lighteval/out/data/cloze/test.jsonl").exists())

    def test_previous_raw_results_are_kept_as_results_prev(self):
        # regression: run.sh used to `rm -rf out`, deleting the raw results Samples section 8 points at
        fx = Fixture(GOOD_SERVER)
        old = fx.root / "eval/lighteval/out/results/old"
        old.mkdir(parents=True)
        (old / "results_0.json").write_text("{}")
        self.assertEqual(fx.run().returncode, 0)
        out = fx.root / "eval/lighteval/out"
        self.assertTrue((out / "results.prev/old/results_0.json").exists())
        self.assertFalse((out / "results/old").exists())
        self.assertTrue((out / "results/x/results_1.json").exists())
        self.assertEqual(fx.run().returncode, 0)  # a second run replaces results.prev by the first run's
        self.assertFalse((out / "results.prev/old").exists())
        self.assertTrue((out / "results.prev/x/results_1.json").exists())

    def test_huggingface_caches_stay_inside_the_project(self):
        # regression: `datasets` wrote parquet builders and locks into ~/.cache/huggingface
        fx = Fixture(GOOD_SERVER)
        self.assertEqual(fx.run().returncode, 0)
        hf = str(fx.root / "eval/lighteval/.hf-cache")
        self.assertEqual((fx.root / "lighteval.hf_env").read_text().split("\n"), [hf, hf + "/datasets", hf + "/hub"])
        fx2 = Fixture(GOOD_SERVER)
        self.assertEqual(fx2.run(env_extra={"FERRUM_HF_CACHE": str(fx2.root / "elsewhere")}).returncode, 0)
        self.assertEqual((fx2.root / "lighteval.hf_env").read_text().split("\n")[0], str(fx2.root / "elsewhere"))

    def test_lighteval_sample_cache_is_private_to_the_run(self):
        # regression: lighteval's default cache (~/.cache/huggingface/lighteval) is keyed by config, not weights
        fx = Fixture(GOOD_SERVER)
        self.assertEqual(fx.run().returncode, 0)
        self.assertEqual(fx.cache_env.read_text(), str(fx.root / "eval/lighteval/out/cache"))

    def test_no_max_samples_and_wikitext_flag(self):
        fx = Fixture(GOOD_SERVER)
        r = fx.run("--wikitext")
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = fx.argv.read_text()
        self.assertNotIn("--max-samples", argv)
        self.assertIn("wikitext:103:document_level|0", argv)
        self.assertIsNone(json.loads(fx.out.read_text())["max_samples"])

    def test_honours_cargo_target_dir(self):
        fx = Fixture(DEAD_SERVER)  # the default location holds a server that dies
        alt = fx.root / "alt-target"
        exe(alt / "release/ferrum-serve", GOOD_SERVER)
        r = fx.run(env_extra={"CARGO_TARGET_DIR": str(alt)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(fx.out.exists())

    def test_bad_arguments(self):
        fx = Fixture(GOOD_SERVER)
        r = fx.run("--bogus")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown argument", r.stderr)
        r = subprocess.run(["bash", str(fx.root / "eval/lighteval/run.sh"), "--model", "m"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--test required", r.stderr)

    def test_missing_venv_hint(self):
        fx = Fixture(GOOD_SERVER)
        env = dict(os.environ, FERRUM_LIGHTEVAL_VENV=str(fx.root / "nope"))
        r = subprocess.run(["bash", str(fx.root / "eval/lighteval/run.sh"), "--model", "m", "--test", "t", "--out", "o"], capture_output=True, text=True, env=env)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("python3 -m venv", r.stderr)


if __name__ == "__main__":
    unittest.main()
