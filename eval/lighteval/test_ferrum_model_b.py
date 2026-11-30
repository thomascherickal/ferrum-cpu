"""FerrumModel against a stub server. Run:"""
import unittest

from test_ferrum_model_support_b import *  # noqa: F401,F403



@unittest.skipIf(ferrum_model is None, "lighteval not installed")
class PrivateCacheRegression_2(PrivateCacheRegressionBase):
    def test_env_overrides_cache_dir(self):
        with tempfile.TemporaryDirectory() as d:
            os.environ["FERRUM_CACHE_DIR"] = d
            m = self._model()
            self.assertEqual(m.config.cache_dir, d)
            self.assertTrue(str(m._cache.cache_dir).startswith(d))


if __name__ == "__main__":
    unittest.main()
